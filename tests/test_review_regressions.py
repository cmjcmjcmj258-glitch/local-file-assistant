"""Regression tests for the review findings. All filesystem fixtures are disposable."""

import errno
import json
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ai.embedder import LocalEmbedder
from ai.llm_manager import OnDemandLLMManager
from ai.ocr import OfflineOCREngine
from core.db import Database
from core.path_utils import safe_move_file, validate_safe_target_path
from core.rules import Rule, RuleAction, RuleCondition
from core.scanner import DirectoryWatcher
from core.scheduler import BackgroundAIScheduler
from core.search import HybridSearchEngine
from main import create_app


def make_app(env):
    return create_app(config=env['config'], start_watcher=False, start_scheduler=False,
                      local_origin='http://127.0.0.1')


def session_headers(app):
    # The fallback makes the pre-fix tests exercise the existing request path.
    return {'X-LFA-Session': getattr(app.state, 'session_token', 'test-session')}


def move_plan(env, *, policy='skip'):
    ws = env['workspace']
    source = ws / 'input.txt'
    source.write_text('original', encoding='utf-8')
    env['scanner'].scan_paths()
    target = ws / 'sorted' / source.name
    plan = env['rules'].build_plan([Rule(
        name='Archive input',
        condition=RuleCondition(filename_regex=r'^input\.txt$'),
        action=RuleAction(type='move', target_dir=str(target.parent), conflict_policy=policy),
    )])
    return source, target, plan


def test_status_requires_current_local_session(env):
    app = make_app(env)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        assert client.get('/api/status').status_code in (401, 403)
        assert client.get('/api/status', headers=session_headers(app)).status_code == 200
        assert client.get('/api/status', headers={
            **session_headers(app), 'Host': 'unrecognized.test',
        }).status_code == 400


def test_execute_rejects_inline_plan_even_when_empty(env):
    app = make_app(env)
    with TestClient(app, base_url='http://127.0.0.1', headers=session_headers(app)) as client:
        response = client.post('/api/rules/execute', json={'plan': {
            'plan_id': 'empty-review-plan', 'summary': 'Empty plan',
            'created_at': '2026-01-01T00:00:00Z', 'items': [],
        }})
        assert response.status_code == 422


@pytest.mark.skipif(os.name != 'nt', reason='Windows path semantics')
@pytest.mark.parametrize('name', ['CON.txt', 'LPT¹.txt', 'folder. ', 'file.txt:stream'])
def test_windows_target_validator_rejects_ambiguous_components(env, name):
    with pytest.raises(ValueError):
        validate_safe_target_path(str(env['workspace'] / name))


def test_recovery_can_restore_move_when_index_write_fails(env, monkeypatch):
    source, target, plan = move_plan(env)
    db = env['db']
    with monkeypatch.context() as patch:
        patch.setattr(db, 'move_file_record', lambda *a, **kw: (_ for _ in ()).throw(OSError('index write failed')))
        original_log = db.update_tx_log

        def fail_commit(log_id, **updates):
            if updates.get('status') == 'applied':
                raise RuntimeError('injected commit failure')
            return original_log(log_id, **updates)

        patch.setattr(db, 'update_tx_log', fail_commit)
        with pytest.raises(RuntimeError, match='commit failure'):
            env['tx'].execute_plan(plan_id=plan.plan_id)
    assert target.exists() and not source.exists()
    batch_id = db.list_batches()[0][0]['batch_id']
    assert env['tx'].rollback_batch(batch_id).restored_items == 1
    assert source.read_text(encoding='utf-8') == 'original'
    assert not target.exists()


def test_target_created_after_preview_remains_untouched(env):
    source, target, plan = move_plan(env, policy='quarantine_existing')
    target.parent.mkdir()
    target.write_text('new target', encoding='utf-8')
    result = env['tx'].execute_plan(plan_id=plan.plan_id)
    assert result.succeeded_items == 0
    assert source.read_text(encoding='utf-8') == 'original'
    assert target.read_text(encoding='utf-8') == 'new target'


def test_retry_legacy_rollback_actually_restores_the_file(env):
    source, target, plan = move_plan(env)
    batch = env['tx'].execute_plan(plan_id=plan.plan_id)
    with env['db'].write_tx() as conn:
        conn.execute("DELETE FROM tx_file_steps WHERE log_id = ?", (batch.logs[0].id,))
    source.write_text('occupied')
    assert env['tx'].rollback_batch(batch.batch_id).failed_items == 1
    assert env['tx'].rollback_batch(batch.batch_id).failed_items == 1
    result = env['tx'].rollback_batch(batch.batch_id, conflict_policy='rename_restored')
    assert result.restored_items == 1 and not target.exists()
    assert source.with_name('input_1.txt').read_text() == 'original'
    assert source.read_text() == 'occupied'


def test_replaced_file_is_not_planned_using_old_index_metadata(env):
    source, _, _ = move_plan(env)
    replacement = source.with_name('replacement')
    replacement.write_bytes(b'replaced')
    stamp = source.stat().st_mtime_ns
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(source)
    rule = Rule(name='Archive text', condition=RuleCondition(extensions=['txt']),
                action=RuleAction(type='quarantine'))
    assert not env['rules'].build_plan([rule]).items
    env['scanner'].scan_paths()
    assert len(env['rules'].build_plan([rule]).items) == 1


def test_interrupted_rollback_reconciles_search_paths_on_retry(env, monkeypatch):
    source, target, plan = move_plan(env)
    tx = env['tx']
    batch = tx.execute_plan(plan_id=plan.plan_id)
    def interrupt(*args):
        raise RuntimeError('interrupted before updating the index')
    with monkeypatch.context() as patch:
        patch.setattr(tx, '_refresh_index', interrupt)
        with pytest.raises(RuntimeError, match='interrupted'):
            tx.rollback_batch(batch.batch_id)
    assert source.exists() and not target.exists()
    target.write_text('new occupant')
    assert tx.rollback_batch(batch.batch_id).restored_items == 1
    assert env['db'].search_files(q='original')[0][0]['path'] == str(source)
    assert env['db'].search_files(q='occupant')[0][0]['path'] == str(target)


def test_renaming_across_file_types_refreshes_search_before_and_after_rollback(env):
    src = env['workspace'] / 'draft.bin'
    src.write_text('invoice detail')
    env['scanner'].scan_paths()
    fid = env['db'].get_file_by_path(str(src))['id']
    rule = Rule(name='Correct suffix', action=RuleAction(type='rename', filename_template='draft.txt'))
    plan = env['rules'].build_plan([rule])
    batch = env['tx'].execute_plan(plan_id=plan.plan_id)
    assert batch.succeeded_items == 1
    assert env['db'].get_file_by_id(fid)['content'] == 'invoice detail'
    assert env['tx'].rollback_batch(batch.batch_id).restored_items == 1
    row = env['db'].get_file_by_id(fid)
    assert row['index_state'] == 'unsupported' and row['content'] == ''


def test_rescan_after_parse_limit_change_refreshes_text_and_derived_data(env):
    src = env['workspace'] / 'limit.txt'
    src.write_text('prefix searchable')
    scanner, db, config = env['scanner'], env['db'], env['config']
    config.max_parse_size_bytes = 4
    scanner.scan_paths()
    fid = db.get_file_by_path(str(src))['id']
    assert db.get_file_by_id(fid)['index_state'] == 'skipped_too_large'
    config.max_parse_size_bytes = 1024
    scanner.scan_paths()
    assert db.get_file_by_id(fid)['content'] == 'prefix searchable'
    db.save_file_summary_and_tags(fid, 'previous summary', ['tag'])
    config.max_extracted_chars = 6
    scanner.scan_paths()
    assert db.get_file_by_id(fid)['content'] == 'prefix'
    assert db.get_file_summary_and_tags(fid)['summary'] is None
    assert scanner.scan_paths().skipped_unchanged == 1


def test_existing_index_upgrades_without_losing_valid_summaries(env):
    src = env['workspace'] / 'unchanged.txt'
    src.write_text('same content')
    db, scanner = env['db'], env['scanner']
    scanner.scan_paths()
    fid = db.get_file_by_path(str(src))['id']
    db.save_file_summary_and_tags(fid, 'existing summary', ['tag'])
    with db.write_tx() as conn:
        conn.execute('ALTER TABLE files DROP COLUMN parse_profile')
    db.init_schema()
    scanner.scan_paths()
    assert db.get_file_by_id(fid)['content'] == 'same content'
    assert db.get_file_summary_and_tags(fid)['summary'] == 'existing summary'
    assert scanner.scan_paths().skipped_unchanged == 1


@pytest.mark.parametrize('encoding', ['utf-16', 'utf-32', 'utf-8'])
def test_text_index_handles_bom_and_multibyte_sample_boundary(env, encoding):
    src = env['workspace'] / 'report.txt'
    src.write_bytes(('中文摘要' * 16).encode(encoding))
    env['config'].max_extracted_chars = 4
    env['scanner'].scan_paths()
    row = env['db'].get_file_by_path(str(src))
    assert env['db'].get_file_by_id(row['id'])['content'] == '中文摘要'


def test_queue_count_and_retry_after_model_becomes_available(env, monkeypatch):
    src = env['workspace'] / 'queue.txt'
    src.write_text('queued content')
    env['scanner'].scan_paths()
    app = make_app(env)
    scheduler = app.state.scheduler
    monkeypatch.setattr(scheduler.embedder, 'is_text_ready', lambda: True)
    assert scheduler.enqueue_all_indexed() == 1
    assert scheduler.enqueue_all_indexed() == 0
    task, = env['db'].claim_pending_ai_tasks()
    assert scheduler.enqueue_all_indexed() == 0
    monkeypatch.setattr(scheduler.embedder, 'is_text_ready', lambda: False)
    scheduler._execute_task(task)
    assert env['db'].get_ai_queue_stats()['skipped'] == 1
    monkeypatch.setattr(scheduler.embedder, 'is_text_ready', lambda: True)
    assert scheduler.enqueue_all_indexed() == 1
    task, = env['db'].claim_pending_ai_tasks()
    env['db'].finish_ai_claim(task)
    assert scheduler.enqueue_all_indexed() == 0


def test_saving_existing_ignore_list_preserves_pending_watcher_events(env):
    config = env['config']
    config.enable_watchdog = True
    config.watchdog_debounce_seconds = 30
    app = create_app(config, start_scheduler=False, local_origin='http://127.0.0.1')
    with TestClient(app, base_url='http://127.0.0.1', headers=session_headers(app)) as client:
        watcher = app.state.watcher
        path = str(env['workspace'] / 'pending.txt')
        watcher.enqueue_event('upsert', path)
        assert client.put('/api/config', json={'theme': 'dark', 'ignore_dirs': config.ignore_dirs}).status_code == 200
        with watcher._pending_lock:
            assert any(event[2] == path for event in watcher._pending.values())


def test_quick_scheduler_restart_while_previous_task_is_finishing(env, monkeypatch):
    scheduler = make_app(env).state.scheduler
    entered, release, resumed = threading.Event(), threading.Event(), threading.Event()
    def process():
        if entered.is_set():
            resumed.set()
        else:
            entered.set()
            release.wait(10)
        return {'status': 'processed'}
    monkeypatch.setattr(scheduler, 'process_one_batch', process)
    scheduler.start()
    try:
        assert entered.wait(2)
        scheduler.stop()
        assert scheduler.is_running
        scheduler.start()
        release.set()
        assert resumed.wait(2)
    finally:
        release.set()
        scheduler.stop()


@pytest.mark.parametrize(('rule', 'save_status'), [
    ({'name': 'Invalid value', 'action': {'type': 'rename', 'date_source': 'unknown'}}, 422),
    ({'name': 'Incomplete rename', 'action': {'type': 'rename'}}, 400),
    ({'name': 'Invalid regex', 'condition': {'filename_regex': '['}, 'action': {'type': 'quarantine'}}, 400),
])
def test_rule_save_validates_before_updating_config(env, rule, save_status):
    app = make_app(env)
    with TestClient(app, base_url='http://127.0.0.1', headers=session_headers(app)) as client:
        assert client.put('/api/config', json={'theme': 'dark', 'saved_rules': [rule]}).status_code == save_status
        assert client.post('/api/rules/plan', json={'rules': [rule]}).status_code == save_status
        config = client.get('/api/config').json()
        assert config['theme'] == 'light' and config['saved_rules'] == []
        assert not (env['data_dir'] / 'config.json').exists()


def test_invalid_directory_or_failed_config_save_leaves_runtime_settings_intact(env, monkeypatch):
    app = make_app(env)
    hotkeys = []
    app.state.on_hotkey_change = hotkeys.append
    with TestClient(app, base_url='http://127.0.0.1', headers=session_headers(app)) as client:
        new_values = {'hotkey': 'Ctrl+Shift+Space', 'do_not_disturb': True}
        assert client.put('/api/config', json={**new_values, 'watch_dirs': ['bad\x00dir']}).status_code == 400
        def fail_save(*args):
            raise OSError("simulated write failure")
        monkeypatch.setattr('api.routes.save_config', fail_save)
        with pytest.raises(OSError, match='write failure'):
            client.put('/api/config', json=new_values)
        with pytest.raises(OSError, match='write failure'):
            client.post('/api/ai/dnd', json={'enabled': True})
        config = client.get('/api/config').json()
        assert config['hotkey'] == 'Alt+Space' and not config['do_not_disturb']
        assert hotkeys == []


def test_failed_batch_with_isolated_backup_offers_rollback(env, monkeypatch):
    source, target, _ = move_plan(env, policy='quarantine_existing')
    target.parent.mkdir()
    target.write_text('previous target', encoding='utf-8')
    app = make_app(env)
    rule = Rule(
        name='Replace target with backup',
        condition=RuleCondition(path_prefix=str(source)),
        action=RuleAction(type='move', target_dir=str(target.parent), conflict_policy='quarantine_existing'),
    )
    with TestClient(app, base_url='http://127.0.0.1', headers=session_headers(app)) as client:
        preview = client.post('/api/rules/plan', json={'rules': [rule.model_dump()]})
        assert preview.status_code == 200
        move_step = app.state.tx._move_step

        def temporary_failure(log_id, step, src, dst, expected=None):
            if step in ('apply', 'compensate'):
                raise PermissionError('simulated temporarily unavailable destination')
            return move_step(log_id, step, src, dst, expected)

        with monkeypatch.context() as patch:
            patch.setattr(app.state.tx, '_move_step', temporary_failure)
            result = client.post('/api/rules/execute', json={'plan_id': preview.json()['plan_id']}).json()
        assert result['status'] == 'failed' and result['logs'][0]['status'] == 'backup_pending'
        batch_id = result['batch_id']
        assert client.get('/api/tx/history').json()['items'][0]['can_rollback'] is True
        assert client.get(f'/api/tx/history/{batch_id}').json()['can_rollback'] is True
        assert client.post(f'/api/tx/rollback/{batch_id}').json()['restored_items'] == 1
        assert client.get('/api/tx/history').json()['items'][0]['can_rollback'] is False
        assert source.read_text(encoding='utf-8') == 'original'
        assert target.read_text(encoding='utf-8') == 'previous target'


def test_cross_volume_copy_preserves_source_if_it_changes(tmp_path, monkeypatch):
    source = tmp_path / 'source.txt'
    target = tmp_path / 'target.txt'
    source.write_bytes(b'old value')
    real_rename = os.rename
    real_copy = shutil.copy2

    def rename(src, dst):
        if Path(src) == source and Path(dst) == target:
            raise OSError(errno.EXDEV, 'simulated different volume')
        return real_rename(src, dst)

    def copy(src, dst, *args, **kwargs):
        result = real_copy(src, dst, *args, **kwargs)
        source.write_bytes(b'new value')
        os.utime(source, ns=(1_000_000_000, 1_000_000_000))
        return result

    monkeypatch.setattr('core.path_utils.os.rename', rename)
    monkeypatch.setattr('core.path_utils.shutil.copy2', copy)
    with pytest.raises(OSError):
        safe_move_file(source, target)
    assert source.exists()
    assert not target.exists()


def test_dedup_plan_rejects_cleaning_entire_group(env):
    paths = [env['workspace'] / name for name in ('first.txt', 'second.txt')]
    for path in paths:
        path.write_text('same bytes', encoding='utf-8')
    env['scanner'].scan_paths()
    app = make_app(env)
    with TestClient(app, base_url='http://127.0.0.1', headers=session_headers(app)) as client:
        result = client.post('/api/dedup/plan', json={'paths': [str(p) for p in paths]})
        assert result.status_code in (400, 409, 422)
    assert all(path.exists() for path in paths)


def test_delayed_watch_delete_indexes_current_file(env):
    file = env['workspace'] / 'recreated.txt'
    file.write_text('new current content', encoding='utf-8')
    env['scanner'].scan_paths()
    watcher = DirectoryWatcher(env['config'], env['scanner'], env['db'])
    watcher._apply_event('delete', str(file), None)
    assert env['db'].search_files(q='current content')[1] == 1


def test_deleting_file_during_inference_leaves_no_vector(env, monkeypatch):
    file = env['workspace'] / 'input.txt'
    file.write_text('input content', encoding='utf-8')
    env['scanner'].scan_paths()
    db = env['db']
    row = db.get_file_by_path(str(file))
    db.enqueue_ai_task(file_id=row['id'], task_type='text_embed', file_mtime_ns=row['mtime_ns'])
    task, = db.claim_pending_ai_tasks(limit=1)
    embedder = LocalEmbedder(env['config'])
    monkeypatch.setattr(embedder, 'is_text_ready', lambda: True)
    vector = np.ones(512, dtype=np.float32)

    def encode(_text):
        db.delete_file_by_path(str(file))
        return vector

    monkeypatch.setattr(embedder, 'encode_text', encode)
    scheduler = BackgroundAIScheduler(env['config'], db, OfflineOCREngine(env['config']), embedder)
    scheduler._execute_task(task)
    assert db.search_text_embeddings(vector) == []


def test_dnd_returns_every_unprocessed_claim(env, monkeypatch):
    db = env['db']
    for i in range(3):
        file_id = db.upsert_file(path=str(env['workspace'] / f'{i}.txt'), size=1,
                                 mtime_ns=1, ctime_ns=None, metadata={}, index_state='indexed')
        db.enqueue_ai_task(file_id=file_id, task_type='text_embed', file_mtime_ns=1)
    scheduler = BackgroundAIScheduler(env['config'], db, OfflineOCREngine(env['config']), LocalEmbedder(env['config']))
    monkeypatch.setattr(scheduler, '_sample_cpu_percent', lambda: 0)

    def complete_first(task):
        db.complete_ai_task(task['id'], status='completed')
        scheduler.set_dnd(True)

    monkeypatch.setattr(scheduler, '_execute_task', complete_first)
    assert scheduler.process_one_batch()['processed'] == 1
    assert db.get_ai_queue_stats()['pending'] == 2
    assert db.get_ai_queue_stats()['running'] == 0


def test_idle_reaper_does_not_terminate_active_inference(env, monkeypatch):
    mgr = OnDemandLLMManager(env['config'])
    entered = threading.Event()
    release = threading.Event()
    mgr._proc = SimpleNamespace(poll=lambda: None)
    mgr._last_activity = 0
    monkeypatch.setattr(mgr, 'ensure_running', lambda: None)

    class Connection:
        def request(self, *a, **kw):
            entered.set()
            assert release.wait(3)

        def getresponse(self):
            return SimpleNamespace(status=200, read=lambda *a: b'{"choices":[{"message":{"content":"ok"}}]}')

        def close(self):
            pass

    monkeypatch.setattr('ai.llm_manager.http.client.HTTPConnection', lambda *a, **kw: Connection())
    terminated = []
    monkeypatch.setattr(mgr, '_terminate_proc_locked', lambda: terminated.append(True))
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(mgr._chat_completion, [])
        try:
            assert entered.wait(3)
            assert mgr.reap_if_idle() is False
            assert terminated == []
        finally:
            release.set()
        assert result.result(timeout=3) == 'ok'


def test_failed_tokenizer_load_does_not_publish_session(env, monkeypatch):
    embedder = LocalEmbedder(env['config'])
    env['config'].text_embedding_model_path = 'model.onnx'
    env['config'].text_embedding_tokenizer_path = 'tokenizer.json'
    monkeypatch.setattr(embedder, 'is_text_ready', lambda: True)
    monkeypatch.setattr(embedder, '_create_session', lambda _p: object())

    def load(_p):
        raise ValueError('invalid tokenizer')

    monkeypatch.setattr(embedder, '_load_tokenizer', load)
    assert embedder.encode_text('input') is None
    assert embedder._text_session is None


def test_search_uses_sql_page_for_small_empty_query(env):
    db = env['db']
    for i in range(5):
        db.upsert_file(path=str(env['workspace'] / f'{i}.txt'), size=200, mtime_ns=i,
                       ctime_ns=None, metadata={}, index_state='indexed', content='text' * 100)
    traces = []
    original = db._connect

    def track():
        conn = original()
        conn.set_trace_callback(traces.append)
        return conn

    db._connect = track
    result, total = db.search_files(limit=2, offset=2)
    assert total == 5 and len(result) == 2
    assert any('LIMIT 2 OFFSET 2' in sql.upper() for sql in traces)


def test_keyword_pagination_counts_all_matches_and_reaches_last_page(env):
    app = make_app(env)
    with TestClient(app, base_url='http://127.0.0.1', headers=session_headers(app)) as client:
        with env['db'].write_tx() as conn:
            for i in range(1005):
                filename = 'report.txt' if i == 1004 else f'{i}.txt'
                path = str(env['workspace'] / filename)
                fid = conn.execute(
                    """INSERT INTO files(path,path_norm,dir_path,filename,stem,ext,size,mtime_ns,created_at,updated_at)
                       VALUES (?,?,?,?,?,'.txt',10,1,'','')""",
                    (path, os.path.normcase(path), str(env['workspace']), filename, Path(filename).stem)
                ).lastrowid
                conn.execute('INSERT INTO files_fts(rowid,filename,content,path) VALUES (?,?,?,?)',
                             (fid, filename, 'report', path))
        for mode in ('fast', 'semantic'):
            params = {'q': 'report', 'mode': mode, 'ext': 'txt', 'limit': 10}
            first = client.get('/api/search', params=params).json()
            last = client.get('/api/search', params={**params, 'offset': 1000}).json()
            assert first['total'] == last['total'] == 1005
            assert first['items'][0]['match_sources'] == ['filename', 'fts']
            assert [item['filename'] for item in last['items']] == [f'{i}.txt' for i in range(999, 1004)]
            assert last['items'][0]['snippet']


def test_network_locations_are_rejected_before_io():
    if os.name != 'nt':
        pytest.skip('Windows path semantics')
    with pytest.raises(ValueError):
        validate_safe_target_path(r'\\offline.invalid\share\example.txt')


def test_ai_rule_rejects_unrecognized_fields_and_empty_scope(env, monkeypatch):
    mgr = OnDemandLLMManager(env['config'])
    monkeypatch.setattr(mgr, '_chat_completion', lambda *a, **kw: (
        '[{"name":"Review fixtures","unexpected":true,"action":{"type":"quarantine"}}]'
    ))
    with pytest.raises(ValueError):
        mgr.generate_rules(instruction='Organize fixture files', watch_dirs=[str(env['workspace'])])


@pytest.mark.parametrize(('condition', 'valid'), [
    ({'filename_regex': ''}, False),
    ({'filename_regex': '.*'}, False),
    ({'min_size_bytes': 0}, False),
    ({'min_size_bytes': 0, 'extensions': ['.txt'], 'logic': 'any'}, False),
    ({'min_size_bytes': 0, 'extensions': ['.txt'], 'logic': 'all'}, True),
    ({'filename_regex': r'^invoice-.*\.pdf$'}, True),
    ({'extensions': []}, True),
])
def test_ai_rule_scope_uses_effective_conditions(env, monkeypatch, condition, valid):
    mgr = OnDemandLLMManager(env['config'])
    payload = json.dumps([{'name': 'Scoped cleanup', 'condition': condition, 'action': {'type': 'quarantine'}}])
    monkeypatch.setattr(mgr, '_chat_completion', lambda *args, **kwargs: payload)
    args = {'instruction': 'Organize fixture files', 'watch_dirs': [str(env['workspace'])]}
    if valid:
        assert len(mgr.generate_rules(**args)) == 1
    else:
        with pytest.raises(ValueError, match='缺少有效的匹配条件'):
            mgr.generate_rules(**args)


@pytest.mark.skipif(os.name != 'nt', reason='Uses a Windows Job Object')
def test_windows_job_stops_real_child(env):
    mgr = OnDemandLLMManager(env['config'])
    try:
        mgr._spawn([sys.executable, '-c', 'import threading; threading.Event().wait(15)'])
        child = mgr._proc
        assert mgr._job is not None
        assert child.poll() is None
    finally:
        mgr.shutdown()
    assert child.poll() is not None


def test_second_database_instance_waits_for_writer(env, monkeypatch):
    primary = env['db']
    secondary = Database(primary.db_path, busy_timeout_ms=20)
    retry = threading.Event()
    original_connect = secondary._connect

    def connect():
        conn = original_connect()
        conn.set_trace_callback(lambda sql: retry.set() if sql == 'BEGIN IMMEDIATE;' else None)
        return conn

    monkeypatch.setattr(secondary, '_connect', connect)

    with ThreadPoolExecutor(max_workers=1) as executor:
        with primary.write_tx():
            pending = executor.submit(secondary.upsert_file, path=str(env['workspace'] / 'other.txt'),
                                      size=1, mtime_ns=1, ctime_ns=None, metadata={}, index_state='indexed')
            assert retry.wait(3)
            assert not pending.done()
        assert pending.result(timeout=3) > 0


def test_semantic_search_has_complete_keyword_pages_and_filters_vectors_first(env, monkeypatch):
    db = env['db']
    root = env['workspace']
    inside = root / 'inside'
    outside = root / 'outside'
    inside.mkdir()
    outside.mkdir()
    for i in range(125):
        db.upsert_file(path=str(root / f'common_{i:03}.txt'), size=6, mtime_ns=i + 1,
                       ctime_ns=None, metadata={}, index_state='indexed', content='common')

    embedder = LocalEmbedder(env['config'])
    monkeypatch.setattr(embedder, 'is_text_ready', lambda: True)
    monkeypatch.setattr(embedder, 'is_clip_text_ready', lambda: False)
    monkeypatch.setattr(
        embedder, 'encode_text', lambda _q: np.array([1.0] + [0.0] * 511, dtype=np.float32),
    )
    engine = HybridSearchEngine(env['config'], db, embedder)
    first = engine.search(q='common', mode='semantic', limit=10)
    last = engine.search(q='common', mode='semantic', limit=10, offset=120)
    assert first.total == 125
    assert len(last.items) == 5
    assert all(item['snippet'] for item in last.items)

    for i in range(260):
        file_id = db.upsert_file(path=str(outside / f'vector_{i:03}.txt'), size=1, mtime_ns=1000 + i,
                                 ctime_ns=None, metadata={}, index_state='indexed', content='')
        db.upsert_text_embedding(file_id, np.array([1.0] + [0.0] * 511, dtype=np.float32))
    target_id = db.upsert_file(path=str(inside / 'only_target.txt'), size=1, mtime_ns=9999,
                               ctime_ns=None, metadata={}, index_state='indexed', content='')
    # Less similar than all 260 out-of-scope hits, but above the semantic cutoff.
    db.upsert_text_embedding(target_id, np.array([0.6, 0.8] + [0.0] * 510, dtype=np.float32))
    filtered = engine.search(
        q='unrelated semantic words', mode='semantic', dir_prefix=str(inside), limit=10,
    )
    assert filtered.total == 1
    assert [item['id'] for item in filtered.items] == [target_id]
    unfiltered = engine.search(q='unrelated semantic words', mode='semantic', limit=10)
    assert unfiltered.total == 80
