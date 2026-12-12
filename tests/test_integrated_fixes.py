from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from core.config import AppConfig, load_config, save_config
from core.rules import Rule, RuleAction
from main import create_app
from tests.conftest import local_client


def test_watch_dirs_reject_missing_files_and_protected_paths(env):
    app = create_app(env['config'], start_watcher=False, start_scheduler=False)
    missing = env['tmp_path'] / 'missing'
    plain_file = env['workspace'] / 'plain.txt'
    plain_file.write_text('not a directory', encoding='utf-8')
    with local_client(app) as client:
        for path in (missing, plain_file, env['data_dir']):
            response = client.put('/api/config', json={'watch_dirs': [str(path)]})
            assert response.status_code == 400
            assert client.get('/api/config').json()['watch_dirs'] == [str(env['workspace'].resolve())]


def test_roots_update_does_not_wait_for_parser_and_does_not_reindex_removed_root(env, monkeypatch):
    other = env['tmp_path'] / 'other'
    other.mkdir()
    source = env['workspace'] / 'slow.txt'
    source.write_text('old root content', encoding='utf-8')
    config_path = str(env['data_dir'] / 'config.json')
    app = create_app(env['config'], config_path=config_path, start_watcher=False, start_scheduler=False)
    entered = threading.Event()
    release = threading.Event()
    import core.scanner as scanner_module
    original_parse = scanner_module.parse_file

    def blocking_parse(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return original_parse(*args, **kwargs)

    monkeypatch.setattr(scanner_module, 'parse_file', blocking_parse)
    with local_client(app) as client:
        assert client.post('/api/scan', json={'background': True}).json()['status'] == 'started'
        assert entered.wait(timeout=3)
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.put, '/api/config', json={'watch_dirs': [str(other)]})
            response = pending.result(timeout=2)
        elapsed = time.monotonic() - started
        assert response.status_code == 200
        assert elapsed < 2
        assert app.state.scanner.is_scanning
        release.set()
        app.state.scanner.wait_for_scan(timeout=5)
    assert app.state.db.search_files(q='old root content')[1] == 0


def test_config_side_effect_failure_restores_disk_runtime_and_watcher(env, monkeypatch):
    other = env['tmp_path'] / 'other'
    other.mkdir()
    env['config'].enable_watchdog = True
    config_path = str(env['data_dir'] / 'config.json')
    save_config(env['config'], config_path)
    app = create_app(
        env['config'], config_path=config_path, start_watcher=True, start_scheduler=False,
    )
    with TestClient(
        app, base_url='http://127.0.0.1:8765',
        headers={'X-LFA-Session': app.state.session_token}, raise_server_exceptions=False,
    ) as client:
        watcher = app.state.watcher
        assert watcher.is_running
        original_start = watcher.start
        calls = 0

        def fail_first_start():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError('simulated observer failure')
            return original_start()

        monkeypatch.setattr(watcher, 'start', fail_first_start)
        response = client.put('/api/config', json={'watch_dirs': [str(other)]})
        assert response.status_code == 500
        expected = [str(env['workspace'].resolve())]
        assert client.get('/api/config').json()['watch_dirs'] == expected
        assert load_config(config_path).watch_dirs == expected
        assert watcher.is_running


def test_watcher_resume_respects_disabled_and_manual_pause(env):
    env['config'].enable_watchdog = True
    app = create_app(env['config'], start_watcher=True, start_scheduler=False)
    with local_client(app) as client:
        assert client.get('/api/status').json()['watcher']['running'] is True
        client.post('/api/watcher/toggle', json={'action': 'pause'})
        client.put('/api/config', json={'enable_watchdog': False})
        response = client.post('/api/watcher/toggle', json={'action': 'resume'}).json()
        assert response['enabled'] is False and response['running'] is False

        client.put('/api/config', json={'enable_watchdog': True})
        assert client.get('/api/status').json()['watcher']['running'] is False
        response = client.post('/api/watcher/toggle', json={'action': 'resume'}).json()
        assert response['enabled'] is True and response['running'] is True


def test_background_endpoints_report_existing_jobs(env, monkeypatch):
    app = create_app(env['config'], start_watcher=False, start_scheduler=False)
    monkeypatch.setattr(app.state.scanner, 'start_background_scan', lambda *a, **kw: (False, 42))
    monkeypatch.setattr(app.state.dedup, 'start_background_dedup', lambda *a, **kw: (False, 7))
    with local_client(app) as client:
        scan = client.post('/api/scan', json={'background': True}).json()
        dedup = client.post('/api/dedup/start', json={}).json()
    assert scan['status'] == 'already_running' and scan['scan_id'] == 42
    assert dedup['status'] == 'already_running' and dedup['job_id'] == 7


def test_llm_startup_timeout_is_service_unavailable(env, monkeypatch):
    source = env['workspace'] / 'summary.txt'
    source.write_text('content for summary', encoding='utf-8')
    app = create_app(env['config'], start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        client.post('/api/scan', json={})
        file_id = client.get('/api/search', params={'q': 'summary'}).json()['items'][0]['id']
        monkeypatch.setattr(app.state.llm, 'summarize_and_tag', Mock(side_effect=TimeoutError('startup timeout')))
        response = client.post(f'/api/ai/summarize/{file_id}')
    assert response.status_code == 503


def test_user_tag_edit_preserves_llm_source_and_file_revision_cleanup(env):
    source = env['workspace'] / 'tagged.txt'
    source.write_text('first version', encoding='utf-8')
    env['scanner'].scan_paths()
    file_id = env['db'].get_file_by_path(str(source))['id']
    env['db'].save_file_summary_and_tags(file_id, 'first summary', ['AI tag'])
    env['db'].set_file_tags(file_id, ['AI tag', 'Manual tag'])
    with env['db'].read_conn() as conn:
        sources = dict(conn.execute(
            'SELECT tag, source FROM file_tags WHERE file_id = ? ORDER BY tag', (file_id,),
        ).fetchall())
    assert sources == {'AI tag': 'llm', 'Manual tag': 'user'}

    source.write_text('a changed second version', encoding='utf-8')
    env['scanner'].scan_paths()
    assert env['db'].get_file_summary_and_tags(file_id)['tags'] == ['Manual tag']


def test_tag_delete_race_returns_not_found(env, monkeypatch):
    source = env['workspace'] / 'tagged.txt'
    source.write_text('content', encoding='utf-8')
    app = create_app(env['config'], start_watcher=False, start_scheduler=False)
    with local_client(app) as client:
        client.post('/api/scan', json={})
        file_id = client.get('/api/search', params={'q': 'content'}).json()['items'][0]['id']
        monkeypatch.setattr(app.state.db, 'set_file_tags', Mock(side_effect=KeyError(file_id)))
        response = client.put(f'/api/files/{file_id}/tags', json={'tags': ['x']})
    assert response.status_code == 404


@pytest.mark.skipif(os.name != 'nt', reason='Windows case-only rename semantics')
def test_case_only_rename_with_quarantine_existing_executes_and_rolls_back(env):
    source = env['workspace'] / 'PHOTO.txt'
    source.write_text('case payload', encoding='utf-8')
    env['scanner'].scan_paths()
    plan = env['rules'].build_plan([Rule(
        name='case only', action=RuleAction(
            type='rename', filename_template='photo.txt', conflict_policy='quarantine_existing',
        ),
    )])
    result = env['tx'].execute_plan(plan_id=plan.plan_id)
    assert result.status == 'completed'
    assert [path.name for path in env['workspace'].iterdir()] == ['photo.txt']
    restored = env['tx'].rollback_batch(result.batch_id)
    assert restored.status == 'rolled_back'
    assert [path.name for path in env['workspace'].iterdir()] == ['PHOTO.txt']


def test_trash_only_rollback_reports_skipped_items(env, monkeypatch):
    source = env['workspace'] / 'recycled.txt'
    source.write_text('recycle payload', encoding='utf-8')
    recycled = env['tmp_path'] / 'recycled-copy.txt'
    monkeypatch.setattr('core.transaction.recycle_file', lambda path: Path(path).rename(recycled))
    env['scanner'].scan_paths()
    plan = env['rules'].build_plan([Rule(name='recycle', action=RuleAction(type='trash'))])
    batch = env['tx'].execute_plan(plan_id=plan.plan_id)
    result = env['tx'].rollback_batch(batch.batch_id)
    assert result.status == 'rolled_back_with_skipped'
    assert result.restored_items == 0 and result.skipped_items == 1
    assert recycled.read_text(encoding='utf-8') == 'recycle payload'
    assert not env['db'].get_batch_with_logs(batch.batch_id)['can_rollback']
    with pytest.raises(ValueError, match='already been rolled back'):
        env['tx'].rollback_batch(batch.batch_id)
