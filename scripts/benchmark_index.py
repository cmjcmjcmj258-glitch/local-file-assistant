"""Run with python -m scripts.benchmark_index. Only synthetic rows in a temporary DB."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import psutil

from core.db import Database


def _interaction(db, root, size):
    from core.config import AppConfig
    from core.search import HybridSearchEngine

    engine = HybridSearchEngine(AppConfig(watch_dirs=[str(root)]), db, None)
    timings = {}
    pages = {}
    for label, q, offset, preview in [
        ("recent_preview", "", 0, True), ("recent_exact", "", 0, False),
        ("first", "report", 0, False), ("repeat", "report", 0, False),
        ("next", "report", 80, False),
    ]:
        start = time.perf_counter()
        result = engine.search(q=q, offset=offset, limit=80, defer_total=preview)
        timings[label] = round((time.perf_counter()-start)*1000, 1)
        pages[label] = [item["id"] for item in result.items]
        if len(result.items) != max(0, min(80, size-offset)) or (not preview and result.total != size):
            raise AssertionError((label, result.total, len(result.items)))
    if (pages["recent_preview"] != pages["recent_exact"] or pages["first"] != pages["repeat"]
            or set(pages["first"]).intersection(pages["next"])):
        raise AssertionError("Inconsistent preview or pagination")
    return timings


def _mixed(c, start, stop, root):
    def rows():
        for i in range(start, stop + 1):
            ext = (".txt", ".pdf", ".py", ".png", ".docx")[i % 5]
            folder = root / f"项目{i % 37}" / f"组{i % 11}"
            name = ("report" if i % 3 else "资料") + str(i) + ext
            path = str(folder / name)
            yield i, path, os.path.normcase(path), str(folder), name, name[:-len(ext)], ext, i, i
    c.executemany("""INSERT INTO files(id,path,path_norm,dir_path,filename,stem,ext,size,mtime_ns,
                      index_state,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,'indexed','','')""", rows())
    c.execute("""INSERT INTO indexed_files(rowid,filename,content,path)
        SELECT id,filename, 'report ' || CASE WHEN id%7=0 THEN 'report report ' ELSE '' END ||
        CASE WHEN id%100=0 THEN '预算表 ' ELSE '' END ||
        CASE ext WHEN '.png' THEN '图像识别' WHEN '.py' THEN 'def run()' ELSE '项目记录' END ||
        substr(?,1,CASE WHEN id%200=0 THEN 4096 ELSE id%47 END), path
        FROM files WHERE id BETWEEN ? AND ?""", ('测试文档'*1024, start, stop))
    c.execute("""INSERT INTO file_summaries(file_id,summary,updated_at)
        SELECT id,'项目摘要','' FROM files WHERE id BETWEEN ? AND ? AND id%50=0""", (start, stop))


def run(size, repeats, *, rrf=False, mixed=False):
    with tempfile.TemporaryDirectory(prefix="lfa-benchmark-") as folder:
        root = Path(folder).resolve()
        prefix = str(root) + os.sep
        db = Database(str(root / "bench.db"))
        db.init_schema()
        started = time.perf_counter()
        try:
            for start in range(1, size + 1, 10000):
                with db.write_tx() as c:
                    if mixed:
                        _mixed(c, start, min(size, start + 9999), root)
                        continue
                    c.execute("""
                        WITH RECURSIVE ids(i) AS (SELECT ? UNION ALL SELECT i+1 FROM ids WHERE i<?),
                        names AS (SELECT i, printf('report%08d.txt', i) AS name FROM ids)
                        INSERT INTO files(id,path,path_norm,dir_path,filename,stem,ext,size,mtime_ns,
                                          index_state,created_at,updated_at)
                        SELECT i,?||name,?||name,?,name,substr(name,1,14),'.txt',i,i,'indexed','',''
                        FROM names
                    """, (start, min(size, start + 9999), prefix,
                          os.path.normcase(prefix), str(root)))
                    c.execute("""INSERT INTO indexed_files(rowid,filename,content,path)
                        SELECT id,filename,CASE WHEN id%1000=0 THEN 'orchard' ELSE 'notes' END,path
                        FROM files WHERE id>=?""", (start,))
            result = dict(rows=size, insert_s=round(time.perf_counter()-started, 2), queries={})
            cases = [('recent', '', size), ('rare', 'orchard', size//1000),
                                           ('short', 'zz', 0), ('common', 'report', size)]
            if mixed:
                result['mixed'] = True
                rrf = True
                cases = [('complex', 'report', size), ('han1', '预', size//100),
                         ('han2', '预算', size//100), ('summary', '项目摘要', size//50)]
            if rrf:
                result['rrf_k'] = 60.0
                if not mixed:
                    cases.append(('short_common', 're', size))
            for case, query, expected in cases:
                times = []
                for _ in range(repeats):
                    t = time.perf_counter()
                    rows, total = db.search_files(q=query, limit=80, rrf_k=60.0 if rrf else None,
                                                  allowed_roots=[str(root)])
                    times.append(round((time.perf_counter()-t)*1000, 1))
                    if total != expected or len(rows) != min(80, expected):
                        raise AssertionError((case, total, expected))
                result['queries'][case] = dict(ms=times, p95_ms=sorted(times)[math.ceil(.95*repeats)-1])
            if mixed:
                result["interaction_ms"] = _interaction(db, root, size)
            result['rss_mib'] = round(psutil.Process().memory_info().rss / 2**20, 1)
            result['disk_mib'] = round(sum(p.stat().st_size for p in root.iterdir()) / 2**20, 1)
            return result
        finally:
            db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', nargs='+', type=int, default=[100000, 1000000])
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--rrf', action='store_true', help='Use application ranking and test a frequent short term')
    parser.add_argument('--mixed', action='store_true', help='Mixed Chinese corpus with application ranking')
    args = parser.parse_args()
    if min(*args.sizes, args.repeats) < 1:
        parser.error("sizes and repeats must be positive")
    for size in args.sizes:
        print(json.dumps(run(size, args.repeats, rrf=args.rrf, mixed=args.mixed)), flush=True)
