from __future__ import annotations

import math
import os
import sqlite3
import threading
from collections import OrderedDict, deque
from copy import deepcopy
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.embedder import LocalEmbedder
from core.config import AppConfig
from core.db import Database, check_search_cancelled, parse_ext_filter
from core.parsers import IMAGE_EXTENSIONS
from core.path_utils import is_subpath, normalize_path

SearchMode = Literal["fast", "semantic"]
SortBy = Literal["relevance", "mtime", "size", "filename"]
SortOrder = Literal["asc", "desc"]


def _compute_relative_path(file_path: str, watch_dirs: list[str]) -> str:
    norm_file = normalize_path(file_path)
    best_root: str | None = None
    for root in watch_dirs:
        if is_subpath(norm_file, root):
            if best_root is None or len(root) > len(best_root):
                best_root = root
    if best_root is not None:
        try:
            rel = os.path.relpath(norm_file, best_root)
            if rel != ".":
                return rel
        except ValueError:
            pass
    return norm_file


class HybridSearchOutput(BaseModel):
    query: str
    mode: SearchMode
    degraded_reason: str | None = None
    total: int
    total_exact: bool = True
    items: list[dict[str, Any]] = Field(default_factory=list)


class HybridSearchEngine:
    """Three-way RRF search engine combining filename, FTS5/OCR, and semantic/CLIP vectors."""

    RRF_K = 60.0

    def __init__(self, config: AppConfig, db: Database, embedder: LocalEmbedder) -> None:
        self.config = config
        self.db = db
        self.embedder = embedder
        self._timing_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._pages = OrderedDict()
        self._slow = deque(maxlen=5)
        self._timings = {mode: deque(maxlen=100) for mode in ("fast", "semantic")}

    def record_search(self, mode: SearchMode, milliseconds: float, degraded: bool, *, offset=0, filtered=False, total=0) -> None:
        with self._timing_lock:
            self._timings[mode].append((milliseconds, degraded))
            if milliseconds >= 500:
                self._slow.appendleft(dict(time=datetime.now().strftime("%H:%M:%S"), mode=mode,
                                           ms=round(milliseconds), offset=offset, filtered=filtered,
                                           total=total, degraded=degraded))

    def slow_queries(self):
        with self._timing_lock:
            return list(self._slow)

    def performance(self) -> dict:
        result = {}
        with self._timing_lock:
            for mode, samples in self._timings.items():
                timings = sorted(ms for ms, _ in samples)
                n = len(timings)
                result[mode] = dict(count=n, degraded=sum(flag for _, flag in samples),
                                    mean_ms=round(sum(timings) / n, 1) if n else None,
                                    p95_ms=round(timings[math.ceil(n * .95) - 1], 1) if n else None)
        return result

    def semantic_status(self, stats: dict[str, Any] | None = None, *, ext: str | None = None) -> dict[str, Any]:
        """Use the same index readiness for the status bar and search, even before typing."""
        if stats is None:
            stats = self.db.get_vector_stats()
        exts = parse_ext_filter(ext)
        text = self.embedder.is_text_ready()
        image = (not exts or bool(IMAGE_EXTENSIONS.intersection(exts))) and self.embedder.is_clip_text_ready()
        passages = stats.get("text_passages", 0)
        has_text = bool(stats["vec_available"] and text and (stats["text_embeddings"] or passages))
        has_image = bool(stats["vec_available"] and image and stats["image_embeddings"])
        pending = (text and stats["text_pending"]) or (image and stats["image_pending"])
        notice = None
        if not stats["vec_available"]:
            notice = "向量数据库不可用"
        elif not (text or image):
            notice = "当前文件类型所需的离线语义模型未就绪"
        elif pending:
            if self.config.do_not_disturb:
                notice = "勿扰模式已暂停语义索引，关闭勿扰后自动继续"
            elif not self.config.scheduler_enabled:
                notice = "后台索引已停用，请在设置中启用"
            else:
                notice = "语义索引正在建立或等待处理"
        elif not (has_text or has_image):
            notice = "尚未建立语义索引，请在设置中检查并补充 AI 索引队列"
        if notice:
            notice += "。仅搜索已生成的向量和关键词，结果可能不完整。" if has_text or has_image else "。当前仅使用关键词搜索。"
        return dict(has_text=has_text, has_image=has_image, notice=notice, text_passages=passages,
                    text_embeddings=stats["text_embeddings"], image_embeddings=stats["image_embeddings"])

    def search(
        self,
        *,
        q: str = "",
        mode: SearchMode = "fast",
        ext: str | None = None,
        dir_prefix: str | None = None,
        min_size: int | None = None,
        max_size: int | None = None,
        tag: str | None = None,
        sort_by: SortBy = "relevance",
        sort_order: SortOrder = "desc",
        limit: int = 50,
        offset: int = 0,
        defer_total: bool = False,
    ) -> HybridSearchOutput:
        cleaned_q = (q or "").strip()
        allowed_roots = self.config.authorized_roots(archive=True)
        excluded_roots = self.config.excluded_roots()
        filters = dict(
            ext=ext,
            dir_prefix=dir_prefix,
            min_size=min_size,
            max_size=max_size,
            tag=tag,
            allowed_roots=allowed_roots,
            excluded_roots=excluded_roots,
        )

        passages: dict[int, tuple[int, int]] = {}

        def keyword_page(result_mode: SearchMode, reason: str | None = None, vector_ids=None) -> HybridSearchOutput:
            check_search_cancelled()
            version = self.db.search_version() if result_mode == "fast" else None
            key = (version, cleaned_q, ext, dir_prefix, min_size, max_size, tag, sort_by, sort_order,
                   tuple(allowed_roots), tuple(excluded_roots), tuple(self.config.resolved_watch_dirs))
            if version is not None:
                with self._cache_lock:
                    entry = self._pages.get(key)
                    if entry:
                        start, cached = entry
                        if start <= offset and min(cached.total, offset + limit) <= start + len(cached.items):
                            self._pages.move_to_end(key)
                            return cached.model_copy(update=dict(query=q, items=deepcopy(
                                cached.items[offset-start:offset-start+limit])))
            preview = (defer_total and result_mode == "fast" and not offset
                       and len(cleaned_q) < 3 and sort_by == "relevance")
            fetch = limit
            if version and not preview and 0 < limit <= 100 and offset + 2 * limit <= 256:
                fetch = 2 * limit
            rows, total = self.db.search_files(
                q=cleaned_q,
                **filters,
                sort_by=sort_by,
                sort_order=sort_order,
                limit=fetch, defer_total=preview,
                offset=offset,
                rrf_k=self.RRF_K, vector_ids=vector_ids,
            )
            extra = self.db.get_summaries_and_tags_bulk([row["id"] for row in rows])
            excerpts = self.db.passage_excerpts([
                (r["id"], *passages[r["id"]]) for r in rows if r["id"] in passages
            ]) if passages else {}
            watch_dirs = self.config.resolved_watch_dirs
            for row in rows:
                sources: list[str] = []
                if row.pop("vector_rank", None):
                    sources.append("vector")
                if row.pop("name_match", False):
                    sources.append("filename")
                fts_matched = row.pop("fts_matched", False)
                if fts_matched or (len(cleaned_q.split()) > 1 and any(
                    term.casefold() in (row.get("snippet") or "").casefold() for term in cleaned_q.split()
                )):
                    sources.append("fts")
                if row.pop("summary_matched", False):
                    sources.append("summary")
                if row.pop("tag_matched", False):
                    sources.append("tag")
                if row["id"] in excerpts:
                    row["passage_number"] = passages[row["id"]][1]
                    row["passage_text"] = excerpts[row["id"]]
                    if not fts_matched:
                        row["snippet"] = row["passage_text"][:200]
                row.update(extra[row["id"]], match_sources=sources,
                           relative_path=_compute_relative_path(row["path"], watch_dirs),
                           rrf_score=round(row.get("rrf_score", 0.0), 6))
            result = HybridSearchOutput(query=q, mode=result_mode, degraded_reason=reason,
                                        total=max(total, len(rows)), total_exact=total >= 0, items=rows)
            check_search_cancelled()
            if version is not None and total >= 0 and version == self.db.search_version():
                with self._cache_lock:
                    self._pages[key] = (offset, result)
                    self._pages.move_to_end(key)
                    while len(self._pages) > 6:
                        self._pages.popitem(last=False)
            return result.model_copy(update=dict(items=deepcopy(result.items[:limit])))

        if mode == "fast":
            return keyword_page("fast")

        status = self.semantic_status(ext=ext)
        if not cleaned_q or not (status["has_text"] or status["has_image"]):
            return keyword_page("semantic", status["notice"])

        has_filters = any(v is not None and v != "" for v in (ext, dir_prefix, min_size, max_size, tag))
        vec_limit = 250 if has_filters else 80
        vector_candidates: list[tuple[int, float]] = []
        failures = []
        for available, label, clip, retrieve, minimum in (
            (status["has_text"], "文本", False, self.db.search_text_embeddings,
             self.config.text_min_similarity),
            (status["has_image"], "图片", True, self.db.search_image_embeddings,
             self.config.clip_min_similarity),
        ):
            if not available:
                continue
            check_search_cancelled()
            vector = self.embedder.encode_query(cleaned_q, clip=clip)
            if vector is None:
                failures.append(label + "模型推理失败")
                continue
            try:
                hits = retrieve(vector, limit=vec_limit, filters=filters)
            except sqlite3.OperationalError:
                failures.append(label + "向量查询失败")
                continue
            # Filter each cosine space before merging. Keyword matches remain independent.
            # sqlite-vec distances are float32, including at the cutoff.
            vector_candidates.extend((fid, d) for fid, d in hits if math.isfinite(d) and 1 - d >= minimum - 1e-7)
            if not clip and status["text_passages"]:
                try:
                    segments = self.db.search_passages(vector, filters=filters, limit=vec_limit)
                except sqlite3.OperationalError:
                    failures.append("文档片段查询失败")
                    continue
                file_distances = dict(hits)
                for segment in segments:
                    fid, distance = segment["file_id"], segment["distance"]
                    if (math.isfinite(distance) and 1 - distance >= minimum - 1e-7
                            and distance <= file_distances.get(fid, math.inf)):
                        passages[fid] = (segment["task_id"], segment["ordinal"])
                        vector_candidates.append((fid, distance))

        # Sort merged text + image vector hits by ascending cosine distance, dedup keeping best
        vector_candidates.sort(key=lambda pair: pair[1])
        seen_vec_ids: set[int] = set()
        ordered_vec_ids: list[int] = []
        for fid, _dist in vector_candidates:
            if fid not in seen_vec_ids:
                seen_vec_ids.add(fid)
                ordered_vec_ids.append(fid)

        notice = status["notice"]
        if failures:
            notice = "、".join(failures) + ("，部分语义结果不可用。" if ordered_vec_ids else "，本次仅返回关键词结果。")
        return keyword_page("semantic", notice, vector_ids=ordered_vec_ids)
