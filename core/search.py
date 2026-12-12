from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.embedder import LocalEmbedder
from core.config import AppConfig
from core.db import Database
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
    items: list[dict[str, Any]] = Field(default_factory=list)


class HybridSearchEngine:
    """Three-way RRF search engine combining filename, FTS5/OCR, and semantic/CLIP vectors."""

    RRF_K = 60.0

    def __init__(self, config: AppConfig, db: Database, embedder: LocalEmbedder) -> None:
        self.config = config
        self.db = db
        self.embedder = embedder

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

        def keyword_page(result_mode: SearchMode, reason: str | None = None, vector_ids=None) -> HybridSearchOutput:
            rows, total = self.db.search_files(
                q=cleaned_q,
                **filters,
                sort_by=sort_by,
                sort_order=sort_order,
                limit=limit,
                offset=offset,
                rrf_k=self.RRF_K, vector_ids=vector_ids,
            )
            extra = self.db.get_summaries_and_tags_bulk([row["id"] for row in rows])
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
                row.update(extra[row["id"]], match_sources=sources,
                           relative_path=_compute_relative_path(row["path"], watch_dirs),
                           rrf_score=round(row.get("rrf_score", 0.0), 6))
            return HybridSearchOutput(query=q, mode=result_mode, degraded_reason=reason, total=total, items=rows)

        if not cleaned_q or mode == "fast":
            return keyword_page("fast")

        has_filters = any(v is not None and v != "" for v in (ext, dir_prefix, min_size, max_size, tag))
        vec_limit = 250 if has_filters else 80
        vector_candidates: list[tuple[int, float]] = []
        used_any_vector = False
        if self.db.vec_available:
            if self.embedder.is_text_ready():
                q_vec = self.embedder.encode_text(cleaned_q)
                if q_vec is not None:
                    used_any_vector = True
                    vector_candidates.extend(
                        self.db.search_text_embeddings(q_vec, limit=vec_limit, filters=filters)
                    )
            if self.embedder.is_clip_text_ready():
                c_vec = self.embedder.encode_clip_text(cleaned_q)
                if c_vec is not None:
                    used_any_vector = True
                    vector_candidates.extend(
                        self.db.search_image_embeddings(c_vec, limit=vec_limit, filters=filters)
                    )

        # Sort merged text + image vector hits by ascending cosine distance, dedup keeping best
        vector_candidates.sort(key=lambda pair: pair[1])
        seen_vec_ids: set[int] = set()
        ordered_vec_ids: list[int] = []
        for fid, _dist in vector_candidates:
            if fid not in seen_vec_ids:
                seen_vec_ids.add(fid)
                ordered_vec_ids.append(fid)

        degraded_reason: str | None = None
        if not self.db.vec_available:
            degraded_reason = "sqlite-vec 扩展不可用，已回退关键词融合"
        elif not used_any_vector:
            degraded_reason = "离线语义/图文 ONNX 模型未就绪，已自动降级为文件名+全文融合"

        if degraded_reason:
            return keyword_page("semantic", degraded_reason)
        return keyword_page("semantic", vector_ids=ordered_vec_ids)
