"""LookupStrategy — cross-encoder rerank + small-to-big ±2 window."""

from __future__ import annotations

import logging
from typing import Any

from services.chunking.base import ScoredChunk

logger = logging.getLogger(__name__)

MIN_CHUNK_CHARS = 50  # Eliminates heading-only chunks


class LookupStrategy:
    """Standard needle-in-a-haystack retrieval: rerank → filter → expand context."""

    def __init__(self, reranker: Any) -> None:
        self._reranker = reranker

    async def execute(
        self,
        query: str,
        search_results: list[dict],
        filters: dict[str, Any],
        collection_name: str,
        qdrant: Any,
        top_k: int = 6,
        intent: str = "LOOKUP",
    ) -> list[dict]:
        if not search_results:
            return []

        # ── 1. Cross-encoder rerank ──────────────────────────────
        target_k = 15 if top_k < 15 else top_k
        reranked = await self._reranker.rerank(query, search_results, target_k)

        # ── 2. Pivot Page Priority Boost (1.2x for pages 1-7) ──
        # TOC, Overview, and Legal indices are usually in the first few pages.
        # We boost them to ensure they aren't crowded out by detail-heavy chunks.
        for doc in reranked:
            page_num = doc.get("metadata", {}).get("page_number")
            if page_num and 1 <= page_num <= 7:
                doc["score"] = doc.get("score", 0.0) * 1.2

        # Re-sort after boost
        reranked = sorted(reranked, key=lambda x: x.get("score", 0.0), reverse=True)

        # ── 3. Minimum char filter (eliminates heading-only chunks) ─
        reranked = [d for d in reranked if len(d.get("text", "")) >= MIN_CHUNK_CHARS][:target_k]

        if not reranked:
            return []

        # ── 3. Context expansion (B5 Revert: Fixed Window) ──────────
        window_size = 2
        logger.info(f"LookupStrategy: fixed_window={window_size}")

        macro_context_dict: dict[str, dict] = {}

        for doc in reranked:
            doc_id    = doc.get("document_id") or doc.get("doc_id") or "unknown"
            c_index   = doc.get("chunk_index")

            # Prose/Table chunk — existing window expansion
            if doc_id and c_index is not None:
                window_payloads = await qdrant.get_chunk_window(
                    collection_name=collection_name,
                    document_id=doc_id,
                    center_index=c_index,
                    window_size=window_size,
                )
                for wp in window_payloads:
                    w_key = f"{doc_id}_{wp.get('chunk_index')}"
                    if w_key not in macro_context_dict:
                        macro_context_dict[w_key] = wp

        # ── 4. Stitch contiguous blocks ──────────────────────────────
        # (unchanged — sort by document_id + chunk_index, stitch consecutive indexes)
        macro_docs = sorted(
            macro_context_dict.values(),
            key=lambda x: (
                x.get("document_id") or x.get("doc_id") or "",
                x.get("chunk_index", 0)
            ),
        )

        stitched_blocks: list[str] = []
        current_block = ""
        last_idx = -999

        for md in macro_docs:
            idx = md.get("chunk_index", 0)
            if idx == last_idx + 1:
                current_block += "\n" + md.get("text", "")
            else:
                if current_block:
                    stitched_blocks.append(current_block)
                current_block = md.get("text", "")
            last_idx = idx

        if current_block:
            stitched_blocks.append(current_block)

        return [
            {
                "text":       block,
                "chunk_index": i,
                "metadata":   macro_docs[i] if i < len(macro_docs) else {},
                "score":      1.0,
            }
            for i, block in enumerate(stitched_blocks)
        ]
