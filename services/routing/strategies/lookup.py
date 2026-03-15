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
    ) -> list[dict]:
        if not search_results:
            return []

        # ── 1. Cross-encoder rerank ──────────────────────────────
        reranked = await self._reranker.rerank(query, search_results, top_k)

        # ── 2. Minimum char filter (eliminates heading-only chunks) ─
        reranked = [d for d in reranked if len(d.get("text", "")) >= MIN_CHUNK_CHARS]
        reranked = reranked[:top_k]

        if not reranked:
            return []

        # ── 3. Small-to-Big expansion (±2 window) ───────────────
        macro_context_dict: dict[str, dict] = {}

        for doc in reranked:
            doc_id = doc.get("document_id") or doc.get("doc_id") or "unknown"
            c_index = doc.get("chunk_index")

            if doc_id and c_index is not None:
                window_payloads = await qdrant.get_chunk_window(
                    collection_name=collection_name,
                    document_id=doc_id,
                    center_index=c_index,
                    window_size=2,
                )
                for wp in window_payloads:
                    w_key = f"{doc_id}_{wp.get('chunk_index')}"
                    if w_key not in macro_context_dict:
                        macro_context_dict[w_key] = wp

        # ── 4. Stitch contiguous blocks ──────────────────────────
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
                "text": block,
                "chunk_index": i,
                "metadata": macro_docs[i] if i < len(macro_docs) else {},
                "score": 1.0
            }
            for i, block in enumerate(stitched_blocks)
        ]
