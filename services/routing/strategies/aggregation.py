"""AggregationStrategy — Cross-Encoder anchored contiguous scroll for full-table retrieval."""

from __future__ import annotations

import logging
from typing import Any

from services.chunking.base import ScoredChunk

logger = logging.getLogger(__name__)


class AggregationStrategy:
    """Find the true needle via Cross-Encoder, then grab a wide window around it."""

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

        # 1. Rerank to find the TRUE Anchor (the highest-signal data row)
        reranked = await self._reranker.rerank(query, search_results, top_k=5)

        if not reranked:
            return self._fallback(search_results)

        # 2. Get the exact coordinates of the highest-signal chunk
        best_chunk = reranked[0]
        doc_id = best_chunk.get("document_id") or best_chunk.get("doc_id") or "unknown"
        center_index = best_chunk.get("chunk_index")

        if not doc_id or center_index is None:
            logger.warning("Aggregation: Reranked anchor missing document_id or chunk_index")
            return self._fallback(search_results)

        logger.info(
            "Aggregation: Anchored on chunk %s (doc=%s, score=%.4f)",
            center_index, doc_id, best_chunk.get("cross_encoder_score", 0.0),
        )

        # 3. CONTIGUOUS SCROLL: Grab +/- 15 chunks around the true anchor
        window_payloads = await qdrant.get_chunk_window(
            collection_name=collection_name,
            document_id=doc_id,
            center_index=center_index,
            window_size=15,  # 31 chunks total
        )

        if not window_payloads:
            return self._fallback(search_results)

        # 4. Stitch the contiguous chunks into massive blocks
        stitched_blocks: list[str] = []
        current_block_text = ""
        last_idx = -999

        for wp in window_payloads:
            idx = wp.get("chunk_index", 0)
            if idx == last_idx + 1:
                current_block_text += "\n" + wp.get("text", "")
            else:
                if current_block_text:
                    stitched_blocks.append(current_block_text)
                current_block_text = wp.get("text", "")
            last_idx = idx

        if current_block_text:
            stitched_blocks.append(current_block_text)

        unique_pages = []
        
        # 1. Preserve the Semantic Scent Trail (Top 5 matches globally)
        for chunk in reranked[:5]:
            p_num = chunk.get("page_number") or (chunk.get("metadata", {}) or {}).get("page_number")
            if p_num and p_num not in unique_pages:
                unique_pages.append(p_num)

        # 2. Append the physical window pages (Fallback)
        for wp in window_payloads:
            p_num = wp.get("page_number") or (wp.get("metadata", {}) or {}).get("page_number")
            if p_num and p_num not in unique_pages:
                unique_pages.append(p_num)

        logger.info(
            "Aggregation: Stitched %d blocks from %d window chunks",
            len(stitched_blocks), len(window_payloads),
        )

        return [
            {
                "text": block,
                "chunk_index": i,
                "metadata": {
                    **best_chunk,
                    "strategy": "aggregation",
                    "page_number_list": unique_pages
                },
                "score": 1.0
            }
            for i, block in enumerate(stitched_blocks)
        ]

    @staticmethod
    def _fallback(search_results: list[dict]) -> list[dict]:
        return [
            {"text": d.get("text", ""), "chunk_index": d.get("chunk_index", 0), "metadata": d, "score": 1.0}
            for d in search_results[:10]
        ]
