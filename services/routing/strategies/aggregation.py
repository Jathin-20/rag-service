"""AggregationStrategy — Cross-Encoder anchored contiguous scroll for full-table retrieval."""

from __future__ import annotations

import asyncio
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
        intent: str | None = None,
    ) -> list[dict]:
        if not search_results:
            return []

        # 1. Rerank to find semantic high-ground
        reranked = await self._reranker.rerank(query, search_results, top_k=5)

        if not reranked:
            return self._fallback(search_results)

        # 2. IDENTIFY DIVERGENT ANCHORS (Up to 3)
        # We want anchors that are from different sections or far apart in the doc
        anchors: list[dict] = []
        seen_windows: set[tuple[str, int]] = set()

        for chunk in reranked:
            doc_id = chunk.get("document_id") or chunk.get("doc_id") or "unknown"
            idx = chunk.get("chunk_index")
            if idx is None or doc_id == "unknown":
                continue

            # Check if this chunk is already covered by an existing anchor's window (+/- 15)
            is_covered = False
            for a_doc, a_idx in seen_windows:
                if doc_id == a_doc and abs(idx - a_idx) <= 15:
                    is_covered = True
                    break
            
            if not is_covered:
                anchors.append(chunk)
                seen_windows.add((doc_id, idx))
                if len(anchors) >= 3:
                    break

        if not anchors:
            return self._fallback(search_results)

        # 3. MULTI-WINDOW RETRIEVAL: Gather windows for all anchors
        all_window_tasks = [
            qdrant.get_chunk_window(
                collection_name=collection_name,
                document_id=a.get("document_id") or a.get("doc_id"),
                center_index=a.get("chunk_index"),
                window_size=15,
            )
            for a in anchors
        ]
        
        results = await asyncio.gather(*all_window_tasks)
        
        # Flatten and de-duplicate by chunk_index + doc_id
        merged_payloads: dict[tuple[str, int], dict] = {}
        for window in results:
            for wp in (window or []):
                d_id = wp.get("document_id") or wp.get("doc_id") or "unknown"
                c_idx = wp.get("chunk_index")
                if c_idx is not None:
                    merged_payloads[(d_id, c_idx)] = wp

        # Sort all payloads by document order
        sorted_payloads = [
            merged_payloads[key] 
            for key in sorted(merged_payloads.keys())
        ]

        # 4. Stitch contiguous chunks into blocks
        stitched_blocks: list[str] = []
        current_block_text = ""
        last_doc = None
        last_idx = -999

        for wp in sorted_payloads:
            doc_id = wp.get("document_id") or wp.get("doc_id")
            idx = wp.get("chunk_index", 0)
            
            if doc_id == last_doc and idx == last_idx + 1:
                current_block_text += "\n" + wp.get("text", "")
            else:
                if current_block_text:
                    stitched_blocks.append(current_block_text)
                current_block_text = wp.get("text", "")
            
            last_doc = doc_id
            last_idx = idx

        if current_block_text:
            stitched_blocks.append(current_block_text)

        # Extract unique pages for metadata
        unique_pages = sorted(list({
            wp.get("page_number") or (wp.get("metadata", {}) or {}).get("page_number")
            for wp in sorted_payloads
            if wp.get("page_number") or (wp.get("metadata", {}) or {}).get("page_number")
        }))

        logger.info(
            "Aggregation: Stitched %d blocks from %d anchors (%d total chunks)",
            len(stitched_blocks), len(anchors), len(sorted_payloads),
        )

        return [
            {
                "text": block,
                "chunk_index": i,
                "metadata": {
                    **anchors[0],
                    "strategy": "aggregation",
                    "num_anchors": len(anchors),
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
