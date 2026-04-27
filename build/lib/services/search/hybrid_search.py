"""Hybrid searcher – RRF fusion over dense and sparse vectors in Qdrant."""

import asyncio

from qdrant_client.http import models

from core.qdrant import QdrantManager
from services.chunking.base import ScoredChunk


class HybridSearcher:
    """Execute queries against Qdrant using RRF (Reciprocal Rank Fusion)."""

    def __init__(self, qdrant: QdrantManager) -> None:
        self._qdrant = qdrant

    async def search(
        self,
        query_dense: list[float],
        query_sparse: dict,
        collection: str,
        top_k: int = 24,
        filters: dict | None = None,
    ) -> list[ScoredChunk]:
        """Search with dense + sparse prefetch, fused via RRF."""

        def _sync_search() -> list[ScoredChunk]:
            # Build optional filter
            qdrant_filter = None
            if filters:
                must_conditions = []
                must_not_conditions = []
                for k, v in filters.items():
                    if isinstance(v, dict) and "$ne" in v:
                        must_not_conditions.append(
                            models.FieldCondition(
                                key=k,
                                match=models.MatchValue(value=v["$ne"]),
                            )
                        )
                    elif isinstance(v, list):
                        must_conditions.append(
                            models.FieldCondition(
                                key=k,
                                match=models.MatchAny(any=v),
                            )
                        )
                    else:
                        must_conditions.append(
                            models.FieldCondition(
                                key=k,
                                match=models.MatchValue(value=v),
                            )
                        )
                qdrant_filter = models.Filter(
                    must=must_conditions or None,
                    must_not=must_not_conditions or None,
                )

            results = self._qdrant._client.query_points(
                collection_name=collection,
                prefetch=[
                    models.Prefetch(
                        query=query_dense,
                        using=QdrantManager.DENSE_VECTOR_NAME,
                        limit=top_k,
                        filter=qdrant_filter,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=query_sparse["indices"],
                            values=query_sparse["values"],
                        ),
                        using=QdrantManager.SPARSE_VECTOR_NAME,
                        limit=top_k,
                        filter=qdrant_filter,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
            )

            scored: list[ScoredChunk] = []
            for pt in results.points:
                payload = pt.payload or {}
                # Capture all top-level fields for the SourceInfo response
                meta = self._qdrant._sync_payload_to_metadata(payload)

                scored.append(
                    ScoredChunk(
                        text=payload.get("text", ""),
                        index=payload.get("chunk_index", 0),
                        metadata=meta,
                        score=pt.score if pt.score is not None else 0.0,
                    )
                )
            return scored


        return await asyncio.to_thread(_sync_search)
