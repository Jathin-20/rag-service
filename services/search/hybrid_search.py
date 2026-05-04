"""Hybrid searcher – RRF fusion over dense and sparse vectors in Qdrant."""

import asyncio
from opentelemetry import context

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
            # M-1 fix: oversample prefetch to give RRF a deeper fusion pool
            prefetch_limit = top_k * 3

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
                        limit=prefetch_limit,
                        filter=qdrant_filter,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=query_sparse["indices"],
                            values=query_sparse["values"],
                        ),
                        using=QdrantManager.SPARSE_VECTOR_NAME,
                        limit=prefetch_limit,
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

        # Capture current OTEL context and propagate to the search thread
        current_context = context.get_current()
        
        def _wrapped_sync_search() -> list[ScoredChunk]:
            # Attach context to the new thread
            token = context.attach(current_context)
            try:
                from opentelemetry import trace
                from openinference.semconv.trace import SpanAttributes, OpenInferenceSpanKindValues
                tracer = trace.get_tracer("esther-rag")
                
                with tracer.start_as_current_span("retriever.search") as span:
                    span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.RETRIEVER.value)
                    span.set_attribute(SpanAttributes.INPUT_VALUE, "hybrid search query")
                    
                    results = _sync_search()
                    
                    # Semantic attributes for retrieval
                    for i, res in enumerate(results[:10]): # Log top 10 for trace brevity
                        prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{i}."
                        span.set_attribute(f"{prefix}document.id", res.metadata.get("document_id", "unknown"))
                        span.set_attribute(f"{prefix}document.score", res.score)
                        span.set_attribute(f"{prefix}document.content", res.text[:200] + "...")
                    
                    span.set_attribute(SpanAttributes.OUTPUT_VALUE, f"Found {len(results)} chunks")
                    return results
            finally:
                context.detach(token)

        return await asyncio.to_thread(_wrapped_sync_search)
