"""Qdrant manager – collections and vector ingestion."""

import asyncio
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models


class QdrantManager:
    """Manage Qdrant collections and vector upserts."""

    DENSE_VECTOR_NAME = "all-MiniLM-L6-v2"
    SPARSE_VECTOR_NAME = "bm25"
    LATE_VECTOR_NAME = "colbertv2.0"

    def __init__(self, host: str = "localhost", port: int = 6333) -> None:
        self._client = QdrantClient(host=host, port=port)

    # ── collection management ───────────────────────────────────

    def create_collection_if_not_exists(
        self, name: str, dense_dim: int = 384, late_dim: int = 384
    ) -> None:
        """Idempotently create a collection with dense, sparse, and late vectors."""
        try:
            self._client.create_collection(
                collection_name=name,
                vectors_config={
                    self.DENSE_VECTOR_NAME: models.VectorParams(
                        size=dense_dim,
                        distance=models.Distance.COSINE,
                    ),
                    self.LATE_VECTOR_NAME: models.VectorParams(
                        size=late_dim,
                        distance=models.Distance.COSINE,
                    ),
                },
                sparse_vectors_config={
                    self.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    ),
                },
            )
        except Exception:
            # Collection already exists – idempotency check
            pass

    def list_collections(self) -> list[dict]:
        """Return a list of collection info dicts."""
        result = self._client.get_collections()
        return [
            {"name": c.name}
            for c in result.collections
        ]

    def delete_collection(self, name: str) -> None:
        """Delete a collection if it exists."""
        existing = {c.name for c in self._client.get_collections().collections}
        if name not in existing:
            raise ValueError(f"Collection '{name}' does not exist.")
        self._client.delete_collection(collection_name=name)

    # ── vector ingestion ────────────────────────────────────────

    async def upsert_chunks(
        self, collection_name: str, points: list[Any], batch_size: int = 32
    ) -> None:
        """Upload points in batches, offloading to a thread."""

        def _upsert():
            for start in range(0, len(points), batch_size):
                batch = points[start : start + batch_size]
                self._client.upsert(
                    collection_name=collection_name, points=batch
                )

        await asyncio.to_thread(_upsert)

    # ── context window expansion ────────────────────────────────
    
    async def get_chunk_window(
        self, collection_name: str, document_id: str, center_index: int, window_size: int = 2
    ) -> list[dict]:
        """Fetches the surrounding chunks for a given hit to provide macro-context."""
        def _fetch() -> list[dict]:
            from qdrant_client.http import models
            
            # Retrieve chunks within [center - window, center + window]
            min_idx = max(0, center_index - window_size)
            max_idx = center_index + window_size
            
            scroll_result, _ = self._client.scroll(
                collection_name=collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id", 
                            match=models.MatchValue(value=document_id)
                        ),
                        models.FieldCondition(
                            key="chunk_index", 
                            range=models.Range(gte=min_idx, lte=max_idx)
                        ),
                    ]
                ),
                limit=window_size * 2 + 1,
                with_payload=True,
                with_vectors=False,
            )
            
            # Sort by index to maintain reading order
            payloads = [pt.payload for pt in scroll_result if pt.payload]
            payloads.sort(key=lambda x: x.get("chunk_index", 0))
            return payloads

        return await asyncio.to_thread(_fetch)
