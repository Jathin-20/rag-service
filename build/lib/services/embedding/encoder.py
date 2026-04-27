"""Embedding encoder – dense, sparse, and late-interaction models."""

import asyncio
from typing import Any


class EmbeddingEncoder:
    """Initialize and execute dense, sparse, and late-interaction embedding models.

    Models are loaded once at construction time and reused for every call.
    """

    def __init__(
        self,
        dense_model_name: str = "all-MiniLM-L6-v2",
        sparse_model_name: str = "bm25",
        late_model_name: str = "colbertv2.0",
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._batch_size = batch_size
        self._dense_model = SentenceTransformer(dense_model_name)

        # Sparse model (BM25 via Qdrant's built-in support – we just need
        # to produce compatible dicts; using a simple TF approach as placeholder
        # since actual BM25 is handled by Qdrant sparse vectors).
        self._sparse_model_name = sparse_model_name

        # Late-interaction: ColBERT requires specialised libraries (e.g.
        # RAGatouille / PyLate) that are not sentence-transformers compatible.
        # Reuse the dense model so vector dimensions stay consistent with the
        # Qdrant collection config; swap in a real ColBERT encoder later.
        self._late_model_name = late_model_name
        self._late_model = self._dense_model

    # ── document embedding ──────────────────────────────────────

    async def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[Any], list[Any], list[Any]]:
        """Return (dense_vectors, sparse_vectors, late_vectors) for a batch of texts."""

        def _encode() -> tuple[list, list, list]:
            dense_vecs: list = []
            sparse_vecs: list = []
            late_vecs: list = []

            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]

                # Dense
                d = self._dense_model.encode(batch, show_progress_bar=False).tolist()
                dense_vecs.extend(d)

                # Sparse – simple term-frequency dict per text
                for text in batch:
                    sparse_vecs.append(self._text_to_sparse(text))

                # Late-interaction
                l = self._late_model.encode(batch, show_progress_bar=False).tolist()
                late_vecs.extend(l)

            return dense_vecs, sparse_vecs, late_vecs

        return await asyncio.to_thread(_encode)

    # ── query embedding ─────────────────────────────────────────

    async def embed_query(self, text: str) -> tuple[list, dict]:
        """Return (dense_vector, sparse_vector) for a single query."""

        def _encode() -> tuple[list, dict]:
            dense = self._dense_model.encode([text], show_progress_bar=False)[0].tolist()
            sparse = self._text_to_sparse(text)
            return dense, sparse

        return await asyncio.to_thread(_encode)

    # ── helpers ──────────────────────────────────────────────────

    @staticmethod
    def _text_to_sparse(text: str) -> dict:
        """
        Produce a sparse vector with stable vocabulary indices.
        Uses hash-based token indexing so vectors are comparable
        across documents (unlike sequential indices which are not).
        """
        tokens = text.lower().split()
        freq: dict[int, float] = {}
        for token in tokens:
            idx = abs(hash(token)) % 30000
            freq[idx] = freq.get(idx, 0) + 1.0
        return {
            "indices": list(freq.keys()),
            "values": list(freq.values()),
        }
