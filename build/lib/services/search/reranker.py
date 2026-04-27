"""Cross-encoder reranker for top search candidates."""

import asyncio

from sentence_transformers import CrossEncoder

from services.chunking.base import ScoredChunk


class CrossEncoderReranker:
    """Rerank search results using a cross-encoder scoring model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model = CrossEncoder(model_name)

    async def rerank(
        self, query: str, chunks: list[ScoredChunk]
    ) -> list[ScoredChunk]:
        """Score (query, chunk) pairs and return chunks sorted descending by score."""

        def _sync_rerank() -> list[ScoredChunk]:
            pairs = [(query, c.text) for c in chunks]
            scores = self._model.predict(pairs)
            for chunk, score in zip(chunks, scores):
                chunk.score = float(score)
            return sorted(chunks, key=lambda c: c.score, reverse=True)

        return await asyncio.to_thread(_sync_rerank)
