"""Cross-encoder reranker for top search candidates using dicts."""

import asyncio
from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model = CrossEncoder(model_name)

    async def rerank(self, query: str, documents: list[dict], top_k: int) -> list[dict]:
        """Score documents against the query and sort to top_k."""
        def _sync_rerank() -> list[dict]:
            if not documents:
                return []
            
            pairs = [(query, doc.get("text", "")) for doc in documents]
            scores = self._model.predict(pairs)
            
            for doc, score in zip(documents, scores):
                doc["cross_encoder_score"] = float(score)
                
            sorted_docs = sorted(
                documents, 
                key=lambda x: x.get("cross_encoder_score", -999.0), 
                reverse=True
            )
            return sorted_docs[:top_k]

        return await asyncio.to_thread(_sync_rerank)
