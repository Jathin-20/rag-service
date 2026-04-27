"""Strategy interface — base protocol for all retrieval strategies."""

from __future__ import annotations

from typing import Any, Protocol

from services.chunking.base import ScoredChunk


class RetrievalStrategy(Protocol):
    """Every retrieval strategy must implement this interface."""

    async def execute(
        self,
        query: str,
        search_results: list[dict],
        filters: dict[str, Any],
        collection_name: str,
        qdrant: Any,
        top_k: int = 6,
    ) -> list[ScoredChunk]:
        """Execute the retrieval strategy and return chunks ready for LLM context."""
        ...
