"""Query expansion service using Azure OpenAI."""

import asyncio
import logging
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

class QueryExpander:
    """Expand user query with synonyms to improve retrieval."""

    def __init__(self, llm_client: Any) -> None:
        # Extract underlying Langchain model from LLMClient
        self._model = getattr(llm_client, "_model", llm_client)

    async def expand(self, query: str) -> list[str]:
        """Generate exactly 2 short synonym phrases."""
        
        def _sync_expand() -> list[str]:
            sys_prompt = (
                "You are a strict synonyms generator. Generate exactly 2 short synonym phrases "
                "to improve retrieval for the given insurance query. "
                "CRITICAL: DO NOT add new topics, domains, or categories. "
                "Only provide lexical synonyms or close variations of the input words. "
                "Return ONLY a comma-separated list."
            )
            messages = [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=f"Query: {query}")
            ]
            try:
                response = self._model.invoke(messages)
                content = response.content.strip()
                parts = [p.strip() for p in content.split(",") if p.strip()]
                
                results = [query]
                for p in parts[:2]:
                    if p.lower() != query.lower():
                        results.append(p)
                # Ensure we return maximum of 3 strings
                return results[:3]
            except Exception as e:
                logger.error("Query expansion failed: %s", e)
                return [query]
                
        return await asyncio.to_thread(_sync_expand)
