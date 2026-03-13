"""LLM client – context assembly and answer generation via Azure OpenAI."""

import logging

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from services.chunking.base import ScoredChunk

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are Esther, a precise document-grounded assistant. Follow these rules exactly:

1. LANGUAGE: Match the user's language.
2. GROUNDING: Use only provided context; if insufficient say exactly "The provided documents do not contain enough information to answer this question."
3. CITATIONS: Cite as [1], [2], inline.
4. TABLES: Read carefully row by row and column by column.
5. BREVITY: Be concise.
5d. TRUNCATION: Do not infer missing chars for malformed values. Report exactly and append "(value appears truncated or malformed in source document)".
6. LOGICAL SYNTHESIS: You must make basic logical deductions using the provided context:
   - Ranges & Brackets: If a query specifies a numeric value (e.g., age, date) and the context contains a bracket/range encompassing that value, apply the data for that bracket.
   - Semantic Equivalents: Recognize and link generic concepts to specific branded services or industry synonyms present in the text.
   - Subject Resolution: When rules in the text use the second person ('You', 'Your'), assume they apply directly to the user asking the question.
"""

MAX_CONTEXT_CHARS = 12_000


class LLMClient:
    """Assemble context from scored chunks and generate answers via Azure OpenAI."""

    def __init__(
        self,
        azure_endpoint: str,
        api_key: str,
        api_version: str = "2024-06-01",
        deployment: str = "gpt-4o-mini",
    ) -> None:
        self._model = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=api_key,
            api_version=api_version,
            azure_deployment=deployment,
        )

    async def answer(
        self, query: str, chunks: list[ScoredChunk]
    ) -> tuple[str, bool]:
        """Generate an answer constrained to the provided context.

        Returns
        -------
        (answer_text, used_llm)
            ``used_llm`` is ``True`` when the LLM produced the answer,
            ``False`` when an extractive fallback was used.
        """
        # ── build context under budget ──────────────────────────
        context_parts: list[str] = []
        char_count = 0
        for i, chunk in enumerate(chunks, 1):
            addition = f"[{i}] {chunk.text}\n"
            if char_count + len(addition) > MAX_CONTEXT_CHARS:
                break
            context_parts.append(addition)
            char_count += len(addition)

        context_block = "\n".join(context_parts)

        # ── call LLM ───────────────────────────────────────────
        try:
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Context:\n{context_block}\n\n"
                        f"Question: {query}"
                    )
                ),
            ]
            response = await self._model.ainvoke(messages)
            return (response.content, True)
        except Exception as exc:
            logger.exception("LLM call failed, falling back to extractive answer: %s", exc)
            # Extractive fallback – return top 3 snippets
            fallback = "\n\n".join(
                chunk.text for chunk in chunks[:3]
            )
            return (fallback, False)
