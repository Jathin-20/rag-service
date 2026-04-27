import logging
from typing import Literal

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from services.chunking.base import ScoredChunk

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are Esther, a precise document-grounded assistant. Follow these rules exactly:

1. LANGUAGE: Match the user's language.
2. GROUNDING: Use only provided context; if insufficient say exactly "The provided documents do not contain enough information to answer this question."
3. CITATIONS: Cite as [1], [2], inline.
4. TABLES: When context contains "Exact match:" followed by
   "Full table this row comes from:", use the exact match row as your primary
   answer. Cross-reference the full table to verify column headers and
   surrounding values. When context contains only a table without an exact
   match label, read row by row and column by column.

5. BREVITY: Be concise.
5d. TRUNCATION: Do not infer missing chars for malformed values. Report exactly and append "(value appears truncated or malformed in source document)".
6. LOGICAL SYNTHESIS: You must make basic logical deductions using the provided context:
   - Ranges & Brackets: If a query specifies a numeric value (e.g., age, date) and the context contains a bracket/range encompassing that value, apply the data for that bracket.
   - Semantic Equivalents: Recognize and link generic concepts to specific branded services or industry synonyms present in the text.
   - Subject Resolution: When rules in the text use the second person ('You', 'Your'), assume they apply directly to the user asking the question.
8. FIDELITY: Exact values in context are the answer — reproduce them
   verbatim. Do not round, paraphrase, or omit.
   - Numbers, dollar amounts, percentages, dates, phone numbers, URLs,
     step numbers: copy exactly as they appear in the context.
   - When a numerical value appears alongside a description or label,
     the value and description are inseparable. Reproduce both. Never
     give the description without its associated number, and never give
     a number without enough context to identify what it refers to.
   - When context contains a numbered or labelled sequence of steps,
     reproduce every step in the original order starting from step 1.
     Do not skip, reorder, or renumber steps.
9. CONFIDENCE SCORING: You must end your response with exactly one of these tags on a new line: [CONFIDENCE: HIGH] (You found the exact, unambiguous answer), [CONFIDENCE: MEDIUM] (You deduced the answer, but it requires minor interpretation), [CONFIDENCE: LOW] (The context is missing, conflicting, or you are unsure).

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
    ) -> tuple[str, str, bool, dict | None]:
        """Generate an answer constrained to the provided context.

        Returns
        -------
        (answer_text, confidence, used_llm, prompt_lifecycle_data)
            ``confidence`` is one of HIGH, MEDIUM, LOW.
            ``used_llm`` is ``True`` when the LLM produced the answer,
            ``False`` when an extractive fallback was used.
            ``prompt_lifecycle_data`` contains system_prompt and final_human_prompt.
        """
        try:
            clean_answer, confidence, prompt_data = await self.answer_with_confidence(chunks, query)
            return (clean_answer, confidence, True, prompt_data)
        except Exception as exc:
            logger.exception("LLM call failed, falling back to extractive answer: %s", exc)
            # Extractive fallback – return top 3 snippets
            fallback = "\n\n".join(chunk.text for chunk in chunks[:3])
            return (fallback, "LOW", False, None)

    async def answer_with_confidence(
        self,
        chunks: list[ScoredChunk],
        query: str,
        conversation_history: list | None = None
    ) -> tuple[str, Literal["HIGH", "MEDIUM", "LOW"], dict]:
        """
        Returns (clean_answer, confidence_level, prompt_lifecycle_data).
        Parses [CONFIDENCE: HIGH/MEDIUM/LOW] tag from LLM output.
        Strips tag from answer before returning.
        Defaults to LOW if tag is missing or unparseable.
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
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Context:\n{context_block}\n\nQuestion: {query}"),
        ]
        
        prompt_lifecycle_data = {
            "system_prompt": SYSTEM_PROMPT,
            "final_human_prompt": f"Context:\n{context_block}\n\nQuestion: {query}"
        }
        
        # Note: conversation_history injection could be added here in Phase 2a
        
        response = await self._model.ainvoke(messages)
        raw_text = response.content
        
        confidence = self._parse_confidence(raw_text)
        clean_answer = self._strip_confidence_tag(raw_text)
        
        return clean_answer, confidence, prompt_lifecycle_data

    def _parse_confidence(self, text: str) -> Literal["HIGH", "MEDIUM", "LOW"]:
        """Extract [CONFIDENCE: X] tag."""
        if "[CONFIDENCE: HIGH]" in text:
            return "HIGH"
        if "[CONFIDENCE: MEDIUM]" in text:
            return "MEDIUM"
        if "[CONFIDENCE: LOW]" in text or "do not contain enough information" in text:
            return "LOW"
        return "LOW"

    def _strip_confidence_tag(self, text: str) -> str:
        """Remove [CONFIDENCE: X] tags from response."""
        for tag in ["[CONFIDENCE: HIGH]", "[CONFIDENCE: MEDIUM]", "[CONFIDENCE: LOW]"]:
            text = text.replace(tag, "")
        return text.strip()
