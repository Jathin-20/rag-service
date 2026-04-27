import logging
import json
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

class AmbiguityDetector:
    """Dynamically detects ambiguity by analyzing the question vs. retrieved context via LLM."""

    def __init__(self, llm: Any, score_gap_threshold: float = 0.05):
        self.llm = llm
        self.score_gap_threshold = score_gap_threshold

    async def detect(self, query: str, search_results: list[Any], history: list[dict]) -> tuple[bool, str | None, list[str]]:
        """
        Returns (is_ambiguous, clarification_question, options).
        Uses a fast heuristic signal to trigger a deeper LLM assessment.
        """
        if not search_results:
            return False, None, []

        def get_score(res):
            return res.get("_rrf_score", 0.0) if isinstance(res, dict) else getattr(res, "score", 0.0)

        # ── 1. FAST SIGNAL: Heuristic Pre-Filter ──────────────────────────
        # We only invoke the "LLM Jury" if there is a statistical reason to suspect ambiguity
        trigger_llm = False
        
        # Signal A: Score Gap is very narrow (Top 2 results are equally relevant)
        if len(search_results) >= 2:
            gap = get_score(search_results[0]) - get_score(search_results[1])
            if gap < self.score_gap_threshold:
                trigger_llm = True
                logger.info("Ambiguity Signal [Score Gap]: %.4f (Triggering LLM Assessor)", gap)

        # Signal B: Short, broad query (Under 6 words)
        words = query.split()
        if len(words) < 6:
            trigger_llm = True
            logger.info("Ambiguity Signal [Short Query]: %d words (Triggering LLM Assessor)", len(words))

        if not trigger_llm:
            return False, None, []

        # ── 2. DYNAMIC DISCOVERY: LLM Assessment ───────────────────────────
        # Analysis: Look at the top chunks to see if they offer conflicting "paths" (plans/categories)
        context_preview = ""
        for i, res in enumerate(search_results[:5], 1):
            text = res.get("text", "") if isinstance(res, dict) else getattr(res, "text", "")
            meta = res.get("metadata", {}) if isinstance(res, dict) else getattr(res, "metadata", {})
            fname = meta.get("file_name", "Unknown File")
            context_preview += f"\nChunk [{i}] (File: {fname}): {text[:300]}..."

        sys_prompt = (
            "You are a STRICT RAG Ambiguity Assessor. Analyze a user query relative to the PROVIDED search results. "
            "Your ONLY goal is to determine if the query spans multiple DISTINCT high-level Plans or Documents. "
            "\n\nSTRICT GROUNDING RULES:"
            "\n1. NO HALLUCINATIONS: Do NOT invent options based on general knowledge (e.g. do not suggest 'Investment' if it's not in the context)."
            "\n2. VERBATIM EXTRACTION: Every option in the 'options' list MUST be explicitly mentioned as a distinct category or plan in the provided Context Preview."
            "\n3. ONE-LAYER ONLY: Only clarify high-level forks (Medical vs Dental). Never drill into sub-topics (Costs vs Benefits) within the same plan."
            "\n4. NO-OP RULE: If the results are all about a single subject, or if the user has already specified the plan, is_ambiguous=false."
            "\n5. If in doubt, favor False. It is better to give a direct answer than to funnel the user into a hallucinated choice."
            "\n\nOutput ONLY JSON: "
            '{"is_ambiguous": bool, "clarification_question": "...", "options": ["Option A", "Option B"]}'
        )

        human_msg = f"User Query: {query}\n\nRetrieved Context:{context_preview}"

        try:
            messages = [SystemMessage(content=sys_prompt), HumanMessage(content=human_msg)]
            response = await self.llm._model.ainvoke(messages)
            
            # Extract JSON from response (handling potential markdown wrapping)
            content = response.content.strip()
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "").strip()
            
            data = json.loads(content)
            
            if data.get("is_ambiguous"):
                options = data.get("options", [])
                logger.info("TRIGGER: Ambiguity detected via Contextual Discovery. Options: %s. Question: %s", 
                            options, data.get("clarification_question"))
                return True, data.get("clarification_question"), options
            
            return False, None, []
        except Exception as e:
            logger.error(f"Dynamic Ambiguity Assessment failed: {e}")
            return False, None, []
