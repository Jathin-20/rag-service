"""AgenticQueryRouter — intent classifier using gpt-4o-mini (max_tokens=10)."""

import asyncio
import logging
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

# M-4 fix: static instructions separated from user query.
# The user query is passed via HumanMessage to prevent prompt injection.
CLASSIFICATION_SYSTEM_PROMPT = """\
You are a query intent classifier for a benefits and HR document system.
Classify the user's query into exactly one of: LOOKUP, AGGREGATION, COMPARISON, SUMMARY

LOOKUP = asking for one specific fact, value, definition, or a single person's rule (e.g., "What is the deductible?", "How much does a 50 year old pay?").
AGGREGATION = asking for a list, summary, or complete enumeration of
multiple items. Route to AGGREGATION when the query:
- Uses plural nouns asking for all instances ("what are the options",
  "what benefits are available", "what conditions are covered")
- Uses list-requesting language ("list all", "what are all the",
  "give me all", "enumerate")
- Uses "who are the" or "what are the" followed by a plural noun
  ("who are the providers", "what are the plans", "what are the steps")
- Contains words like "all", "every", "each", "complete list", "full list"
- Asks about availability or inclusion in general ("what is included",
  "what is offered", "what is available")
Any query where answering correctly requires retrieving multiple distinct
items MUST be classified as AGGREGATION.
COMPARISON = comparing across multiple plans, tiers, or providers.
SUMMARY = asking for a concise summary, recap, or overview of a document or topic.

Respond with exactly one word: LOOKUP, AGGREGATION, COMPARISON, or SUMMARY."""

VALID_INTENTS = {"LOOKUP", "AGGREGATION", "COMPARISON", "SUMMARY"}


class AgenticQueryRouter:
    """Classify user queries into retrieval intents via a single LLM call."""

    def __init__(self, llm_model: Any) -> None:
        self._model = llm_model

    async def classify(self, query: str) -> str:
        """Return one of LOOKUP, AGGREGATION, COMPARISON, SUMMARY. Defaults to LOOKUP on failure."""

        def _sync_classify() -> str:
            try:
                # M-4 fix: user query isolated in HumanMessage to prevent
                # prompt injection from reaching the system instructions
                messages = [
                    SystemMessage(content=CLASSIFICATION_SYSTEM_PROMPT),
                    HumanMessage(content=query),
                ]
                response = self._model.invoke(messages, max_tokens=10)
                intent = response.content.strip().upper()
                # Normalise: strip punctuation, take first word
                intent = intent.split()[0].strip(".,;:!?\"'") if intent else ""
                if intent not in VALID_INTENTS:
                    logger.warning(
                        "Router returned invalid intent '%s' for query '%s', defaulting to LOOKUP",
                        intent, query[:80]
                    )
                    return "LOOKUP"
                return intent
            except Exception as exc:
                logger.warning("Router classification failed, defaulting to LOOKUP: %s", exc)
                return "LOOKUP"

        return await asyncio.to_thread(_sync_classify)
