import json
import logging
from datetime import datetime, timezone
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

class ConversationStore:
    def __init__(self, redis_manager: Any, llm_client: Any):
        self.redis = redis_manager
        self.llm = llm_client
        self.max_turns = 5
        self.ttl_seconds = 14400 # 4 hours

    async def get_history(self, session_id: str) -> list[dict]:
        if session_id == "stateless": return []
        client = await self.redis.get_client()
        if not client: return []

        try:
            raw_data = await client.get(f"conv:{session_id}")
            return json.loads(raw_data) if raw_data else []
        except Exception as e:
            logger.error(f"Failed to get history: {e}")
            return []

    async def add_turn(self, session_id: str, user_query: str, ai_answer: str, intent: str) -> None:
        if session_id == "stateless": return
        client = await self.redis.get_client()
        if not client: return

        try:
            history = await self.get_history(session_id)
            new_turn = {
                "role": "user", "content": user_query, "intent": intent, 
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            ai_turn = {
                "role": "assistant", "content": ai_answer, "intent": intent,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            
            history.extend([new_turn, ai_turn])
            
            # Keep only the last N turns (user + ai pairs)
            if len(history) > self.max_turns * 2:
                history = history[-(self.max_turns * 2):]

            await client.setex(f"conv:{session_id}", self.ttl_seconds, json.dumps(history))
        except Exception as e:
            logger.error(f"Failed to save history: {e}")

    def _is_follow_up(self, query: str) -> bool:
        """Determines if the query likely needs context resolution (pronouns/ellipses)."""
        markers = {"it", "they", "them", "this", "that", "those", "their", "his", "her", "about", "instead", "else"}
        words = set(query.lower().split())
        return bool(words.intersection(markers))

    async def rewrite_query(self, current_query: str, history: list[dict]) -> str:
        """Uses LLM to rewrite a query based on history ONLY if it's a follow-up or clarification response."""
        if not history: return current_query
        
        # 1. Detect if the User is responding to a Clarification Question
        # We check the last AI message in history
        last_ai_msg = ""
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                last_ai_msg = msg.get("content", "")
                break
        
        is_responding_to_clarification = (
            "[Clarification]" in last_ai_msg or 
            "Which plan" in last_ai_msg or 
            "select an option" in last_ai_msg.lower()
        )
        
        is_follow_up = self._is_follow_up(current_query)
        logger.info("Rewriter Signal: hist_len=%d, is_follow_up=%s, represents_clarification_choice=%s", 
                    len(history), is_follow_up, is_responding_to_clarification)
        
        # 2. Heuristic check: If it's a clean question with no pronouns AND not a clarification response, skip LLM
        if not is_responding_to_clarification and not is_follow_up:
            logger.info("Query rewrite skipped (heuristic: self-contained): '%s'", current_query)
            return current_query
        
        history_text = "\n".join([f"{h['role'].upper()}: {h['content']}" for h in history])
        
        sys_prompt = (
            "You are a strict query rewriter. Look at the conversation history. "
            "Your job is to: "
            "\n1. Resolve pronouns (it, they, that). ONLY resolve 'this plan' to a specific plan (like Delta Dental) if it was the ONLY plan mentioned in the literally PREVIOUS turn. "
            "\n2. Combine a user's selection/response with their previous intent if they are answering a clarification."
            "\n3. IMPORTANT: If the user has changed the subject, or if their query is general (e.g., 'What is a deductible?'), do NOT merge—respond verbatim. Over-merging causes errors."
            "\n\nExample Merge:"
            "\nUSER: How much is the coinsurance?"
            "\nASSISTANT: [Clarification] Which plan?"
            "\nUSER: Delta Dental"
            "\nRESULT: How much is the coinsurance for Delta Dental?"
            "\n\nExample Topic Switch:"
            "\nASSISTANT: [Clarification] Which plan?"
            "\nUSER: What is a deductible?"
            "\nRESULT: What is a deductible?"
            "\n\nCRITICAL: Respond ONLY with the final query string."
        )
        
        try:
            messages = [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=f"History:\n{history_text}\n\nNew Query: {current_query}")
            ]
            response = await self.llm._model.ainvoke(messages)
            rewritten = response.content.strip()
            if rewritten != current_query:
                logger.info("Query rewritten (Context Merge): '%s' -> '%s'", current_query, rewritten)
            return rewritten
        except Exception as e:
            logger.error(f"Query rewrite failed: {e}")
            return current_query
