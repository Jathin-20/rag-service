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

    async def rewrite_query(self, current_query: str, history: list[dict]) -> str:
        """Uses LLM to rewrite a query based on history if it contains pronouns/ellipses."""
        if not history: return current_query
        
        # Simple heuristic: don't burn an LLM call if query seems fully self-contained, 
        # but for safety in Phase 2a, we will just route it to the LLM to verify.
        
        history_text = "\n".join([f"{h['role'].upper()}: {h['content']}" for h in history])
        
        sys_prompt = (
            "You are a query rewriter. Look at the conversation history. "
            "If the new query is a follow-up (e.g., uses 'it', 'they', 'what about...'), "
            "rewrite it to be fully self-contained using context from the history. "
            "If it is already self-contained or changing the subject, return the original query exactly as-is. "
            "Respond ONLY with the final query string, nothing else."
        )
        
        try:
            messages = [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=f"History:\n{history_text}\n\nNew Query: {current_query}")
            ]
            response = await self.llm._model.ainvoke(messages)
            return response.content.strip()
        except Exception as e:
            logger.error(f"Query rewrite failed: {e}")
            return current_query
