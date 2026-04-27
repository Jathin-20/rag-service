import logging
import asyncio
from core.state import EstherState
from dependencies import get_audit_logger, get_conversation_store

logger = logging.getLogger(__name__)

async def audit_node(state: EstherState) -> EstherState:
    """
    Wraps audit_logger.log() and conversation_store.add_turn().
    Both remain fire-and-forget (using asyncio.create_task).
    """
    audit_logger = await get_audit_logger()
    conversation_store = await get_conversation_store()
    
    # query_id should ideally be passed in or generated at the start
    # For compatibility with existing audit logs, we'll use a prefix or session_id
    query_id = f"v3_{state.get('session_id', 'unknown')}"
    
    # 1. Fire-and-forget JSON audit log
    asyncio.create_task(
        audit_logger.log(
            query_id=query_id,
            query_raw=state.get("query"),
            query_rewritten=state.get("rewritten_query"),
            intent=state.get("intent"),
            strategy_used=state.get("strategy_used"),
            confidence=state.get("confidence"),
            low_confidence_flag=state.get("confidence") == "LOW",
            escalated=state.get("escalated", False),
            chunks_retrieved=[
                f"{c.get('document_id')}:{c.get('chunk_index')}" 
                for c in state.get("context_chunks", [])
            ],
            answer=state.get("final_answer"),
            latency_ms=state.get("latency_ms", {}).get("total", 0),
            router_latency_ms=state.get("latency_ms", {}).get("router", 0),
            retrieval_latency_ms=state.get("latency_ms", {}).get("retrieval", 0),
            llm_latency_ms=state.get("latency_ms", {}).get("llm", 0),
            session_id=state.get("session_id"),
            tenant_id=state.get("tenant_id", ""),
            user_role=state.get("user_role", "employee"),
        )
    )
    
    # 2. Fire-and-forget Memory Turn
    session_id = state.get("session_id")
    if session_id and session_id != "stateless":
        asyncio.create_task(
            conversation_store.add_turn(
                session_id=session_id,
                user_query=state.get("query"), # Plan says original query
                ai_answer=state.get("final_answer"),
                intent=state.get("intent")
            )
        )
        
    return {}
