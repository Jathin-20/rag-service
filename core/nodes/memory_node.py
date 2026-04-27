import logging
from core.state import EstherState
from dependencies import get_conversation_store

logger = logging.getLogger(__name__)

async def memory_node(state: EstherState) -> EstherState:
    """
    Wraps ConversationStore.rewrite(). 
    Reads session history from Redis and rewrites the query if necessary.
    """
    session_id = state.get("session_id")
    query = state.get("query")
    
    query_rewritten = None
    
    if session_id and session_id != "stateless":
        conversation_store = await get_conversation_store()
        history = await conversation_store.get_history(session_id)
        if history:
            rewritten = await conversation_store.rewrite_query(query, history)
            if rewritten != query:
                query_rewritten = rewritten
                logger.info("Query rewritten: '%s' -> '%s'", query, query_rewritten)
    
    return {
        "rewritten_query": query_rewritten
    }
