"""Route – POST /ask (question answering with agentic routing, timing, and enriched observability)."""

import time
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException

from api.models.query import QueryRequest, QueryResponse
from core.auth import oauth2_scheme, require_permission
from core.graph import compiled_graph
from core.state import EstherState

logger = logging.getLogger(__name__)
router = APIRouter()

_STRATEGY_NORM = {
    "VisionFallback": "lookup",
    "clarification": "lookup",
}

@router.post("/ask", response_model=QueryResponse, status_code=200, tags=["Question Answering"])
async def ask(
    request: QueryRequest,
    token: str = Depends(oauth2_scheme),
    current_user: dict = Depends(require_permission("query_documents")),
) -> QueryResponse:
    """v3.0 RAG query flow using LangGraph for modular state management."""

    request_start = time.perf_counter()

    effective_tenant_id = request.tenant_id or current_user.get("tenant_id")
    effective_user_role = (current_user.get("roles") or ["VIEWER"])[0]

    # 1. Assemble Initial State
    initial_state: EstherState = {
        # Input from request
        "query": request.query,
        "session_id": request.session_id,
        "tenant_id": effective_tenant_id,
        "user_role": effective_user_role,
        "collection_name": request.collection_name,
        "top_k": request.top_k or 6,
        "min_score": request.min_score,
        "document_id": request.document_id,
        "file_name": request.file_name,
        "source": request.source,
        "document_type": request.document_type,
        "tags": request.tags or [],
        "metadata_filters": request.metadata_filters or {},
        "allow_unfiltered_search": request.allow_unfiltered_search or False,
        "include_context": request.include_context or False,
        
        # Pipeline state — initialise empty
        "rewritten_query":None,
        "intent":None,
        "strict_filters":None,
        "search_results":[],
        "top_chunks":[],
        "answer_text":None,
        "confidence":None,
        "pages_to_scan":[],
        "vision_answer":None,
        "steps_taken":0,
        "final_answer":None,
        "strategy_used":None,
        "escalated":False,
        "clarification_needed":False,
        "clarification_question":None,
        "clarification_options":None,
        "sources":[],
        "source_locations":[],
        "citation_map":{},
        "context_chunks":[],
        "matched_chunks":0,
        "latency_ms": {"total": 0, "router": 0, "retrieval": 0, "llm": 0},
        "jwt_token": token,
        "jwt_user_id": current_user.get("sub"),
    }

    # 2. Invoke Graph
    try:
        final_state = await compiled_graph.ainvoke(initial_state)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Graph invocation failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    # 3. Calculate Final Latency
    total_ms = int((time.perf_counter() - request_start) * 1000)

    # 4. Assemble Response (matches handoff Section 2.4)
    # Map back to QueryResponse model (AskResponse in plan)
    return QueryResponse(
        answer=                  final_state["final_answer"] or "",
        collection=              final_state["collection_name"],
        matched_chunks=          final_state["matched_chunks"] or len(final_state["top_chunks"]),
        sources=                 final_state["sources"],
        context=                 final_state["context_chunks"] if final_state["include_context"] else None,
        intent=                  final_state["intent"],
        strategy_used=           _STRATEGY_NORM.get(
            final_state.get("strategy_used") or "lookup",
            final_state.get("strategy_used") or "lookup",
        ),
        confidence=              final_state["confidence"] or "LOW",
        low_confidence_flag=     final_state["confidence"] == "LOW",
        escalated=               final_state["escalated"],
        clarification_needed=    final_state["clarification_needed"],
        clarification_question=  final_state["clarification_question"],
        clarification_options=   final_state["clarification_options"],
        latency_ms=              total_ms,
        router_latency_ms=       final_state["latency_ms"].get("router"),
        retrieval_latency_ms=    final_state["latency_ms"].get("retrieval"),
        llm_latency_ms=          final_state["latency_ms"].get("llm"),
        source_locations=        final_state["source_locations"],
        citation_map=            final_state["citation_map"],
        query_id=                str(uuid.uuid4()),
        query_rewritten=         final_state.get("rewritten_query"),
        filters_applied=         final_state["strict_filters"] or {},
        used_llm=                final_state["confidence"] in ("HIGH", "MEDIUM")
    )
