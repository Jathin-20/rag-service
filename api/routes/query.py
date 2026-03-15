"""Route – POST /ask (question answering with agentic routing, timing, and enriched observability)."""

import asyncio
import logging
import os
import time
import uuid
import base64
import fitz  # PyMuPDF
import re
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from api.models.query import QueryRequest, QueryResponse, SourceItem, ContextChunk
from dependencies import (
    get_searcher,
    get_embedder,
    get_llm,
    get_query_expander,
    get_new_reranker,
    get_qdrant,
    get_router,
    get_audit_logger,
    get_conversation_store,
    get_vision_service,
)
from services.chunking.base import ScoredChunk
from services.routing.strategies.lookup import LookupStrategy
from services.routing.strategies.aggregation import AggregationStrategy

logger = logging.getLogger(__name__)
router = APIRouter()


async def get_page_image_base64(file_path: str, page_number: int) -> str | None:
    """Renders a PDF page to a base64 image using PyMuPDF."""
    try:
        if not os.path.exists(file_path):
            logger.error(f"PDF not found: {file_path}")
            return None
            
        doc = fitz.open(file_path)
        # fitz uses 0-indexed pages
        page = doc.load_page(max(0, page_number - 1))
        
        # Render to a high-res pixmap
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img_bytes = pix.tobytes("jpg")
        
        doc.close()
        return base64.b64encode(img_bytes).decode("utf-8")
    except Exception as e:
        logger.error(f"Error rendering PDF page {page_number} for {file_path}: {e}")
        return None


@router.post("/ask", response_model=QueryResponse, status_code=200, tags=["Question Answering"])
async def ask(
    request: QueryRequest,
    searcher: Any = Depends(get_searcher),
    embedder: Any = Depends(get_embedder),
    llm: Any = Depends(get_llm),
    reranker: Any = Depends(get_new_reranker),
    expander: Any = Depends(get_query_expander),
    qdrant: Any = Depends(get_qdrant),
    query_router: Any = Depends(get_router),
    audit_logger: Any = Depends(get_audit_logger),
    conversation_store: Any = Depends(get_conversation_store),
    vision_service: Any = Depends(get_vision_service),
) -> QueryResponse:
    """v3.0 RAG query flow with sub-stage timing and UI-compliant response."""

    request_start = time.perf_counter()
    query_id = str(uuid.uuid4())

    # ── 1. Memory & Query Rewrite ─────────────────────────────────
    final_query = request.query
    query_rewritten = None
    
    if request.session_id and request.session_id != "stateless":
        history = await conversation_store.get_history(request.session_id)
        if history:
            rewritten = await conversation_store.rewrite_query(request.query, history)
            if rewritten != request.query:
                final_query = rewritten
                query_rewritten = final_query
                logger.info("Query rewritten: '%s' -> '%s'", request.query, final_query)

    # ── 2. Build Filters ──────────────────────────────────────────
    strict_filters: dict[str, Any] = {}
    for key, value in (
        ("tenant_id", request.tenant_id),
        ("document_id", request.document_id),
        ("file_name", request.file_name),
        ("source", request.source),
        ("document_type", request.document_type),
    ):
        if value is not None:
            strict_filters[key] = value

    if request.tags:
        strict_filters["tags"] = request.tags
    if request.metadata_filters:
        for k, v in request.metadata_filters.items():
            strict_filters[f"metadata.{k}"] = v

    if not request.allow_unfiltered_search and not strict_filters:
        raise HTTPException(status_code=400, detail="Metadata filter required.")

    # ── 2. Stage: Router + Initial Search (Parallel) ─────────────
    # We time the whole block but capture individual ms if possible.
    
    async def _timed_router():
        start = time.perf_counter()
        intent = await query_router.classify(final_query)
        return intent, int((time.perf_counter() - start) * 1000)

    async def _run_search_inner() -> list[dict]:
        expanded_queries = await expander.expand(final_query)
        fetch_limit = max(request.top_k * 4, 20)

        pool: dict[str, dict] = {}
        for q in expanded_queries:
            dense, sparse = await embedder.embed_query(q)
            candidates = await searcher.search(
                query_dense=dense,
                query_sparse=sparse,
                collection=request.collection_name,
                top_k=fetch_limit,
                filters=strict_filters,
            )
            for c in candidates:
                doc_id = c.metadata.get("document_id") or c.metadata.get("doc_id") or "unknown"
                key = f"{doc_id}_{c.index}"
                score = getattr(c, "score", 0.0)
                if key not in pool or score > pool[key].get("_rrf_score", 0.0):
                    d = c.metadata.copy()
                    d["text"] = c.text
                    d["chunk_index"] = c.index
                    d["_rrf_score"] = score
                    pool[key] = d
        return sorted(pool.values(), key=lambda x: x.get("_rrf_score", 0.0), reverse=True)

    retrieval_start = time.perf_counter()
    (intent, router_ms), search_results = await asyncio.gather(
        _timed_router(),
        _run_search_inner(),
    )

    if not search_results:
        retrieval_ms = int((time.perf_counter() - retrieval_start) * 1000)
        await audit_logger.log(
            query_id=query_id, query_raw=request.query, query_rewritten=query_rewritten,
            intent=intent, strategy_used="none", confidence="LOW",
            low_confidence_flag=True, escalated=True, chunks_retrieved=[],
            answer="No results found.", latency_ms=int((time.perf_counter() - request_start) * 1000),
            router_latency_ms=router_ms, retrieval_latency_ms=retrieval_ms,
            session_id=request.session_id, tenant_id=request.tenant_id, user_role=request.user_role
        )
        raise HTTPException(status_code=404, detail="No matching context found.")

    # ── 3. Stage: Retrieval (Strategy Dispatch) ──────────────────
    if intent == "AGGREGATION":
        strategy_used_name = "aggregation"
        strategy = AggregationStrategy(reranker=reranker)
        context_data: list[dict] = await strategy.execute(
            query=final_query,
            search_results=search_results,
            filters=strict_filters,
            collection_name=request.collection_name,
            qdrant=qdrant,
            top_k=request.top_k,
        )
    elif intent == "COMPARISON":
        from services.routing.strategies.comparison import ComparisonStrategy
        strategy_used_name = "comparison"
        strategy = ComparisonStrategy(reranker=reranker)
        context_data: list[dict] = await strategy.execute(
            query=final_query,
            embedder=embedder,
            searcher=searcher,
            qdrant=qdrant,
            collection_name=request.collection_name,
            filters=strict_filters,
            llm=llm,
            top_k=request.top_k,
        )
    else:
        strategy_used_name = "lookup"
        strategy = LookupStrategy(reranker=reranker)
        context_data: list[dict] = await strategy.execute(
            query=final_query,
            search_results=search_results,
            filters=strict_filters,
            collection_name=request.collection_name,
            qdrant=qdrant,
            top_k=request.top_k,
        )

    # Map dictionaries back to ScoredChunk objects for downstream LLM & UI steps
    top_chunks = [
        ScoredChunk(
            text=c.get("text", ""),
            index=c.get("chunk_index", 0),
            metadata=c.get("metadata", {}),
            score=float(c.get("score", 1.0))
        )
        for c in context_data
    ]
    
    retrieval_ms = int((time.perf_counter() - retrieval_start) * 1000)

    if not top_chunks:
        raise HTTPException(status_code=404, detail="No chunks met quality threshold.")

    # ── 4. Stage: LLM Answer ─────────────────────────────────────
    llm_start = time.perf_counter()
    answer_text, confidence, prompt_info = await llm.answer_with_confidence(top_chunks, final_query)
    llm_ms = int((time.perf_counter() - llm_start) * 1000)

    # ── 5. Vision Fallback Interceptor (Array Iterator) ──────────
    low_confidence = confidence == "LOW"
    escalated = low_confidence
    
    if low_confidence and top_chunks:
        logger.info(f"DEBUG: Low confidence. Initiating Array Vision Fallback...")
        
        meta = top_chunks[0].metadata or {}
        file_name = meta.get("file_name") or getattr(top_chunks[0], "file_name", None)
        # Grab the array of pages (fallback to single page if not aggregation)
        page_list = meta.get("page_number_list", [meta.get("page_number") or getattr(top_chunks[0], "page_number", None)])
        
        if file_name and page_list:
            file_path = os.path.join("uploads", file_name)
            
            # Iterate through the first 3 pages found in the context window
            for page_num in page_list[:3]:
                if not page_num: continue
                
                logger.info(f"DEBUG: Vision Attempt -> Page: {page_num}")
                base64_img = await get_page_image_base64(file_path, page_num)
                
                if base64_img:
                    v_answer, v_conf = await vision_service.execute(final_query, base64_img)
                    
                    if v_conf == "HIGH":
                        logger.info(f"DEBUG: Vision SUCCESS on Page {page_num}.")
                        answer_text = v_answer
                        confidence = "HIGH"
                        escalated = False
                        strategy_used_name = "VisionFallback"
                        break
                    else:
                        logger.warning(f"DEBUG: Page {page_num} did not contain the answer.")
                else:
                    logger.error(f"DEBUG: Image rendering failed for path: {file_path}, page: {page_num}")

    # ── 6. Observability & Escalation ────────────────────────────
    total_ms = int((time.perf_counter() - request_start) * 1000)

    # Build ContextChunks (Task 4)
    context_chunks = [
        ContextChunk(
            text=c.text,
            file_name=c.metadata.get("file_name") or c.metadata.get("filename") or "unknown",
            document_id=c.metadata.get("document_id") or c.metadata.get("doc_id") or "unknown",
            tenant_id=c.metadata.get("tenant_id") or "unknown",
            chunk_index=c.index,
            score=round(float(c.score), 4),
            rank=idx + 1,
            section_heading=c.metadata.get("section_heading") or c.metadata.get("heading"),
            metadata=c.metadata.get("metadata"),
        )
        for idx, c in enumerate(top_chunks)
    ]

    # Task 5: Fire-and-forget JSON audit log
    await audit_logger.log(
        query_id=query_id,
        query_raw=request.query,
        query_rewritten=query_rewritten,
        intent=intent,
        strategy_used=strategy_used_name,
        confidence=confidence,
        low_confidence_flag=low_confidence,
        escalated=escalated,
        chunks_retrieved=[f"{c.document_id}:{c.chunk_index}" for c in context_chunks],
        answer=answer_text,
        latency_ms=total_ms,
        router_latency_ms=router_ms,
        retrieval_latency_ms=retrieval_ms,
        llm_latency_ms=llm_ms,
        session_id=request.session_id,
        tenant_id=request.tenant_id,
        user_role=request.user_role,
    )

    # Build Prompt Lifecycle Data
    extracted_entities = getattr(strategy, "extracted_entities", None) if intent == "COMPARISON" else None
    
    prompt_lifecycle = {
        "raw_query": request.query,
        "rewritten_query": query_rewritten,
        "strategy_manipulation": {"extracted_entities": extracted_entities} if extracted_entities else None,
        "system_prompt": prompt_info.get("system_prompt", ""),
        "final_llm_prompt": prompt_info.get("final_human_prompt", "")
    } if prompt_info else None

    # ── 6. Build UI Response (Task 1) ────────────────────────────
    sources = [
        SourceItem(
            file_name=c.file_name,
            document_id=c.document_id,
            tenant_id=c.tenant_id,
            chunk_index=c.chunk_index,
            score=c.score,
        )
        for c in context_chunks[:request.top_k]
    ]

    resp = QueryResponse(
        answer=answer_text,
        collection=request.collection_name,
        matched_chunks=len(top_chunks),
        filters_applied=strict_filters,
        sources=sources,
        used_llm=True,  # Extractive fallback already returns confidence=LOW
        context=context_chunks,
        query_id=query_id,
        query_rewritten=query_rewritten,
        intent=intent,
        strategy_used=strategy_used_name,
        confidence=confidence,
        low_confidence_flag=low_confidence,
        escalated=escalated,
        latency_ms=total_ms,
        router_latency_ms=router_ms,
        retrieval_latency_ms=retrieval_ms,
        llm_latency_ms=llm_ms,
        prompt_lifecycle=prompt_lifecycle
    )

    # ── 6. Save Memory Turn (Fire-and-forget) ─────────────────────
    if request.session_id and request.session_id != "stateless":
        asyncio.create_task(
            conversation_store.add_turn(
                session_id=request.session_id,
                user_query=request.query, # Store original query in memory
                ai_answer=answer_text,
                intent=intent
            )
        )

    return resp
