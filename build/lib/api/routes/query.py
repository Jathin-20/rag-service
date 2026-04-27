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
from services.routing.source_builder import build_source_locations, build_citation_map
from dependencies import (
    get_searcher,
    get_embedder,
    get_llm,
    get_query_expander,
    get_new_reranker,
    get_qdrant,
    get_router,
    get_ambiguity_detector,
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
    ambiguity_detector: Any = Depends(get_ambiguity_detector),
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

    # B6: TOC exclusion is now handled by strategies or allowed for comprehensive summaries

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

        async def _search_one(q: str) -> list:
            dense, sparse = await embedder.embed_query(q)
            return await searcher.search(
                query_dense=dense,
                query_sparse=sparse,
                collection=request.collection_name,
                top_k=fetch_limit,
                filters=strict_filters,
            )

        all_results = await asyncio.gather(*[_search_one(q) for q in expanded_queries])

        pool: dict[str, dict] = {}
        for candidates in all_results:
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
            intent=intent, strategy_used="clarification", confidence="LOW",
            low_confidence_flag=True, escalated=True, chunks_retrieved=[],
            answer="No results found.", latency_ms=int((time.perf_counter() - request_start) * 1000),
            router_latency_ms=router_ms, retrieval_latency_ms=retrieval_ms,
            session_id=request.session_id, tenant_id=request.tenant_id, user_role=request.user_role
        )
        raise HTTPException(status_code=404, detail="No matching context found.")

    # ── 2.5. Stage: Context Setup ────────────────────────────────
    history = await conversation_store.get_history(request.session_id) if (request.session_id and request.session_id != "stateless") else []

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
            intent=intent,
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

    # ── Source attribution (uses raw search_results with real Qdrant metadata,
    #    NOT the stitched context_data where chunk_index/page_number are lost) ──
    source_locations = build_source_locations(search_results)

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

    # Citation map — keyed by LLM-facing [N] index, built after ScoredChunk ordering
    citation_map = build_citation_map(top_chunks, search_results)
    
    retrieval_ms = int((time.perf_counter() - retrieval_start) * 1000)

    if not top_chunks:
        raise HTTPException(status_code=404, detail="No chunks met quality threshold.")

    llm_start = time.perf_counter()
    answer_text, confidence, prompt_info = await llm.answer_with_confidence(top_chunks, final_query)
    llm_ms = int((time.perf_counter() - llm_start) * 1000)

    # ── 5. Vision Fallback Interceptor (Array Iterator) ──

    # Trigger vision if confidence is LOW OR if the answer is a "not enough information" boilerplate

    low_confidence = confidence == "LOW"

    not_enough_info = any(phrase in answer_text.lower() for phrase in [
        "not contain enough information", 
        "do not contain information",
        "i don't know",
        "i do not know",
        "information is not available",
        "refer to page",
        "see page",
        "located on page",
        "details on page",
        "refer to the table on page"
    ])
    
    import re
    def extract_vlm_page(response_text: str) -> int | None:
        match = re.search(r"PAGE\s+(\d+)", response_text, re.IGNORECASE)
        return int(match.group(1)) if match else None

    # ── 5. VLM Vision Fallback & Ambiguity Interceptor ──────────
    escalated = low_confidence or not_enough_info

    if escalated and top_chunks:
        # ── 5.1. Ambiguity Check (Recovery Path A) ──
        # We check if the low confidence is because of a "Fork in the road"
        logger.info("Confidence is LOW. Triggering Ambiguity Assessment as recovery path...")
        is_ambiguous, clarification_q, options = await ambiguity_detector.detect(
            query=request.query, 
            search_results=top_chunks, 
            history=history
        )
        
        if is_ambiguous:
            total_ms = int((time.perf_counter() - request_start) * 1000)
            
            # Save clarification turn to memory
            if request.session_id and request.session_id != "stateless":
                asyncio.create_task(
                    conversation_store.add_turn(
                        session_id=request.session_id,
                        user_query=request.query,
                        ai_answer=f"[Clarification] {clarification_q}",
                        intent=intent
                    )
                )
                
            # Log to audit (as a clarification event)
            await audit_logger.log(
                query_id=query_id, query_raw=request.query, query_rewritten=query_rewritten,
                intent=intent, strategy_used="clarification", confidence="MEDIUM",
                low_confidence_flag=False, escalated=False, chunks_retrieved=[],
                answer=f"[Clarification] {clarification_q}", latency_ms=total_ms,
                router_latency_ms=router_ms, retrieval_latency_ms=0,
                session_id=request.session_id, tenant_id=request.tenant_id, user_role=request.user_role
            )

            return QueryResponse(
                answer="",
                collection=request.collection_name,
                matched_chunks=len(search_results),
                filters_applied=strict_filters,
                sources=[],
                used_llm=False,
                query_id=query_id,
                intent=intent,
                strategy_used="clarification",
                confidence="MEDIUM",
                low_confidence_flag=False,
                escalated=False,
                latency_ms=total_ms,
                clarification_needed=True,
                clarification_question=clarification_q,
                clarification_options=options
            )

        # ── 5.2. Vision Fallback (Recovery Path B) ──
        trigger_reason = "Low Confidence Score" if low_confidence else "Refusal Boilerplate Detected"
        vlm_log_lines = [
            "="*70,
            " ⛑️ [VISION FALLBACK INITIATED]",
            f" - Reason........: {trigger_reason}",
            f" - Query ID......: {query_id}",
            f" - Question......: {final_query}",
            f" - Text Output...: {answer_text}",
            "="*70
        ]
        
        # Group top chunks by file_name to handle multi-doc
        file_map: dict[str, list[int]] = {}
        for chunk in top_chunks:
            fn = chunk.metadata.get("file_name") or getattr(chunk, "file_name", None)
            if not fn: continue
            if fn not in file_map: file_map[fn] = []
            pg = chunk.metadata.get("page_number") or getattr(chunk, "page_number", None)
            if pg and pg not in file_map[fn] and pg > 0:
                file_map[fn].append(pg)

        vlm_success = False
        
        for file_name, suggested_pages in file_map.items():
            if vlm_success: break
            
            file_path = os.path.join("uploads", file_name)
            msg = f" 🔍 [Discovery Mode] Scanning file: {file_name}"
            logger.info(msg); vlm_log_lines.append(msg)

            # Triple-Tier Navigation Loop
            # Tier 1: Suggested pages from RAG
            # Tier 2: Metadata TOC (is_toc: true)
            # Tier 3: Recursive REDIR follows
            pages_to_check = suggested_pages[:3]
            scanned_pages = set()
            toc_added = False
            jump_count = 0
            
            while pages_to_check and jump_count < 8:
                page_num = pages_to_check.pop(0)
                if page_num in scanned_pages: continue
                scanned_pages.add(page_num)
                jump_count += 1
                
                msg = f" 📸 [Vision Scanner] Analyzing Page {page_num} of {file_name}..."
                logger.info(msg); vlm_log_lines.append(msg)
                
                base64_img = await get_page_image_base64(file_path, page_num)
                if not base64_img:
                    msg = f" ⚠️ [Vision ERROR] Image rendering failed for Page {page_num}"; logger.error(msg); vlm_log_lines.append(msg)
                    continue

                v_answer, v_conf = await vision_service.execute(final_query, base64_img)
                
                if v_conf == "HIGH":
                    msg = f" ✅ [Vision SUCCESS] Answer found on Page {page_num}."
                    logger.info(msg); vlm_log_lines.append(msg)
                    ans_msg = f" - New Answer: {v_answer}"
                    logger.info(ans_msg); vlm_log_lines.append(ans_msg)
                    vlm_log_lines.append("="*70)
                    
                    answer_text = v_answer
                    confidence = "HIGH"
                    escalated = False
                    strategy_used_name = "VisionFallback"
                    vlm_success = True

                    # Override source attribution — point to the full page the VLM used
                    from api.models.query import SourceLocation
                    doc_id = top_chunks[0].metadata.get("document_id") or top_chunks[0].metadata.get("doc_id") or "unknown"
                    source_locations = [SourceLocation(
                        citation_index=1,
                        chunk_index=0,
                        page_number=page_num,
                        section_heading=None,
                        file_name=file_name,
                        document_id=doc_id,
                        score=1.0,
                        chunk_preview=f"[VLM] Full page {page_num} analysis",
                        is_primary=True,
                        bounding_box={"x0": 0, "y0": 0, "x1": 1, "y1": 1},
                    )]
                    citation_map = {}  # VLM answers don't use [N] citations

                    break
                
                elif v_conf == "REDIR":
                    target_page = extract_vlm_page(v_answer)
                    if target_page and target_page not in scanned_pages:
                        msg = f" 🔄 [Vision REDIRECTION] VLM found reference pointing to Page {target_page}. Jumping..."
                        logger.info(msg); vlm_log_lines.append(msg)
                        pages_to_check.insert(0, target_page) # Priority jump
                    else:
                        msg = f" ❌ [Vision DEAD END] VLM pointed to Page {target_page} but it was already scanned or invalid."
                        logger.info(msg); vlm_log_lines.append(msg)
                
                else:
                    msg = f" ❌ [Vision FAILED] Page {page_num} did not contain the answer."
                    logger.info(msg); vlm_log_lines.append(msg)

                # Tier 2: If Tier 1 exhausted, check the TOC using metadata
                if not pages_to_check and not vlm_success and not toc_added:
                    msg = f" 🗺️ [TOC Fallback] RAG-suggested pages exhausted. Searching for Document TOC..."; logger.info(msg); vlm_log_lines.append(msg)
                    toc_page = await qdrant.get_toc_page(request.collection_name, file_name)
                    if toc_page and toc_page not in scanned_pages:
                        msg = f" 🧭 [TOC Found] Jumping to Page {toc_page} to find navigation links."; logger.info(msg); vlm_log_lines.append(msg)
                        pages_to_check.append(toc_page)
                    else:
                        # Final resort: fallback to Page 2 if no tag exists
                        msg = f" ⚠️ [TOC Missing] No 'is_toc' tag found. Attempting hardcoded Page 2 sweep..."; logger.info(msg); vlm_log_lines.append(msg)
                        if 2 not in scanned_pages: pages_to_check.append(2)
                    toc_added = True

            if not vlm_success:
                msg = f" 🛑 [Vision TERMINATED] All navigation paths in {file_name} failed."; logger.info(msg); vlm_log_lines.append(msg)
                vlm_log_lines.append("="*70)

        # Save to isolated file
        try:
            # Segregate "Ultimate Failures" (missed both targeted scan and TOC fallback)
            is_ultimate_failure = not vlm_success and any(
                "[TOC Fallback]" in line or "[TOC Found]" in line or "[TOC Missing]" in line 
                for line in vlm_log_lines
            )
            
            log_subdir = os.path.join("logs", "vlm", "failures") if is_ultimate_failure else os.path.join("logs", "vlm")
            os.makedirs(log_subdir, exist_ok=True)
            
            vlm_log_path = os.path.join(log_subdir, f"vlm_{query_id}.log")
            with open(vlm_log_path, "w", encoding="utf-8") as f:
                f.write("\n".join(vlm_log_lines))
        except Exception as e:
            logger.error(f"Failed to save VLM log to file: {e}")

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
        prompt_lifecycle=prompt_lifecycle,
        source_locations=source_locations,
        citation_map=citation_map,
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
