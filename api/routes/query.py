"""Route – POST /ask  (question answering)."""

from typing import Any
from fastapi import APIRouter, Depends, HTTPException

from api.models.query import QueryRequest, QueryResponse, SourceInfo
from dependencies import (
    get_searcher,
    get_embedder,
    get_llm,
    get_query_expander,
    get_new_reranker,
    get_qdrant,
)
from services.search.hybrid_search import HybridSearcher
from services.query.expansion import QueryExpander
from services.embedding.encoder import EmbeddingEncoder
from core.llm import LLMClient
from services.chunking.base import ScoredChunk

router = APIRouter()

@router.post("/ask", response_model=QueryResponse, status_code=200, tags=["Question Answering"])
async def ask_question(
    request: QueryRequest,
    searcher: Any = Depends(get_searcher),
    embedder: Any = Depends(get_embedder),
    llm: Any = Depends(get_llm),
    reranker: Any = Depends(get_new_reranker),
    expander: Any = Depends(get_query_expander),
    qdrant: Any = Depends(get_qdrant), # ADDED DEPENDENCY
) -> QueryResponse:
    """v2.0 RAG query flow: expand -> hybrid search -> rerank -> SMALL-TO-BIG EXPANSION -> answer."""
    
    # ── 1. Build Filters ──────────────────────────────────────────
    strict_filters: dict[str, Any] = {}
    for key, value in (("tenant_id", request.tenant_id), ("document_id", request.document_id), 
                       ("file_name", request.file_name), ("source", request.source), 
                       ("document_type", request.document_type)):
        if value is not None:
            strict_filters[key] = value

    if request.tags: strict_filters["tags"] = request.tags
    if request.metadata_filters:
        for k, v in request.metadata_filters.items():
            strict_filters[f"metadata.{k}"] = v

    if not request.allow_unfiltered_search and not strict_filters:
        raise HTTPException(status_code=400, detail="Metadata filter required.")

    # ── 2. Query Expansion & Search ───────────────────────────────
    expanded_queries = await expander.expand(request.query)
    fetch_limit = max(request.top_k * 4, 20)
    
    pool_dict = {}
    for q in expanded_queries:
        dense, sparse = await embedder.embed_query(q)
        candidates = await searcher.search(
            query_dense=dense, query_sparse=sparse,
            collection=request.collection_name, top_k=fetch_limit, filters=strict_filters
        )
        for c in candidates:
            key = f"{c.metadata.get('document_id', 'unknown')}_{c.index}"
            if key not in pool_dict:
                d = c.metadata.copy()
                d["text"] = c.text
                d["chunk_index"] = c.index
                pool_dict[key] = d

    if not pool_dict:
        raise HTTPException(status_code=404, detail="No matching context found.")

    # ── 3. Rerank (Find the Needles) ──────────────────────────────
    documents = list(pool_dict.values())
    reranked = await reranker.rerank(request.query, documents, request.top_k)
    if request.min_score is not None:
        reranked = [d for d in reranked if d.get("cross_encoder_score", 0) >= request.min_score]

    if not reranked:
         raise HTTPException(status_code=404, detail="No chunks met score threshold.")

    # ── 4. Small-to-Big Expansion (Grab the Haystack) ──────────────
    macro_context_dict = {}
    
    for doc in reranked:
        doc_id = doc.get("document_id")
        c_index = doc.get("chunk_index")
        
        if doc_id and c_index is not None:
            # Fetch +/- 2 chunks around the hit
            window_payloads = await qdrant.get_chunk_window(
                collection_name=request.collection_name,
                document_id=doc_id,
                center_index=c_index,
                window_size=2
            )
            
            # Deduplicate across the whole context window
            for wp in window_payloads:
                w_key = f"{doc_id}_{wp.get('chunk_index')}"
                if w_key not in macro_context_dict:
                    macro_context_dict[w_key] = wp

    # Sort all retrieved context by document and reading order
    macro_docs = list(macro_context_dict.values())
    macro_docs.sort(key=lambda x: (x.get("document_id", ""), x.get("chunk_index", 0)))

    # Group adjacent chunks into readable blocks
    stitched_blocks = []
    current_block_text = ""
    last_idx = -999
    
    for md in macro_docs:
        idx = md.get("chunk_index", 0)
        # If chunks are contiguous, combine them. Otherwise, start a new block.
        if idx == last_idx + 1:
            current_block_text += "\n" + md.get("text", "")
        else:
            if current_block_text:
                stitched_blocks.append(current_block_text)
            current_block_text = md.get("text", "")
        last_idx = idx
        
    if current_block_text:
        stitched_blocks.append(current_block_text)

    # Convert back to ScoredChunk structure for the LLM
    top_chunks = [ScoredChunk(text=text_block, index=i, metadata={}, score=1.0) 
                  for i, text_block in enumerate(stitched_blocks)]

    # ── 5. Final LLM Answer Generation ────────────────────────────
    answer_text, used_llm = await llm.answer(request.query, top_chunks)

    # Map the sources back to the ORIGINAL reranked hits (not the expanded window)
    sources = [SourceInfo(file_name=d.get("file_name"), document_id=d.get("document_id"),
                          tenant_id=d.get("tenant_id"), chunk_index=d.get("chunk_index"),
                          score=round(float(d.get("cross_encoder_score", 0.0)), 4)) 
               for d in reranked]

    return QueryResponse(
        answer=answer_text, collection=request.collection_name, matched_chunks=len(reranked),
        filters_applied=strict_filters, sources=sources, used_llm=used_llm,
        context=[{"text": c.text} for c in top_chunks] if request.include_context else None,
    )


