import logging
from typing import Any
from opentelemetry import trace
from core.state import EstherState
from dependencies import get_reranker, get_embedder, get_searcher, get_qdrant, get_llm
from services.chunking.base import ScoredChunk
from services.routing.strategies.lookup import LookupStrategy
from services.routing.strategies.aggregation import AggregationStrategy
from services.routing.strategies.comparison import ComparisonStrategy
from services.routing.source_builder import build_source_locations, build_citation_map

logger = logging.getLogger(__name__)

async def strategy_node(state: EstherState) -> EstherState:
    """
    Wraps StrategyExecutor.dispatch(intent). 
    Calls existing strategies. Assembles sources and citation map.
    """
    intent = state.get("intent")
    query = state.get("rewritten_query") or state.get("query")
    search_results = state.get("search_results", [])
    strict_filters = state.get("strict_filters", {})
    collection_name = state.get("collection_name")
    top_k = state.get("top_k", 6)
    
    reranker = await get_reranker()
    qdrant = await get_qdrant()
    
    # 1. Strategy Dispatch
    if intent in ("AGGREGATION", "SUMMARY"):
        strategy = AggregationStrategy(reranker=reranker)
        context_data = await strategy.execute(
            query=query,
            search_results=search_results,
            filters=strict_filters,
            collection_name=collection_name,
            qdrant=qdrant,
            top_k=top_k,
            intent=intent,
        )
    elif intent == "COMPARISON":
        embedder = await get_embedder()
        searcher = await get_searcher()
        llm = await get_llm()
        strategy = ComparisonStrategy(reranker=reranker)
        context_data = await strategy.execute(
            query=query,
            embedder=embedder,
            searcher=searcher,
            qdrant=qdrant,
            collection_name=collection_name,
            filters=strict_filters,
            llm=llm,
            top_k=top_k,
        )
    else:
        strategy = LookupStrategy(reranker=reranker)
        context_data = await strategy.execute(
            query=query,
            search_results=search_results,
            filters=strict_filters,
            collection_name=collection_name,
            qdrant=qdrant,
            top_k=top_k,
        )

    # 2. Source Attribution
    source_locations = build_source_locations(search_results)

    # Map dictionaries back to ScoredChunk objects
    top_chunks = [
        ScoredChunk(
            text=c.get("text", ""),
            index=c.get("chunk_index", 0),
            metadata=c.get("metadata", {}),
            score=float(c.get("score", 1.0))
        )
        for c in context_data
    ]

    # Citation map
    citation_map = build_citation_map(top_chunks, search_results)

    # 3. Telemetry
    span = trace.get_current_span()
    span.set_attribute("retrieval.strategy",             intent or "")
    span.set_attribute("retrieval.top_chunks_count",     len(top_chunks))
    span.set_attribute("retrieval.top_chunks.ids",       
                       [getattr(c, 'index', 0) for c in top_chunks])
    span.set_attribute("retrieval.top_chunks.section_headings", 
                       [c.metadata.get("section_heading", "") for c in top_chunks])

    # 4. Prepare ContextChunks for response assembly
    context_chunks = [
        {
            "text": c.text,
            "file_name": c.metadata.get("file_name") or c.metadata.get("filename") or "unknown",
            "document_id": c.metadata.get("document_id") or c.metadata.get("doc_id") or "unknown",
            "tenant_id": c.metadata.get("tenant_id") or "unknown",
            "chunk_index": c.index,
            "score": round(float(c.score), 4),
            "rank": idx + 1,
            "section_heading": c.metadata.get("section_heading") or c.metadata.get("heading"),
            "metadata": c.metadata.get("metadata"),
        }
        for idx, c in enumerate(top_chunks)
    ]

    sources = [
        {
            "file_name": c["file_name"],
            "document_id": c["document_id"],
            "tenant_id": c["tenant_id"],
            "chunk_index": c["chunk_index"],
            "score": c["score"],
        }
        for c in context_chunks[:top_k]
    ]

    return {
        "top_chunks": top_chunks,
        "source_locations": source_locations,
        "citation_map": citation_map,
        "context_chunks": context_chunks,
        "sources": sources,
        "matched_chunks": len(top_chunks),
        "strategy_used": intent.lower() if intent else "lookup",
    }
