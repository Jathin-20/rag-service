import asyncio
import time
import logging
from typing import Any
from opentelemetry import trace
from core.state import EstherState
from dependencies import get_router, get_searcher, get_embedder, get_query_expander

logger = logging.getLogger(__name__)

async def search_node(state: EstherState) -> EstherState:
    """
    Wraps asyncio.gather(router.classify(), searcher.search()). 
    Preserves existing parallel execution. Records timing and spans.
    """
    tracer = trace.get_tracer("esther-rag")
    # Log node-level span
    # 1. Build Filters
    with tracer.start_as_current_span("node.search") as span:
        strict_filters: dict[str, Any] = {}
        for key in ("tenant_id", "document_id", "file_name", "source", "document_type"):
            if state.get(key) is not None:
                strict_filters[key] = state[key]
        
        if state.get("tags"):
            strict_filters["tags"] = state["tags"]
        if state.get("metadata_filters"):
            for k, v in state["metadata_filters"].items():
                # Support both metadata.key and key
                if not k.startswith("metadata."):
                    strict_filters[f"metadata.{k}"] = v
                else:
                    strict_filters[k] = v

        final_query = state.get("rewritten_query") or state.get("query")
        
        query_router = await get_router()
        embedder = await get_embedder()
        searcher = await get_searcher()
        expander = await get_query_expander()

        # ── 2. Stage: Router + Initial Search (Parallel) ─────────────
        
        async def _timed_router():
            start = time.perf_counter()
            intent = await query_router.classify(final_query)
            return intent, int((time.perf_counter() - start) * 1000)

        async def _run_search_inner() -> list[dict]:
            expanded_queries = await expander.expand(final_query)
            fetch_limit = max(state["top_k"] * 4, 20)

            async def _search_one(q: str):
                dense, sparse = await embedder.embed_query(q)
                return await searcher.search(
                    query_dense=dense,
                    query_sparse=sparse,
                    collection=state["collection_name"],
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
        retrieval_ms = int((time.perf_counter() - retrieval_start) * 1000)

        # 3. Telemetry
        span.set_attribute("retrieval.filters.active",       str(strict_filters))
        span.set_attribute("retrieval.chunks_returned",      len(search_results))
        span.set_attribute("retrieval.intent",               intent)
        span.set_attribute("retrieval.rrf.section_headings", 
                           [c.get("section_heading", "") for c in search_results])
        span.set_attribute("retrieval.rrf.page_numbers",     
                           [c.get("page_number", -1) for c in search_results])

        latency_ms = state.get("latency_ms", {"total": 0, "router": 0, "retrieval": 0, "llm": 0})
        latency_ms["router"] = router_ms
        latency_ms["retrieval"] = retrieval_ms

        return {
            "intent": intent,
            "strict_filters": strict_filters,
            "search_results": search_results,
            "latency_ms": latency_ms
        }
