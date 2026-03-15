# Esther RAG v3.0 — Backend Handoff Document

## Architecture Overview
The Esther RAG v3.0 Backend is a highly advanced, multi-agent Retrieval-Augmented Generation pipeline built using **FastAPI**. It leverages dynamic semantic routing, independent intent-based retrieval strategies, rigorous cross-encoder reranking, and self-hosted conversational memory to deliver enterprise-grade performance and exact context manipulation. 

### Core Components
- **FastAPI**: The web framework driving the `POST /ask` endpoint, handling synchronous dependencies and sub-stage latency tracking.
- **Qdrant**: The vector database used for highly scalable, hybrid text/semantic search.
- **Redis (`aioredis`)**: A lightweight connection manager used for storing rolling 5-turn conversation histories (multi-turn memory).
- **Azure OpenAI (LLM)**: Specifically utilizing `gpt-4o-mini` for intent routing, memory rewrites, and final query answering constrained precisely to the context.

---

## 1. The Agentic Router & Intent Classification
Before any vector search begins, the system actively identifies the user's *intent* via a fast micro-LLM call (`AgenticQueryRouter`), returning one of three exact tags: `LOOKUP`, `AGGREGATION`, or `COMPARISON`. This routing dictates which specific strategy is used downstream.

To minimize latency, the intent routing function and the initial expansive hybrid search (using Query Expansion) are executed in **parallel** using `asyncio.gather()`.

## 2. Dynamic Retrieval Strategies
Instead of standard RAG matching, v3.0 executes intent-specific retrieval pipelines:

### The `LOOKUP` Strategy
Standard needle-in-a-haystack search. Captures isolated chunk hits, runs them sequentially through a Cross-Encoder Reranker (`CrossEncoderReranker`) to score them against the raw query, and filters out noise.

### The `AGGREGATION` Strategy (Contiguous Semantic Scroll)
Used for wide queries like *"list all coverages"* or *"summarize... "*.
- Identify the absolute highest-scoring macro-chunk constraint using the Reranker.
- Instead of returning isolated snippets, use the `QdrantManager.get_chunk_window(document_id, chunk_index, window_size=15)` to grab physical ±15 adjacent chunks from the document.
- Stitch them contiguously into massive blocks so the final LLM reads the list organically.

### The `COMPARISON` Strategy (Parallel Entity Processing)
For comparison queries like *"What is the difference between X and Y"*:
- **Extract Entities**: Perform a micro-call to isolate the two entities explicitly mapping to `Entity A | Entity B`.
- **Parallel Search**: Concurrently run a deep hybrid search (`top_k=15`) strictly against Entity A, and then Entity B.
- **Parallel Rerank**: Rerank candidates against their *respective specific entity map*, not against the full user question.
- **Context Tagging**: Merge both sets while structurally isolating them with distinct tags (e.g. `[CONTEXT FOR ENTITY_A]: ...`) prior to passing them perfectly contrasted to the LLM.
- **Metadata Preservation**: All strategies are required to preserve the source metadata (specifically `file_name` and `page_number`) of the primary search hits, as this is the critical trigger for the Multimodal Vision Fallback system.

### Chunking

Files are processed by specific handlers based on extraction data.
- **TableChunker (`services/chunking/table.py`)**: Used if `<table` is detected. Recursively walks HTML structured rows, forward-fills hidden or merged headers from higher levels, and pairs each cell with its strict hierarchical columns (`Header: Value | Header2: Value2`). Preceding textual paragraphs are prepended to row-blocks as metadata "anchors" so rows aren't orphaned.
- **HybridChunkerWrapper (`services/chunking/hybrid.py`)**: For long prose block processing, it routes Document Intelligence's output cleanly through Docling.
- **Ingestion Page Number Preservation**: The ingest pipeline splits raw ADI markdown on `<!-- PageBreak -->` tags. It processes the document sequentially page-by-page, stamping each chunk with an exact `page_number` metadata field at the **payload root**.
- **Reserved Payload Keys**: For multimodal compatibility, `file_name` and `page_number` are **reserved root-level keys** in Qdrant. The searcher and interceptor are explicitly designed to find these keys regardless of whether they exist at the root or within a nested metadata dictionary.

---

## 3. Observability & Prompt Lifecycle
Enterprise grade tracking ensuring full observability over the LLM execution path.

- **Prompt Lifecycle**: The UI requires complete transparency over context formatting and LLM constraints. We capture `prompt_lifecycle_data` covering:
    - `"raw_query"`
    - `"rewritten_query"`
    - `"strategy_manipulation"` (e.g., specific metadata or extracted entities manipulated in transit)
    - `"system_prompt"`
    - `"final_llm_prompt"`
- **Sub-stage Latencies**: Returning precise integer metrics for `router_latency_ms`, `retrieval_latency_ms`, and `llm_latency_ms` inside the `QueryResponse`.
- **QueryAuditLogger**: A specialized, **non-blocking** JSONL logger operating on a fire-and-forget basis. It automatically saves every structured pipeline component execution.
- **Escalation Queue**: The LLM is forced to tag self-confidence on the output: `[CONFIDENCE: HIGH/MEDIUM/LOW]`. If LOW, the query is marked as `escalated=True` and piped into a separate `escalation_queue.jsonl` track for human review.

### 4. Multimodal Vision Fallback (Array Safety Net)
As a final fail-safe, v3.0 implements an **Array-based Vision Intercept**. The Aggregation Strategy natively destroys chunk boundaries to stitch text, so it now compiles an array of `unique_pages` found within its scroll window and passes it via metadata as `page_number_list`. To optimize the Multimodal Interceptor's hit rate, it preserves a "Semantic Scent Trail" by prepending the page numbers of the top 5 global semantic hits *before* adding the physical window pages.
- **Trigger**: If the primary text-based strategy returns `confidence="LOW"` but has relevant search hits.
- **Workflow**:
    1. Read the `page_number_list` from the anchor chunk.
    2. Iterate through the first **3 pages** discovered in the context window.
    3. Attempt vision checks on these physical pages sequentially.
    4. **Short-Circuit**: If any page returns a `HIGH` confidence answer, the fallback successfully completes and exits.

### The Interceptor Pattern
The v3.0 architecture uses an **Interceptor Pattern** to bridge the gap between text-based RAG and multimodal vision. This pattern acts as a mid-stream evaluation gate:
1. **Gatekeeper**: Detects `confidence="LOW"` responses before they reach the user.
2. **Context Resolution**: Re-queries the state (metadata from the primary search hits) to identify the specific document source and page index.
3. **Modal Shift**: Transitions the query to the `VisionFallbackService`, effectively "seeing" what the text parser might have missed.
4. **Post-Evaluation**: Only overrides the original refusal if the vision agent provides a `HIGH` confidence verdict.

## 5. Key Data Models

*See `api/models/query.py`.*

- `QueryRequest`: Contains filters, session handles (`session_id`), user roles, and execution thresholds.
- `ContextChunk`: The fully enriched chunk metadata passed to the UI (e.g., exact index location, `section_heading`, cross-encoder scores).
- `QueryResponse`: Extensively rich output payload spanning latencies, LLM self-confidence metrics, structured context arrays, and `prompt_lifecycle` details.

---

## 5. File Structure
Significant updates exist in:
- `api/routes/query.py`: `POST /ask` Controller and sub-stage latency block.
- `core/redis.py`: Lightweight singleton wrapping `aioredis`.
- `services/memory/conversation_store.py`: State-caching and contextual rewriting.
- `services/routing/strategies/*.py`: Individual intent files for `lookup`, `aggregation`, and `comparison`.
- `services/observability/audit_logger.py`: Fire-and-forget JSON audit sink. 
