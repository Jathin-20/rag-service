from pydantic import BaseModel, Field
from typing import Any, Literal


class QueryRequest(BaseModel):
    """Payload for asking a question against a collection."""
    model_config = {"populate_by_name": True}

    collection_name: str = Field(..., min_length=1, max_length=255)
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=6, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0)
    tenant_id: str | None = Field(default=None, max_length=128)
    document_id: str | None = Field(default=None, max_length=128)
    file_name: str | None = Field(default=None, max_length=260)
    source: str | None = Field(default=None, max_length=128)
    document_type: str | None = Field(default=None, max_length=128)
    tags: list[str] | None = None
    metadata_filters: dict[str, Any] | None = Field(default=None, alias="metadata_filter")
    allow_unfiltered_search: bool = Field(default=False, alias="allow_unfiltered")
    include_context: bool = False
    session_id: str | None = None
    user_role: str = "employee"


class SourceItem(BaseModel):
    """Metadata about a single source chunk."""
    file_name: str | None = None
    document_id: str | None = None
    tenant_id: str | None = None
    chunk_index: int | None = None
    score: float | None = None


class ContextChunk(BaseModel):
    """Enriched context chunk for the UI."""
    text: str
    file_name: str | None = None
    document_id: str | None = None
    tenant_id: str | None = None
    chunk_index: int | None = None
    score: float | None = None
    rank: int | None = None
    section_heading: str | None = None
    metadata: dict | None = None


class SourceLocation(BaseModel):
    """Precise source attribution for a single chunk — enables PDF viewer jump-to-source."""
    citation_index: int           # 1-based, matches [N] in the LLM answer
    chunk_index: int              # Globally sequential chunk index in this document
    page_number: int              # 1-based page number where this chunk lives
    section_heading: str | None   # Section heading of the chunk (may be None)
    file_name: str                # Original filename (e.g. "DCPS_Benefits_2025.pdf")
    document_id: str              # UUID of the uploaded document
    score: float                  # Cross-encoder or RRF score
    chunk_preview: str            # First 120 chars of chunk text, stripped of [heading] prefix
    is_primary: bool              # True only for the single highest-scored chunk
    bounding_box: dict | None = None  # {"x0","y0","x1","y1"} normalized 0-1


class QueryResponse(BaseModel):
    """Response returned after generating an answer."""
    answer: str
    collection: str
    matched_chunks: int
    filters_applied: dict[str, Any]
    sources: list[SourceItem]
    used_llm: bool
    context: list[ContextChunk] | None = None

    # v3.0 Observability Fields
    query_id: str
    query_rewritten: str | None = None
    intent: Literal["LOOKUP", "AGGREGATION", "COMPARISON", "SUMMARY"]
    strategy_used: Literal["lookup", "aggregation", "comparison", "summary", "VisionFallback", "clarification"]
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    low_confidence_flag: bool
    escalated: bool
    latency_ms: int
    router_latency_ms: int | None = None
    retrieval_latency_ms: int | None = None
    llm_latency_ms: int | None = None
    prompt_lifecycle: dict | None = None

    # v3.1 Source Attribution — additive fields for PDF viewer click-to-jump
    source_locations: list[SourceLocation] = []
    citation_map: dict[str, SourceLocation] = {}

    # v3.2 Clarifying Questions
    clarification_needed: bool = False
    clarification_question: str | None = None
    clarification_options: list[str] | None = None

