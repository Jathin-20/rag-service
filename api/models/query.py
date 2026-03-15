from pydantic import BaseModel, Field
from typing import Any, Literal


class QueryRequest(BaseModel):
    """Payload for asking a question against a collection."""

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
    metadata_filters: dict[str, Any] | None = None
    allow_unfiltered_search: bool = False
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
    intent: Literal["LOOKUP", "AGGREGATION", "COMPARISON"]
    strategy_used: Literal["lookup", "aggregation", "comparison", "VisionFallback"]
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    low_confidence_flag: bool
    escalated: bool
    latency_ms: int
    router_latency_ms: int | None = None
    retrieval_latency_ms: int | None = None
    llm_latency_ms: int | None = None
    prompt_lifecycle: dict | None = None

