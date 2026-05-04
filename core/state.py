from typing import TypedDict, Any

class EstherState(TypedDict):
    # Input from request
    query:                   str
    session_id:              str | None
    tenant_id:               str | None
    user_role:               str | None
    collection_name:         str
    top_k:                   int
    min_score:               float | None
    document_id:             str | None
    file_name:               str | None
    source:                  str | None
    document_type:           str | None
    tags:                    list[str]
    metadata_filters:        dict
    allow_unfiltered_search: bool
    include_context:         bool

    # Rewrite stage
    rewritten_query:         str | None

    # Search stage
    intent:                  str | None          # LOOKUP | AGGREGATION | COMPARISON
    strict_filters:          dict | None
    search_results:          list[Any]            # list[ScoredChunk]
    top_chunks:              list[Any]            # list[ScoredChunk] after strategy

    # Generate stage
    answer_text:             str | None
    confidence:              str | None           # HIGH | MEDIUM | LOW

    # Clarification (ambiguity path)
    clarification_needed:    bool
    clarification_question:  str | None
    clarification_options:   list[str] | None

    # Vision stage
    pages_to_scan:           list[int]
    vision_answer:           str | None
    vision_outcome:          str | None           # confident_answer | found_pages | exhausted
    vision_pages_discovered: list[int]            # pages found by VLM redirection
    steps_taken:             int                  # hard stop at 6 (total across graph iterations)

    # Response assembly
    final_answer:            str | None
    strategy_used:           str | None
    escalated:               bool
    sources:                 list[Any]
    source_locations:        list[Any]
    citation_map:            dict
    context_chunks:          list[Any]
    matched_chunks:          int
    latency_ms:              dict                 # keys: total, router, retrieval, llm

    # Auth
    jwt_token:               str | None
    jwt_user_id:             str | None
