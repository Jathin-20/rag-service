# Esther RAG Service: Component Summary

This document provides a technical overview of the Esther RAG (Retrieval-Augmented Generation) Service for an external agent. It highlights core components, data flow, and diagnostic hooks.

## 🏗️ Architecture Overview

The system is a high-precision RAG service built with **FastAPI**, **Qdrant**, **Redis**, and **Azure AI** services. It employs an agentic routing layer to select the best retrieval strategy based on query intent.

---

## 📥 Ingestion Pipeline

**Entry Point**: `POST /upload/hybrid/parallel` in [ingest.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/api/routes/ingest.py)

1.  **Extraction**: [adi.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/extraction/adi.py)
    *   Uses Azure Document Intelligence (`prebuilt-layout`).
    *   Extracts tables as high-fidelity Markdown.
    *   Identifies Table of Contents (TOC) structures via `is_toc` metadata.
2.  **Chunking**: [hybrid.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/chunking/hybrid.py)
    *   Segments text into prose and table chunks.
    *   **Noise Filtering**: Discards chunks < 50 chars or short all-cap strings (likely headers/headers/artifacts).
3.  **Embedding**: [encoder.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/embedding/encoder.py)
    *   Generates **Dense**, **Sparse**, and **Late Interaction** vectors for every chunk.
4.  **Storage**: [qdrant.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/core/qdrant.py)
    *   Upserts vectors and payload to Qdrant.
    *   Payload includes: `file_name`, `page_number`, `section_heading`, `chunk_type` (prose/table/toc).

---

## 🔍 Query Pipeline

**Entry Point**: `POST /ask` in [query.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/api/routes/query.py)

1.  **Query Rewrite**: [conversation_store.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/memory/conversation_store.py)
    *   Uses Redis-backed history to contextualize follow-up questions.
2.  **Agentic Routing**: [router.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/routing/router.py)
    *   Classifies intent: `LOOKUP` (pinpoint), `AGGREGATION` (summary/list), `COMPARISON` (multi-entity).
3.  **Retrieval Strategies**: [strategies/](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/routing/strategies/)
    *   **Lookup**: Standard RAG with semantic search.
    *   **Aggregation**: Multi-anchor retrieval (up to 3 anchors) to gather info from disparate sections.
    *   **Comparison**: Uses entity extraction and semantic weight adjustments (boosts premiums, penalizes Rx for cost queries).
4.  **Search Logic**: [hybrid_search.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/search/hybrid_search.py)
    *   Executes hybrid searches in Qdrant using the triple-vector approach.

---

## 👁️ Vision Fallback (VLM)

**Service**: [fallback.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/vision/fallback.py)

Triggered when LLM confidence is `LOW` or "Not enough info" is detected.
*   **Discovery**: Scans pages suggested by RAG.
*   **Redirection**: Follows "See page X" references found in the image.
*   **TOC Fallback**: If no answer is found, jumps to the TOC to find new navigation paths.

---

## 🛠️ Diagnostic Hooks & Tools

Useful for following the `@[/diagnosis]` workflow:

*   **Audit Logs**: [audit_logger.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/services/observability/audit_logger.py)
    *   Logs every query to `logs/audit_log_*.jsonl` with latencies, scores, and chosen strategy.
*   **ADI Diagnostic**: [adi_diagnostic.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/tools/adi_diagnostic.py)
    *   Dumps raw ADI extraction for debugging parsing issues.
*   **VLM Logs**: Located in `logs/vlm/`.
    *   Contains the full scan/redirection history for vision fallback sessions.
*   **Spot Check**: [spot_check.py](file:///c:/Users/kambala.jathin/Antigravity%20Projects/esther-rag-service/tools/spot_check.py)
    *   Quickly verifies if specific text is searchable in the current collection.

---

## 📑 Ground Truth (Current State)

*   **Index Strategy**: Hybrid (Dense + Sparse + Late).
*   **TOC Policy**: TOC chunks are indexed and searchable (B6 fix).
*   **Vision Priority**: Vision is a safety net for complex layouts that ADI might mangle.
