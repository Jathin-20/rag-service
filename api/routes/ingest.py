"""Route – POST /ingest  (document ingestion)."""

import asyncio
import time
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, File, Form, UploadFile, Depends, HTTPException
from qdrant_client.http import models as qmodels

from api.models.ingest import IngestResponse
from dependencies import (
    get_adi_extractor,
    get_embedder,
    get_qdrant,
    get_file_store,
)
from services.extraction.adi import ADIExtractor
from services.embedding.encoder import EmbeddingEncoder
from core.qdrant import QdrantManager
from core.storage import FileStore
from services.chunking.table import TableChunker
from services.chunking.hybrid import HybridChunkerWrapper

logger = logging.getLogger(__name__)
router = APIRouter()


def _assign_page_numbers(markdown: str) -> list[tuple[str, int]]:
    pages = markdown.split("<!-- PageBreak -->")
    return [(page.strip(), i + 1) for i, page in enumerate(pages)]


@router.post("/upload/hybrid/parallel", response_model=IngestResponse, status_code=201, tags=["Document Upload"])
async def upload_azure_chunked(
    collection_name: str = Form(...),
    tenant_id: str | None = Form(default=None),
    document_id: str | None = Form(default=None),
    document_type: str | None = Form(default=None),
    source: str | None = Form(default=None),
    tags: str | None = Form(default=None),
    metadata_json: str | None = Form(default=None),
    file: UploadFile = File(...),
    adi_extractor: ADIExtractor = Depends(get_adi_extractor),
    embedder: EmbeddingEncoder = Depends(get_embedder),
    qdrant: QdrantManager = Depends(get_qdrant),
    file_store: FileStore = Depends(get_file_store),
) -> IngestResponse:
    """
    Chunk-based ingestion: Azure Document Intelligence -> Markdown -> Chunker -> Qdrant.
    Includes advanced metadata and contextualization support.
    """
    if getattr(file, "size", None) == 0:
        raise HTTPException(status_code=400, detail="Empty file.")

    start_time = time.perf_counter()
    
    # ── 0. Prep metadata ──────────────────────────────────────────
    collection_name_clean = _clean_optional_text(collection_name)
    if not collection_name_clean:
        raise HTTPException(status_code=400, detail="collection_name is required.")

    tenant_id_clean = _clean_optional_text(tenant_id)
    document_id_clean = _clean_optional_text(document_id) or str(uuid4())
    document_type_clean = _clean_optional_text(document_type)
    source_clean = _clean_optional_text(source) or "azure_upload"
    tags_clean = _parse_csv_values(tags)
    custom_metadata = _parse_metadata_json(metadata_json)

    try:
        # ── 1. Save and Extract ──────────────────────────────────────
        file_path = await file_store.save_uploaded_file(file)
        filename = file_path.name
        file_suffix = file_path.suffix.lower()
        uploaded_at = datetime.now(timezone.utc).isoformat()
        file_size_bytes = file_path.stat().st_size

        ext_result = await adi_extractor.extract(file_path)
        
        # ── 2. Chunking ─────────────────────────────────────────────
        chunker = TableChunker() if ext_result.has_tables else HybridChunkerWrapper()
        parse_method = "table" if ext_result.has_tables else "hybrid"
        
        pages = _assign_page_numbers(ext_result.content)
        all_chunks = []
        for page_text, page_num in pages:
            page_chunks = await asyncio.to_thread(chunker.chunk, page_text)
            for chunk in page_chunks:
                chunk.metadata["page_number"] = page_num
            all_chunks.extend(page_chunks)
        chunks = all_chunks

        if not chunks:
            raise HTTPException(status_code=422, detail="No valid chunks produced.")

        # ── 3. Embedding and Contextualization ──────────────────────
        # Build points and contextualize if necessary
        points: list[qmodels.PointStruct] = []
        
        # We perform initial embedding for all chunks first
        # But if contextualization changes the text, we re-embed that specific chunk.
        # To optimize, we embed only the final texts.
        
        final_texts: list[str] = []
        for chunk in chunks:
            contextualized_text = chunker.contextualize(chunk)
            final_texts.append(contextualized_text)

        dense, _, late = await embedder.embed_documents(final_texts)
        # Note: sparse vectors are generated internally in embed_documents
        # but here we generate them per text for consistency with the snippet logic 
        # as the snippet suggests potential individual embedding calls.
        
        qdrant.create_collection_if_not_exists(collection_name_clean)

        for i, text in enumerate(final_texts):
            # We use the text_to_sparse helper from embedder for each chunk
            sparse_vec = embedder._text_to_sparse(text)
            
            point = qmodels.PointStruct(
                id=str(uuid4()),
                vector={
                    QdrantManager.DENSE_VECTOR_NAME: dense[i],
                    QdrantManager.LATE_VECTOR_NAME: late[i],
                    QdrantManager.SPARSE_VECTOR_NAME: sparse_vec,
                },
                payload={
                    "text": text,
                    "file_name": filename,
                    "collection_name": collection_name_clean,
                    "chunk_index": i,
                    "page_number": chunks[i].metadata.get("page_number", 1),
                    "tenant_id": tenant_id_clean,
                    "document_id": document_id_clean,
                    "document_type": document_type_clean,
                    "source": source_clean,
                    "tags": tags_clean,
                    "uploaded_at": uploaded_at,
                    "content_type": _clean_optional_text(file.content_type),
                    "file_size_bytes": file_size_bytes,
                    "file_extension": file_suffix,
                    "metadata": custom_metadata,
                },
            )
            points.append(point)

        await qdrant.upsert_chunks(collection_name_clean, points)
        # await file_store.cleanup_file(file_path)  # <--- CRITICAL: Keep files for Vision Fallback!

        duration = time.perf_counter() - start_time
        return IngestResponse(
            file_name=filename,
            collection=collection_name_clean,
            status="success",
            parse_method=parse_method,
            num_chunks=len(chunks),
            duration_sec=round(duration, 2),
        )
    except Exception as exc:
        logger.exception("Ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ── Internal Helpers ────────────────────────────────────────────────

def _clean_optional_text(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _parse_csv_values(val: str | None) -> list[str]:
    if not val:
        return []
    return [v.strip() for v in val.split(",") if v.strip()]


def _parse_metadata_json(val: str | None) -> dict[str, Any]:
    if not val:
        return {}
    try:
        data = json.loads(val)
        return data if isinstance(data, dict) else {"raw": data}
    except Exception:
        return {"raw_value": val}

