"""Route – POST /ingest  (document ingestion)."""

import re
import time
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, File, Form, UploadFile, Depends, HTTPException
from qdrant_client.http import models as qmodels

from config import get_settings
from core.auth import require_permission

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

logger = logging.getLogger(__name__)
router = APIRouter()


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
    current_user: dict = Depends(require_permission("upload_documents")),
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

    tenant_id_clean = _clean_optional_text(tenant_id) or current_user.get("tenant_id")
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

        # ── 1b. Store original PDF for source attribution endpoint ───
        original_filename = file.filename or "upload.pdf"
        settings = get_settings()
        storage_dir = Path(settings.pdf_storage_path) / (tenant_id_clean or "default") / document_id_clean
        storage_dir.mkdir(parents=True, exist_ok=True)
        storage_dest = storage_dir / original_filename
        try:
            import shutil
            shutil.copy2(str(file_path), str(storage_dest))
            meta_json = {
                "file_name": original_filename,
                "document_id": document_id_clean,
                "tenant_id": tenant_id_clean,
                "stored_at": uploaded_at,
            }
            (storage_dir / "meta.json").write_text(
                json.dumps(meta_json, indent=2), encoding="utf-8"
            )
            logger.info("Stored original PDF at %s", storage_dest)
        except Exception as store_exc:
            logger.warning("Failed to store original PDF for source attribution: %s", store_exc)

        ext_result = await adi_extractor.extract(file_path, document_type=document_type_clean)

        # ── 2. Chunking ─────────────────────────────────────────────
        parse_method = "table" if ext_result.has_tables else "hybrid"
        chunks = ext_result.chunks

        if not chunks:
            raise HTTPException(status_code=422, detail="No valid chunks produced.")

        # ── 3. Embedding and Contextualization ──────────────────────
        # Build points and contextualize if necessary
        points: list[qmodels.PointStruct] = []

        # ── B5 TASK 5: Noise paragraph filtering ─────────────────
        # Filter out chunks that are pure noise BEFORE embedding
        filtered_chunks: list = []
        for chunk in chunks:
            # Table chunks are exempt — they contain structural markdown
            if chunk.metadata.get("is_table"):
                filtered_chunks.append(chunk)
                continue

            content_text = chunk.text.strip() if chunk.text else ""
            # Prose noise filters (M-2 fix: lowered from 50 to 10 chars
            # to preserve short but meaningful content like "Deductible: $500")
            if len(content_text) < 10:
                continue

            filtered_chunks.append(chunk)

        if not filtered_chunks:
            raise HTTPException(status_code=422, detail="No valid chunks produced after filtering.")

        chunks = filtered_chunks  # Replace with filtered list

        # Final texts come directly from pre-built chunks (already contextualized)
        final_texts: list[str] = [chunk.text for chunk in chunks]

        dense, _ = await embedder.embed_documents(final_texts)
        # Note: sparse vectors are generated internally in embed_documents
        # but here we generate them per text for consistency with the snippet logic
        # as the snippet suggests potential individual embedding calls.

        qdrant.create_collection_if_not_exists(collection_name_clean)

        for i, text in enumerate(final_texts):
            # We use the text_to_sparse helper from embedder for each chunk
            sparse_vec = embedder._text_to_sparse(text)

            is_toc = chunks[i].metadata.get("is_toc", False)
            chunk_type = chunks[i].metadata.get("chunk_type", "prose")
            if is_toc:
                chunk_type = "toc"

            point = qmodels.PointStruct(
                id=str(uuid4()),
                vector={
                    QdrantManager.DENSE_VECTOR_NAME: dense[i],
                    QdrantManager.SPARSE_VECTOR_NAME: sparse_vec,
                },
                payload={
                    "text": text,
                    "file_name": filename,
                    "collection_name": collection_name_clean,
                    "chunk_index": i,
                    "page_number": chunks[i].metadata.get("page_number", 1),
                    "section_heading": chunks[i].metadata.get("section_heading"),
                    "is_toc": is_toc,
                    "tenant_id": tenant_id_clean,
                    "document_id": document_id_clean,
                    "document_type": document_type_clean,
                    "bounding_box": chunks[i].metadata.get("bounding_box"),
                    "source": source_clean,
                    "tags": tags_clean,
                    "uploaded_at": uploaded_at,
                    "content_type": _clean_optional_text(file.content_type),
                    "file_extension": file_suffix,
                    "metadata": custom_metadata,
                    "chunk_type":  chunk_type,
                },
            )
            points.append(point)

        # Safeguard: Delete existing chunks by document_id OR filename to prevent stale duplication
        if _clean_optional_text(document_id):
            await qdrant.delete_by_document_id(collection_name_clean, document_id_clean)
        else:
            await qdrant.delete_by_filename(collection_name_clean, filename, tenant_id_clean)
            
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
