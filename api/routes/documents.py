"""Route – GET /documents/{document_id}/file (PDF streaming endpoint)."""

import json
import logging
import shutil
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query as QueryParam
from fastapi.responses import FileResponse

from config import get_settings
from core.auth import get_current_user, optional_oauth2_scheme, require_permission
from dependencies import get_qdrant
from core.qdrant import QdrantManager
from core.signing import create_document_token, verify_document_token

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])

STORAGE_ROOT = Path("./storage/documents")


@router.delete("/{document_id}", status_code=200, tags=["Documents"])
async def delete_document(
    document_id: str,
    collection_name: str = QueryParam(..., min_length=1, max_length=255),
    current_user: dict = Depends(require_permission("upload_documents")),
    qdrant: QdrantManager = Depends(get_qdrant),
) -> dict:
    """Delete all Qdrant vectors for a document and remove its stored PDF."""
    tenant_id = current_user.get("tenant_id")

    try:
        await qdrant.delete_by_document_id(collection_name, document_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    settings = get_settings()
    storage_root = Path(settings.pdf_storage_path)

    if tenant_id:
        doc_dir = storage_root / tenant_id / document_id
        shutil.rmtree(doc_dir, ignore_errors=True)
    else:
        if storage_root.is_dir():
            for tenant_dir in storage_root.iterdir():
                if not tenant_dir.is_dir():
                    continue
                candidate = tenant_dir / document_id
                if candidate.is_dir():
                    shutil.rmtree(candidate, ignore_errors=True)
                    break

    return {"status": "deleted", "document_id": document_id, "collection": collection_name}


@router.get("/{document_id}/signed-url", status_code=200)
async def get_signed_url(
    document_id: str,
    current_user: dict = Depends(require_permission("query_documents")),
) -> dict:
    """Return a short-lived signed URL that react-pdf can use to fetch the PDF."""
    token = create_document_token(
        document_id=document_id,
        user_id=current_user.get("sub", ""),
        tenant_id=current_user.get("tenant_id"),
    )
    return {"url": f"/documents/{document_id}/file?token={token}"}


@router.get("/{document_id}/file", status_code=200)
async def get_document_file(
    document_id: str,
    token: str | None = QueryParam(default=None),
    bearer: str | None = Depends(optional_oauth2_scheme),
):
    """Stream the original PDF file for a given document.

    The file must have been stored during ingestion (post-v3.1).
    Pre-existing documents that were never stored will return 404.
    """
    tenant_id: str | None = None

    if token:
        try:
            payload = verify_document_token(token)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        if payload.get("document_id") != document_id:
            raise HTTPException(status_code=403, detail="Token document mismatch")
        tenant_id = payload.get("tenant_id")

    elif bearer:
        user = await get_current_user(bearer)
        if "query_documents" not in user.get("permissions", []):
            raise HTTPException(status_code=403, detail="Permission denied")
        tenant_id = user.get("tenant_id")

    else:
        raise HTTPException(
            status_code=401,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # ── Case 1: tenant-scoped lookup ─────────────────────────────
    if tenant_id:
        tenant_dir = STORAGE_ROOT / tenant_id / document_id
        meta_path = tenant_dir / "meta.json"

        if meta_path.is_file():
            return _stream_pdf(meta_path, tenant_dir)

    # ── Case 2: super-admin path — scan all tenants for document ─
    else:
        if STORAGE_ROOT.is_dir():
            for tenant_dir in STORAGE_ROOT.iterdir():
                if not tenant_dir.is_dir():
                    continue
                doc_dir = tenant_dir / document_id
                meta_path = doc_dir / "meta.json"
                if meta_path.is_file():
                    return _stream_pdf(meta_path, doc_dir)

    # ── Not found at all ─────────────────────────────────────────
    raise HTTPException(
        status_code=404,
        detail="File not stored for this document",
    )


def _stream_pdf(meta_path: Path, doc_dir: Path) -> FileResponse:
    """Read meta.json, locate the PDF file, and return a streaming FileResponse."""
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as exc:
        logger.error("Failed to read meta.json at %s: %s", meta_path, exc)
        raise HTTPException(status_code=500, detail="Failed to read document metadata")

    file_name = meta.get("file_name", "document.pdf")
    file_path = doc_dir / file_name

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="File not stored for this document",
        )

    # URL-encode filename for Content-Disposition (handles spaces & special chars)
    encoded_name = quote(file_name)

    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{encoded_name}"',
        },
    )
