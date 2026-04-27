"""Route – GET /documents/{document_id}/file (PDF streaming endpoint)."""

import json
import logging
import os
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])

STORAGE_ROOT = Path("./storage/documents")


@router.get("/{document_id}/file", status_code=200)
async def get_document_file(
    document_id: str,
    tenant_id: str | None = Query(default=None, max_length=128, description="Tenant ID for access control"),
):
    """Stream the original PDF file for a given document.

    The file must have been stored during ingestion (post-v3.1).
    Pre-existing documents that were never stored will return 404.
    """
    # ── Case 1: tenant_id provided — direct lookup ───────────────
    if tenant_id:
        tenant_dir = STORAGE_ROOT / tenant_id / document_id
        meta_path = tenant_dir / "meta.json"

        if meta_path.is_file():
            return _stream_pdf(meta_path, tenant_dir)

        # Check if document exists under a different tenant (→ 403)
        if STORAGE_ROOT.is_dir():
            for other_tenant in STORAGE_ROOT.iterdir():
                if not other_tenant.is_dir() or other_tenant.name == tenant_id:
                    continue
                other_meta = other_tenant / document_id / "meta.json"
                if other_meta.is_file():
                    raise HTTPException(status_code=403, detail="Access denied")

    # ── Case 2: no tenant_id — scan all tenants for document ─────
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
