"""LangGraph node that filters retrieved chunks via ABAC."""

from __future__ import annotations

import logging

from fastapi import HTTPException

from core.auth import abac_check
from core.state import EstherState

logger = logging.getLogger(__name__)


async def abac_node(state: EstherState) -> dict:
    """Filter search results using the external ABAC service."""
    token = state.get("jwt_token")
    user_id = state.get("jwt_user_id")
    search_results: list[dict] = state.get("search_results", [])

    if not token or not user_id:
        return {}

    tenant_id = state.get("tenant_id") or ""
    collection_name = state.get("collection_name", "")
    document_ids = list(
        {
            chunk.get("document_id", "")
            for chunk in search_results
            if chunk.get("document_id")
        }
    )

    try:
        abac = await abac_check(
            token=token,
            user_id=user_id,
            tenant_id=tenant_id,
            collection_name=collection_name,
            document_ids=document_ids,
            operation="READ",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("ABAC check failed, passing through unfiltered: %s", exc)
        return {}

    accessible: set[str] = set(abac.get("accessible_document_ids", []))
    page_blacklists: dict[str, list[int]] = abac.get("page_blacklists", {})

    filtered = [chunk for chunk in search_results if chunk.get("document_id") in accessible]
    if page_blacklists:
        filtered = [
            chunk
            for chunk in filtered
            if chunk.get("page_number") not in page_blacklists.get(chunk.get("document_id", ""), [])
        ]

    logger.info(
        "ABAC: %d/%d chunks kept (collection=%s, user=%s)",
        len(filtered),
        len(search_results),
        collection_name,
        user_id,
    )
    return {"search_results": filtered}
