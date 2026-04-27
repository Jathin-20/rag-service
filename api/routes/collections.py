"""Route – GET/DELETE /collections."""

import re
from fastapi import APIRouter, Depends, HTTPException

from dependencies import get_qdrant
from core.qdrant import QdrantManager
from api.models.collections import CollectionListResponse, CollectionInfo, CollectionFilesResponse

router = APIRouter()


@router.get(
    "/collections",
    tags=["Collections"],
    response_model=CollectionListResponse,
    status_code=200
)
async def list_collections(
    qdrant: QdrantManager = Depends(get_qdrant),
) -> CollectionListResponse:
    """
    Returns all collections in Qdrant with their vector counts.
    Used by the UI to populate collection dropdowns and the collection browser.
    """
    try:
        collections_response = qdrant._client.get_collections()
        collections = collections_response.collections

        result: list[CollectionInfo] = []
        for c in collections:
            vector_count = None
            status = None
            try:
                info = qdrant._client.get_collection(c.name)
                # Handle pydantic v1 (getattr __root__) vs v2 compatibility in qdrant-client
                vector_count = getattr(
                    getattr(info, "vectors_count", None),
                    "__root__",
                    None
                ) or getattr(info, "vectors_count", None)
                status = str(getattr(info, "status", "")).lower() or None
            except Exception:
                pass

            result.append(CollectionInfo(
                name=c.name,
                vector_count=int(vector_count) if vector_count is not None else None,
                status=status,
            ))

        return CollectionListResponse(collections=result, total=len(result))

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/collections/{name}", tags=["Collections"], status_code=200)
async def delete_collection(
    name: str,
    qdrant: QdrantManager = Depends(get_qdrant),
) -> dict:
    try:
        qdrant.delete_collection(name)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "deleted", "collection": name}


@router.get("/collections/{name}/files", tags=["Collections"], response_model=CollectionFilesResponse, status_code=200)
async def list_collection_files(
    name: str,
    qdrant: QdrantManager = Depends(get_qdrant),
) -> CollectionFilesResponse:
    """
    Returns a sorted list of unique filenames in a collection, 
    with unique ID prefixes trimmed.
    """
    try:
        filenames = set()
        offset = None
        # Regex to match the 8-char hex prefix + underscore (e.g., 1234abcd_)
        prefix_pattern = re.compile(r"^[0-9a-fA-F]{8}_")

        while True:
            scroll_result, next_offset = qdrant._client.scroll(
                collection_name=name,
                scroll_filter=None,
                limit=1000,
                with_payload=["file_name"],
                with_vectors=False,
                offset=offset,
            )
            for pt in scroll_result:
                if pt.payload and "file_name" in pt.payload:
                    fname = pt.payload["file_name"]
                    # Trim the ID prefix if it matches the pattern
                    clean_name = prefix_pattern.sub("", fname)
                    filenames.add(clean_name)

            offset = next_offset
            if offset is None:
                break

        return CollectionFilesResponse(files=sorted(list(filenames)))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
