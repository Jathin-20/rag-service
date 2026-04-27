# Backend Handoff: List Documents in Collection

**Goal**: Implement a new endpoint to retrieve all unique filenames in a specific collection. This is required for the "Knowledge Base" panel in the frontend to show the full corpus.

**Target File**: `api/routes/collections.py`

**Proposed Feature**:
Add a new route `GET /collections/{name}/files`.

**Implementation details**:
1. Use the `qdrant._client.scroll` method.
2. Filter by `collection_name` (or just scroll the collection if they are separate).
3. Use `with_payload=["file_name"]` to minimize data transfer.
4. Use a `set` to collect unique filenames from the scroll results (handle pagination with `next_page_offset` if necessary, though for metadata scroll it might be fast enough).
5. Return a JSON response: `{"files": ["file1.pdf", "file2.pdf", ...]}`.

**Example Endpoint logic**:
```python
@router.get("/collections/{name}/files", tags=["Collections"], status_code=200)
async def list_collection_files(
    name: str,
    qdrant: QdrantManager = Depends(get_qdrant),
) -> dict:
    try:
        # Note: If the collection name is in the payload 'collection_name', 
        # use a filter. If each collection is a Qdrant collection, just scroll it.
        # Based on current setup, it seems each 'collection' in UI is a Qdrant collection.
        
        filenames = set()
        offset = None
        while True:
            scroll_result, next_offset = qdrant._client.scroll(
                collection_name=name,
                scroll_filter=None, # or appropriate filter
                limit=1000,
                with_payload=["file_name"],
                with_vectors=False,
                offset=offset,
            )
            for pt in scroll_result:
                if pt.payload and "file_name" in pt.payload:
                    filenames.add(pt.payload["file_name"])
            
            offset = next_offset
            if offset is None:
                break
        
        return {"files": sorted(list(filenames))}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
```

**Verification**:
Test via Swagger UI (`/docs`) or `curl`:
`curl http://localhost:8000/collections/MyCollection/files`
Should return a list of filenames.
