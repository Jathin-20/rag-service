"""Pydantic V2 schemas for the /collections endpoint."""

from pydantic import BaseModel, Field


class CollectionInfo(BaseModel):
    """Detailed information about a Qdrant collection."""
    name: str
    vector_count: int | None = None
    status: str | None = None


class CollectionListResponse(BaseModel):
    """Wrapped list of collections with total count."""
    collections: list[CollectionInfo]
    total: int


class CollectionFilesResponse(BaseModel):
    """List of unique filenames in a collection."""
    files: list[str]


# ---------------------------------------------------------------------------
# Collection creation
# ---------------------------------------------------------------------------


class CreateCollectionRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)


# ---------------------------------------------------------------------------
# Collection document inventory
# ---------------------------------------------------------------------------


class DocumentInfo(BaseModel):
    """Metadata about a single ingested document within a collection."""

    document_id: str
    file_name: str
    chunk_count: int
    page_count: int
    tenant_id: str | None = None


class CollectionDocumentsResponse(BaseModel):
    documents: list[DocumentInfo]
    total: int
