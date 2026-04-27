"""Pydantic V2 schemas for the /collections endpoint."""

from pydantic import BaseModel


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
