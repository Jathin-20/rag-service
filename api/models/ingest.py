"""Pydantic V2 schemas for the /ingest endpoint."""

from pydantic import BaseModel, ConfigDict


class IngestResponse(BaseModel):
    """Response returned after a successful document ingestion."""

    model_config = ConfigDict(strict=False)

    file_name: str
    collection: str
    status: str
    parse_method: str
    num_chunks: int
    duration_sec: float
