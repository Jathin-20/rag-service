"""Extraction layer – data contracts and protocol."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from services.chunking.base import Chunk


@dataclass
class ExtractionResult:
    """Output produced by any document extractor."""

    content: str
    page_count: int
    has_tables: bool
    metadata: dict = field(default_factory=dict)


@dataclass
class StructuredExtractionResult:
    """Structured output from ADI extraction — includes pre-built chunks."""

    content: str  # raw result.content, kept for debug/fallback
    page_count: int
    has_tables: bool
    chunks: list[Chunk]
    metadata: dict = field(default_factory=dict)


class BaseExtractor(Protocol):
    """Protocol that every extractor must satisfy."""

    async def extract(self, file_path: Path) -> ExtractionResult: ...
