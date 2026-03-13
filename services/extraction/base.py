"""Extraction layer – data contracts and protocol."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class ExtractionResult:
    """Output produced by any document extractor."""

    content: str
    page_count: int
    has_tables: bool
    metadata: dict = field(default_factory=dict)


class BaseExtractor(Protocol):
    """Protocol that every extractor must satisfy."""

    async def extract(self, file_path: Path) -> ExtractionResult: ...
