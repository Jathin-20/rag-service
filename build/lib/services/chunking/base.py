"""Chunking base layer – data structures and protocol."""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Chunk:
    """A single text chunk produced by a chunker."""

    text: str
    index: int
    metadata: dict = field(default_factory=dict)


@dataclass
class ScoredChunk:
    """A chunk annotated with a relevance score (used after search / reranking)."""

    text: str
    index: int
    metadata: dict = field(default_factory=dict)
    score: float = 0.0


class BaseChunker(Protocol):
    """Protocol that every chunker must satisfy."""

    def chunk(self, content: str) -> list[Chunk]: ...

    def contextualize(self, chunk: Chunk) -> str: ...
