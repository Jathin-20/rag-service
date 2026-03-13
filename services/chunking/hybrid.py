"""Hybrid prose chunker – wraps Docling's HybridChunker for non-table content."""

import tempfile
from pathlib import Path

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker as DoclingHybridChunker

from services.chunking.base import BaseChunker, Chunk


class HybridChunkerWrapper:
    """Chunker for standard prose (has_tables == False).

    Addresses the known 1-chunk regression by converting content through
    Docling's DocumentConverter first, then passing the structured document
    to the real HybridChunker.
    """

    def chunk(self, content: str) -> list[Chunk]:
        """Write content to a temp .md file, convert via Docling, then chunk."""
        with tempfile.NamedTemporaryFile(
            suffix=".md", mode="w", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            converter = DocumentConverter()
            docling_result = converter.convert(str(tmp_path))
            docling_doc = docling_result.document

            chunker = DoclingHybridChunker()
            raw_chunks = list(chunker.chunk(docling_doc))

            chunks: list[Chunk] = []
            for i, rc in enumerate(raw_chunks):
                text = rc.text if hasattr(rc, "text") else str(rc)
                chunks.append(Chunk(text=text, index=i))

            # Fallback: if Docling produced nothing, split by paragraphs
            if not chunks:
                paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
                chunks = [Chunk(text=p, index=i) for i, p in enumerate(paragraphs)]

            return chunks
        finally:
            tmp_path.unlink(missing_ok=True)

    def contextualize(self, chunk: Chunk) -> str:
        """Wrapper for Docling's contextualization. 
        Currently returns the text as-is unless specific LLM context is added.
        """
        return chunk.text
