"""ADI Extractor – Azure Document Intelligence implementation."""

import asyncio
import base64
from pathlib import Path

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
from azure.core.credentials import AzureKeyCredential

from services.extraction.base import BaseExtractor, ExtractionResult


class ADIExtractor:
    """Extract documents via Azure Document Intelligence (prebuilt-layout)."""

    def __init__(self, endpoint: str, key: str) -> None:
        self._client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key),
        )

    async def extract(self, file_path: Path) -> ExtractionResult:
        """Read and analyse a document, returning Markdown content."""

        def _sync_extract() -> ExtractionResult:
            with open(file_path, "rb") as f:
                file_bytes = f.read()

            poller = self._client.begin_analyze_document(
                model_id="prebuilt-layout",
                body=AnalyzeDocumentRequest(
                    bytes_source=base64.b64encode(file_bytes).decode("utf-8"),
                ),
                output_content_format="markdown",
            )
            result = poller.result()
            content: str = result.content or ""
            page_count: int = len(result.pages) if result.pages else 0
            has_tables: bool = "<table" in content.lower()
            return ExtractionResult(
                content=content,
                page_count=page_count,
                has_tables=has_tables,
                metadata={"file": str(file_path)},
            )

        return await asyncio.to_thread(_sync_extract)

