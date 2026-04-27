"""Source-location builder — extracts SourceLocation list and citation_map from strategy output."""

import logging
import re
from typing import Any

from api.models.query import SourceLocation

logger = logging.getLogger(__name__)

# Regex to strip the [Section Heading] prefix injected at ingest time
_HEADING_PREFIX_RE = re.compile(r"^\[.*?\]\s*")


def _extract(chunk: dict, key: str, fallback: Any = None) -> Any:
    """Look up *key* first at top-level, then inside nested 'metadata' dict."""
    val = chunk.get(key)
    if val is not None:
        return val
    meta = chunk.get("metadata")
    if isinstance(meta, dict):
        return meta.get(key, fallback)
    return fallback


def _make_preview(text: str) -> str:
    """Strip [Heading] prefix and return first 120 chars."""
    cleaned = _HEADING_PREFIX_RE.sub("", text or "")
    return cleaned[:120]


def build_source_locations(
    context_data: list[dict],
    *,
    cap: int = 40,
) -> list[SourceLocation]:
    """Build a sorted, capped list of SourceLocation from raw strategy output dicts.

    Parameters
    ----------
    context_data : list[dict]
        Raw dicts returned by a strategy's ``execute()`` method.
        Expected keys per dict: text, chunk_index, metadata, score.
    cap : int
        Maximum number of locations to return.
    """
    locations: list[SourceLocation] = []

    for idx, chunk in enumerate(context_data):
        chunk_index = _extract(chunk, "chunk_index")
        if chunk_index is None:
            point_id = _extract(chunk, "id") or idx
            logger.warning("Skipping chunk with missing chunk_index (point_id=%s)", point_id)
            continue

        page_number = _extract(chunk, "page_number")
        if page_number is None:
            logger.warning("page_number is None for chunk_index=%s – defaulting to 0", chunk_index)
            page_number = 0

        locations.append(
            SourceLocation(
                citation_index=idx + 1,  # placeholder; overwritten by build_citation_map
                chunk_index=int(chunk_index),
                page_number=int(page_number),
                section_heading=_extract(chunk, "section_heading"),
                file_name=_extract(chunk, "file_name") or "unknown",
                document_id=_extract(chunk, "document_id") or _extract(chunk, "doc_id") or "unknown",
                score=float(
                    _extract(chunk, "score")
                    or _extract(chunk, "_rrf_score")
                    or _extract(chunk, "cross_encoder_score")
                    or 0.0
                ),
                chunk_preview=_make_preview(_extract(chunk, "text") or ""),
                is_primary=False,
                bounding_box=_extract(chunk, "bounding_box"),
            )
        )

    # Sort by score descending
    locations.sort(key=lambda loc: (-loc.score, loc.chunk_index))

    # Cap
    locations = locations[:cap]

    # Mark the single highest-scored chunk as primary
    if locations:
        locations[0].is_primary = True

    return locations


def build_citation_map(
    top_chunks: list,
    context_data: list[dict],
) -> dict[str, SourceLocation]:
    """Map each LLM-facing ``[i]`` citation index to a SourceLocation.

    The LLM receives context chunks numbered 1..N in the same order as
    ``top_chunks``. We build a SourceLocation for each, keyed by the
    string citation index ("1", "2", …) so the frontend can look up any
    ``[N]`` reference in the answer.

    Parameters
    ----------
    top_chunks : list[ScoredChunk]
        Chunks in LLM-facing order (same order as context_parts in llm.py).
    context_data : list[dict]
        Raw strategy output used for metadata extraction.
    """
    # Build a lookup from (document_id, chunk_index) → raw dict for metadata
    raw_lookup: dict[tuple[str, int], dict] = {}
    for cd in context_data:
        doc_id = _extract(cd, "document_id") or _extract(cd, "doc_id") or "unknown"
        c_idx = _extract(cd, "chunk_index")
        if c_idx is not None:
            raw_lookup[(doc_id, int(c_idx))] = cd

    citation_map: dict[str, SourceLocation] = {}
    best_score = -1.0
    best_key: str | None = None

    for i, sc in enumerate(top_chunks, 1):
        key = str(i)
        doc_id = sc.metadata.get("document_id") or sc.metadata.get("doc_id") or "unknown"
        chunk_index = getattr(sc, "index", None)
        if chunk_index is None:
            chunk_index = sc.metadata.get("chunk_index", 0)

        # Try to find richer metadata from the raw context_data
        raw = raw_lookup.get((doc_id, int(chunk_index)), {})

        page_number = _extract(raw, "page_number") if raw else sc.metadata.get("page_number")
        if page_number is None:
            page_number = 0

        section_heading = (
            _extract(raw, "section_heading") if raw
            else sc.metadata.get("section_heading")
        )

        file_name = (
            _extract(raw, "file_name") if raw
            else sc.metadata.get("file_name") or "unknown"
        )

        score = float(getattr(sc, "score", 0.0))

        loc = SourceLocation(
            citation_index=i,
            chunk_index=int(chunk_index),
            page_number=int(page_number),
            section_heading=section_heading,
            file_name=file_name,
            document_id=doc_id,
            score=score,
            chunk_preview=_make_preview(sc.text),
            is_primary=False,
            bounding_box=_extract(raw, "bounding_box") if raw else None,
        )

        citation_map[key] = loc

        if score > best_score or (score == best_score and (best_key is None or int(chunk_index) < citation_map[best_key].chunk_index)):
            best_score = score
            best_key = key

    # Mark primary
    if best_key and best_key in citation_map:
        citation_map[best_key].is_primary = True

    return citation_map
