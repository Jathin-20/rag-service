"""ADI Extractor – Azure Document Intelligence implementation with structured chunking.

Sprint B5: Sections-based heading assignment + one-chunk-per-table.
"""

import asyncio
import base64
import re
import uuid
from pathlib import Path

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
from azure.core.credentials import AzureKeyCredential

from services.chunking.base import Chunk
from services.extraction.base import StructuredExtractionResult

try:
    from azure.ai.documentintelligence.models import DocumentAnalysisFeature

    _ADI_FEATURES = [DocumentAnalysisFeature.OCR_HIGH_RESOLUTION]
except (ImportError, AttributeError):
    _ADI_FEATURES = None


# ── Utility helpers (unchanged from B2) ──────────────────────────────────


def get_page_for_offset(offset: int, pages: list) -> int:
    for page in pages or []:
        if not page.spans:
            continue
        span = page.spans[0]
        start = span.offset
        end = span.offset + span.length
        if start <= offset < end:
            return page.page_number
    return 1


def normalise_cell_content(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"(\d)\s+(\d)\s*%", lambda m: m.group(1) + m.group(2) + "%", text)
    text = re.sub(r"(\d)\s+%", r"\1%", text)
    text = re.sub(r"\$\s+(\d)", r"$\1", text)
    return text


def clean_amount_cell(text: str) -> str:
    if not text:
        return text
    original = text
    cleaned = re.sub(r"^[^\d$]+", "", text)
    cleaned = re.sub(r"[^\d,.\$]+$", "", cleaned).strip()
    return cleaned or original


def is_garbage_paragraph(content: str) -> bool:
    if not content or not content.strip():
        return True
    stripped = content.strip()
    if len(stripped) <= 6 and re.fullmatch(r"[SGPHA*\-\–\|\\> ]+", stripped):
        return True
    if stripped.startswith(". ") or stripped.startswith("· ") or stripped.startswith("• "):
        return True
    return False


def _strip_heading_noise(content: str) -> str:
    """Strip leading single uppercase letter + space noise from heading text."""
    return re.sub(r'^[A-Z]\s+', '', content).strip()


def _extract_bbox(bounding_regions, pages: list) -> dict | None:
    """Extract a normalized 0-1 bounding box from ADI bounding_regions.

    Returns {"x0", "y0", "x1", "y1"} where values are ratios of page
    width/height.  Origin is top-left, matching CSS coordinates.
    """
    if not bounding_regions:
        return None
    region = bounding_regions[0]
    polygon = getattr(region, 'polygon', None)
    page_num = getattr(region, 'page_number', None)
    if not polygon or page_num is None:
        return None
    page = pages[page_num - 1] if page_num <= len(pages) else None
    if not page:
        return None
    pw = getattr(page, 'width', None)
    ph = getattr(page, 'height', None)
    if not pw or not ph:
        return None
    try:
        if hasattr(polygon[0], 'x'):
            pts = [(p.x / pw, p.y / ph) for p in polygon]
        else:
            pts = [(polygon[j] / pw, polygon[j + 1] / ph) for j in range(0, len(polygon), 2)]
    except (IndexError, TypeError, ZeroDivisionError):
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return {
        "x0": round(min(xs), 5),
        "y0": round(min(ys), 5),
        "x1": round(max(xs), 5),
        "y1": round(max(ys), 5),
    }


def is_toc_table(table) -> bool:
    col1_values = [
        cell.content
        for cell in table.cells
        if getattr(cell, "column_index", None) == 1 and getattr(cell, "row_index", None) > 0
    ]
    if not col1_values:
        return False
    toc_like = [
        v for v in col1_values if re.match(r"^\d+(-\d+)?$", (v or "").strip())
    ]
    return len(toc_like) / len(col1_values) > 0.5


# ── TASK 1: build_section_heading_map() ──────────────────────────────────


def build_section_heading_map(result) -> dict[str, str]:
    """
    Walks result.sections recursively.
    Returns a dict mapping element references to their nearest ancestor heading.

    Keys are strings like "/paragraphs/786" or "/tables/12".
    Values are the heading string of the nearest ancestor section that
    contains a title or sectionHeading paragraph as its first meaningful element.

    Falls back to empty string if no heading found.
    """
    sections = getattr(result, 'sections', None) or []
    paragraphs = result.paragraphs or []

    if not sections:
        return {}

    # Step 1: Build a map from section index to section object
    # Also build element_ref → list of section indices (an element may appear in multiple sections)
    element_to_sections: dict[str, list[int]] = {}
    section_objects: dict[int, object] = {}

    for sec_idx, section in enumerate(sections):
        section_objects[sec_idx] = section
        elements = getattr(section, 'elements', None) or []
        for elem_ref in elements:
            # elem_ref is a string like "/paragraphs/786" or "/tables/12" or "/sections/78"
            if elem_ref.startswith('/sections/'):
                continue  # child section references handled via tree walk
            element_to_sections.setdefault(elem_ref, []).append(sec_idx)

    # Step 2: Find each section's own heading (first title or sectionHeading paragraph)
    section_own_heading: dict[int, str] = {}

    for sec_idx, section in enumerate(sections):
        elements = getattr(section, 'elements', None) or []
        for elem_ref in elements:
            if elem_ref.startswith('/sections/'):
                continue
            if elem_ref.startswith('/paragraphs/'):
                try:
                    para_idx = int(elem_ref.split('/')[-1])
                except (ValueError, IndexError):
                    continue
                if para_idx < len(paragraphs):
                    para = paragraphs[para_idx]
                    role_val = para.role.value if para.role else None
                    if role_val in ('title', 'sectionHeading'):
                        content = _strip_heading_noise((para.content or '').strip())
                        if content:
                            section_own_heading[sec_idx] = content
                            break  # first meaningful heading found

    # Step 3: Build parent map from section tree (child sections referenced in elements)
    section_parent: dict[int, int] = {}

    for sec_idx, section in enumerate(sections):
        elements = getattr(section, 'elements', None) or []
        for elem_ref in elements:
            if elem_ref.startswith('/sections/'):
                try:
                    child_idx = int(elem_ref.split('/')[-1])
                except (ValueError, IndexError):
                    continue
                section_parent[child_idx] = sec_idx

    # Step 4: Resolve heading for each section — own heading or inherited from parent
    resolved_section_heading: dict[int, str] = {}
    visited: set[int] = set()

    def resolve_heading(sec_idx: int) -> str:
        if sec_idx in resolved_section_heading:
            return resolved_section_heading[sec_idx]
        if sec_idx in visited:
            return ''  # guard against circular references
        visited.add(sec_idx)

        own_h = section_own_heading.get(sec_idx, '')
        parent_idx = section_parent.get(sec_idx)
        
        if parent_idx is not None:
            parent_h = resolve_heading(parent_idx)
            if parent_h and own_h and parent_h != own_h:
                # Concatenate hierarchical path
                full_h = f"{parent_h} > {own_h}"
                resolved_section_heading[sec_idx] = full_h
                return full_h
            elif parent_h:
                resolved_section_heading[sec_idx] = parent_h
                return parent_h

        # If no parent or parent has no heading, use own heading
        resolved_section_heading[sec_idx] = own_h
        return own_h

        resolved_section_heading[sec_idx] = ''
        return ''

    for sec_idx in section_objects:
        resolve_heading(sec_idx)

    # Step 5: Map every element ref to its resolved heading
    # Use the deepest (innermost) section's heading for elements in multiple sections
    element_heading_map: dict[str, str] = {}

    for elem_ref, sec_indices in element_to_sections.items():
        # Deepest section = the one that is NOT a parent of any other section
        # containing this element. Simple heuristic: highest section index tends
        # to be more specific. But more accurate: pick the one with the most
        # ancestors in the chain.
        best_heading = ''
        best_depth = -1

        for sec_idx in sec_indices:
            # Count ancestor depth
            depth = 0
            current = sec_idx
            depth_visited = set()
            while current in section_parent and current not in depth_visited:
                depth_visited.add(current)
                current = section_parent[current]
                depth += 1
            heading = resolved_section_heading.get(sec_idx, '')
            if depth > best_depth or (depth == best_depth and heading):
                best_depth = depth
                best_heading = heading

        element_heading_map[elem_ref] = best_heading

    return element_heading_map


# ── TASK 2: find_table_parent_heading() ──────────────────────────────────


def find_table_parent_heading(table, paragraphs_on_page: list) -> str:
    """
    Given an ADI table object and the list of paragraphs on the same page,
    returns the content of the nearest title or sectionHeading paragraph
    whose bounding box bottom edge is above the table's bounding box top edge.

    paragraphs_on_page: list of ADI paragraph objects already filtered to this page.

    Returns empty string if nothing found.
    """
    # Get table's Y top from bounding_regions
    bounding_regions = getattr(table, 'bounding_regions', None)
    if not bounding_regions or not bounding_regions[0].polygon:
        return ''

    polygon = bounding_regions[0].polygon
    # polygon is a flat list: [x0, y0, x1, y1, x2, y2, x3, y3]
    # or it could be a list of Point objects with x, y attributes
    try:
        if hasattr(polygon[0], 'y'):
            # List of Point objects
            table_y_top = polygon[0].y
        else:
            # Flat list of coordinates
            table_y_top = polygon[1]  # y of top-left corner
    except (IndexError, TypeError):
        return ''

    candidates: list[tuple[float, str]] = []

    for para in paragraphs_on_page:
        role_val = para.role.value if para.role else None
        if role_val not in ('title', 'sectionHeading'):
            continue

        para_regions = getattr(para, 'bounding_regions', None)
        if not para_regions or not para_regions[0].polygon:
            continue

        para_polygon = para_regions[0].polygon
        try:
            if hasattr(para_polygon[0], 'y'):
                para_y_bottom = para_polygon[2].y  # bottom-right y
            else:
                para_y_bottom = para_polygon[7]  # y of bottom-left corner
        except (IndexError, TypeError):
            continue

        if para_y_bottom < table_y_top:
            gap = table_y_top - para_y_bottom
            content = _strip_heading_noise((para.content or '').strip())
            if content:
                candidates.append((gap, content))

    if not candidates:
        return ''

    # Sort by gap ascending — closest paragraph wins
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


# ── TASK 3: chunk_table() — one chunk per table ──────────────────────────


def _table_to_markdown(table) -> str:
    """Helper to build the full table markdown – shared across all row chunks."""
    if not table.cells:
        return ""

    # Build row map {row_index: {col_index: cell_content}}
    rows: dict[int, dict[int, str]] = {}
    max_col = 0
    header_row_indices: set[int] = set()

    for cell in table.cells:
        r = getattr(cell, 'row_index', 0)
        c = getattr(cell, 'column_index', 0)
        span = getattr(cell, 'column_span', 1) or 1
        kind = getattr(cell, 'kind', '')

        content = normalise_cell_content(cell.content or '')
        # Clean noise before dollar amounts: "G\n$200" → "$200"
        content = re.sub(r'^[A-Z*\-\s]+(?=\$)', '', content).strip()

        for col_offset in range(span):
            rows.setdefault(r, {})[c + col_offset] = content
            max_col = max(max_col, c + col_offset)

        if kind == 'columnHeader':
            header_row_indices.add(r)

    num_cols = max_col + 1

    # Build markdown rows
    md_lines: list[str] = []

    # Determine header rows (row 0 if columnHeader kind, else just row 0)
    if not header_row_indices:
        header_row_indices = {0}

    sorted_rows = sorted(rows.keys())

    for r_idx in sorted_rows:
        row = rows[r_idx]
        cells = []
        for c_idx in range(num_cols):
            cell_text = row.get(c_idx, '')
            # Escape pipe characters in cell content
            cell_text = cell_text.replace('|', '\\|')
            cells.append(cell_text)

        md_line = '| ' + ' | '.join(cells) + ' |'
        md_lines.append(md_line)

        # Add separator after header row(s)
        if r_idx in header_row_indices:
            sep = '| ' + ' | '.join(['---'] * num_cols) + ' |'
            md_lines.append(sep)

    return '\n'.join(md_lines)


def chunk_table(
    table,
    section_heading: str,
    page_number: int,
    document_metadata: dict,
) -> list[Chunk]:
    """
    B5 Revert: Returns a single Chunk for the entire table as Markdown.
    
    This preserves the 2D relationship between column headers and rows, 
    preventing 'Tier Hijacking' where individual rows lose context.
    """
    if not table.cells:
        return []

    is_toc = is_toc_table(table)
    table_md = _table_to_markdown(table)

    if is_toc:
        table_md = f"[TABLE OF CONTENTS]\n{table_md}"

    # Build the cohesive text block
    if section_heading:
        text = f"[{section_heading}]\n{table_md}"
    else:
        text = table_md

    chunk = Chunk(
        text=text,
        index=0,  # assigned by ingest pipeline
        metadata={
            "section_heading": section_heading,
            "page_number": page_number,
            "is_toc": is_toc,
            "is_table": True,
            "document_type": "table",
        },
    )
    return [chunk]


# ── TASK 4: Rewritten build_section_map() — sections-based ──────────────


def build_section_map(
    paragraphs: list,
    pages: list,
    element_heading_map: dict[str, str] | None = None,
) -> tuple[dict, dict]:
    """
    Returns (section_map, page_map) where section_map[i] is the heading
    prefix string for paragraph index i.

    B5: Uses element_heading_map from build_section_heading_map() as the PRIMARY
    heading source. Falls back to sequential paragraph walk only when the
    sections-based map returns empty.

    Tracks two heading levels based on typographic conventions:
      parent_heading: ALL-CAPS headings marking major section boundaries
      child_heading:  Mixed-case sub-section headings within a parent

    Prefix format: "PARENT | CHILD" when both exist and differ,
                   "PARENT" when no child heading is active.
    """
    section_map: dict[int, str] = {}
    page_map: dict[int, int] = {}

    # Fallback: sequential heading tracker (only used when sections map misses)
    parent_heading = "General"
    child_heading: str | None = None
    SKIP_ROLES = {"pageHeader", "pageFooter", "pageNumber"}

    for i, para in enumerate(paragraphs):
        role_val = para.role.value if para.role else None
        if role_val in SKIP_ROLES:
            continue

        content = (para.content or "").strip()
        offset = para.spans[0].offset if para.spans else 0

        # PRIMARY: Look up heading from sections-based map
        elem_ref = f"/paragraphs/{i}"
        sections_heading = ''
        if element_heading_map:
            sections_heading = element_heading_map.get(elem_ref, '')

        if role_val == "sectionHeading":
            # Update fallback trackers even for sectionHeadings
            alpha_only = re.sub(r"[^a-zA-Z]", "", content)
            is_major = len(alpha_only) > 6 and alpha_only == alpha_only.upper()
            if is_major:
                parent_heading = content
                child_heading = None
            else:
                child_heading = content
            continue

        if role_val == "title":
            # Titles also update the fallback tracker
            parent_heading = content
            child_heading = None
            continue

        # Resolve heading: sections map first, fallback second
        if sections_heading:
            heading_prefix = sections_heading
        else:
            # Fallback: use sequential heading tracking
            heading_prefix = parent_heading
            if child_heading is not None and child_heading != parent_heading:
                heading_prefix = f"{parent_heading} | {child_heading}"

        section_map[i] = heading_prefix
        page_map[i] = get_page_for_offset(offset, pages)

    return section_map, page_map


# Replaces generic Transamerica marketing subheadings with the plan name.
# These headings are correct per the ADI sections[] tree but useless as
# embedding context — they pull chunks toward generic terms instead of
# toward Transamerica/life insurance queries.
# Confirmed from ADI JSON analysis: sections 71-73 and 76 (pages 20-21)
# resolve to these headings for all Transamerica Life Insurance content.
# Only applied when document_type == "benefits_guide".
_HEADING_OVERRIDE_MAP: dict[str, str] = {
    'HELP GIVE THEM FREEDOM FROM WORRY': 'TRANSAMERICA LIFE INSURANCE',
    'HIGHLIGHTS':                         'TRANSAMERICA LIFE INSURANCE',
    'PROTECTION YOU CAN TRUST':           'TRANSAMERICA LIFE INSURANCE',
}
# "Questions?" is intentionally excluded:
# - Page 21 Transamerica footnotes are noise filtered by the 50-char filter
# - Page 22 Questions? was fixed by B5 sections[] → now correctly resolves
#   to "BOSTON MUTUAL ACCIDENT INSURANCE" via section 77. Do not override it.


def _apply_heading_override(heading: str, document_type: str, page_number: int = 0) -> str:
    if document_type != 'benefits_guide':
        return heading
    # Only override headings on Transamerica pages (20-21)
    if page_number not in {20, 21}:
        return heading
    return _HEADING_OVERRIDE_MAP.get(heading, heading)


# ── ADIExtractor class ───────────────────────────────────────────────────


class ADIExtractor:
    """Extract documents via Azure Document Intelligence (prebuilt-layout)."""

    def __init__(self, endpoint: str, key: str) -> None:
        self._client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key),
        )

    async def extract(self, file_path: Path, document_type: str | None = None) -> StructuredExtractionResult:
        def _sync_extract() -> StructuredExtractionResult:
            with open(file_path, "rb") as f:
                file_bytes = f.read()

            call_kwargs = {}
            if _ADI_FEATURES:
                call_kwargs["features"] = _ADI_FEATURES

            poller = self._client.begin_analyze_document(
                model_id="prebuilt-layout",
                body=AnalyzeDocumentRequest(
                    bytes_source=base64.b64encode(file_bytes).decode("utf-8"),
                ),
                **call_kwargs,
            )
            result = poller.result()

            paragraphs = result.paragraphs or []
            tables = result.tables or []
            pages = result.pages or []
            page_count = len(pages)
            has_tables = len(tables) > 0

            # ── B5 TASK 6: Wire everything together ──────────────────

            # Step 1: Build sections-based heading map (TASK 1)
            element_heading_map = build_section_heading_map(result)

            # Step 2: Build section_map for paragraphs using sections (TASK 4)
            section_map, page_map = build_section_map(
                paragraphs, pages, element_heading_map=element_heading_map
            )

            # Step 3: Build page-indexed paragraph lists for spatial fallback
            page_paragraphs: dict[int, list] = {}
            for para in paragraphs:
                offset = para.spans[0].offset if para.spans else 0
                pg = get_page_for_offset(offset, pages)
                page_paragraphs.setdefault(pg, []).append(para)

            # Step 4: Collect all elements (prose paragraphs + table chunks)
            elements: list[dict] = []
            SKIP_ROLES = {"pageHeader", "pageFooter", "pageNumber", "sectionHeading"}
            MIN_PARA_LENGTH = 10

            for i, para in enumerate(paragraphs):
                role_val = para.role.value if para.role else None
                if role_val in SKIP_ROLES:
                    continue
                # Skip title paragraphs as standalone chunks — they are headings
                if role_val == "title":
                    continue
                content = (para.content or "").strip()
                if is_garbage_paragraph(content):
                    continue
                if len(content) < MIN_PARA_LENGTH:
                    continue
                offset = para.spans[0].offset if para.spans else 0
                heading = section_map.get(i, "General")
                page_num = page_map.get(i, 1)
                heading = _apply_heading_override(heading, document_type or "", page_num)
                elements.append(
                    {
                        "type": "para",
                        "offset": offset,
                        "text": normalise_cell_content(content),
                        "section_heading": heading,
                        "page_number": page_num,
                        "is_toc": False,
                        "is_table": False,
                        "bounding_box": _extract_bbox(
                            getattr(para, 'bounding_regions', None), pages
                        ),
                    }
                )

            # Step 5: Process tables — one chunk per table (TASK 3)
            for t_idx, table in enumerate(tables):
                t_offset = table.spans[0].offset if table.spans else 0
                t_page = get_page_for_offset(t_offset, pages)

                # Resolve heading: sections map first, spatial fallback second
                table_ref = f"/tables/{t_idx}"
                t_heading = element_heading_map.get(table_ref, '')

                if not t_heading:
                    # TASK 2: Spatial fallback
                    paras_on_page = page_paragraphs.get(t_page, [])
                    t_heading = find_table_parent_heading(table, paras_on_page)

                if not t_heading:
                    t_heading = "General"

                t_heading = _apply_heading_override(t_heading, document_type or "", t_page)

                table_chunks = chunk_table(
                    table,
                    section_heading=t_heading,
                    page_number=t_page,
                    document_metadata={},
                )

                for tc in table_chunks:
                    elements.append(
                        {
                            "type": "table",
                            "offset": t_offset,
                            "text": tc.text,
                            "section_heading": tc.metadata["section_heading"],
                            "page_number": tc.metadata["page_number"],
                            "is_toc": tc.metadata["is_toc"],
                            "is_table": True,
                            "bounding_box": _extract_bbox(
                                getattr(table, 'bounding_regions', None), pages
                            ),
                        }
                    )

            # Step 6: Sort by document order and assign sequential chunk_index
            elements.sort(key=lambda x: x["offset"])

            chunks: list[Chunk] = []
            for idx, el in enumerate(elements):
                metadata = {
                    "section_heading": el.get("section_heading", "General"),
                    "page_number": el.get("page_number", 1),
                    "is_toc": el.get("is_toc", False),
                    "is_table": el.get("is_table", False),
                    "bounding_box": el.get("bounding_box"),
                }

                chunks.append(
                    Chunk(
                        text=el["text"],
                        index=idx,
                        metadata=metadata,
                    )
                )

            return StructuredExtractionResult(
                content=result.content or "",
                page_count=page_count,
                has_tables=has_tables,
                chunks=chunks,
                metadata={"file": str(file_path)},
            )

        return await asyncio.to_thread(_sync_extract)
