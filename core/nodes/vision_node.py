import os
import re
import base64
import fitz
import logging
from typing import Any
from core.state import EstherState
from config import get_settings
from dependencies import get_vision_service, get_qdrant, get_ambiguity_detector, get_conversation_store

logger = logging.getLogger(__name__)

async def get_page_image_base64(file_path: str, page_number: int) -> str | None:
    """Renders a PDF page to a base64 image using PyMuPDF."""
    try:
        if not os.path.exists(file_path):
            logger.error(f"PDF not found: {file_path}")
            return None
            
        doc = fitz.open(file_path)
        # fitz uses 0-indexed pages
        page = doc.load_page(max(0, page_number - 1))
        
        # Render to a high-res pixmap
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img_bytes = pix.tobytes("jpg")
        
        doc.close()
        return base64.b64encode(img_bytes).decode("utf-8")
    except Exception as e:
        logger.error(f"Error rendering PDF page {page_number} for {file_path}: {e}")
        return None

def extract_vlm_page(response_text: str) -> int | None:
    match = re.search(r"PAGE\s+(\d+)", response_text, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _resolve_pdf_path(file_name: str, top_chunks: list[Any]) -> str:
    """
    Resolve the PDF file path using the centralized config constant.
    Falls back to uploads/ if the config-based path does not exist (legacy compat).
    """
    settings = get_settings()
    
    # Extract tenant_id and document_id from chunk metadata
    tenant_id = "default"
    document_id = None
    for chunk in top_chunks:
        meta = chunk.metadata if hasattr(chunk, "metadata") else {}
        tid = meta.get("tenant_id")
        did = meta.get("document_id") or meta.get("doc_id")
        if tid:
            tenant_id = tid
        if did:
            document_id = did
        if tid and did:
            break
    
    # Primary path: config-based (matches ingest write path)
    if document_id:
        config_path = os.path.join(settings.pdf_storage_path, tenant_id, document_id, file_name)
        if os.path.exists(config_path):
            return config_path
    
    # Fallback: try the config base path with just tenant
    fallback_tenant = os.path.join(settings.pdf_storage_path, tenant_id, file_name)
    if os.path.exists(fallback_tenant):
        return fallback_tenant
    
    # Legacy fallback: uploads/ directory (for pre-migration files)
    legacy_path = os.path.join("uploads", file_name)
    if os.path.exists(legacy_path):
        logger.warning(
            "PDF found in legacy 'uploads/' path — not in config-based storage. "
            "Re-ingest this document to ensure vision fallback reliability."
        )
        return legacy_path
    
    # Nothing found — return the config-based path to produce a clear error
    if document_id:
        return os.path.join(settings.pdf_storage_path, tenant_id, document_id, file_name)
    return os.path.join(settings.pdf_storage_path, tenant_id, file_name)


async def vision_node(state: EstherState) -> EstherState:
    """
    Vision Fallback node — single-page-per-invocation design.

    The LangGraph orchestrator owns iteration:
      vision ─(found_pages)─→ search → generate → vision  (loop)
      vision ─(confident_answer)─→ audit                   (success)
      vision ─(exhausted)─→ audit                           (give up)

    Each invocation:
      1. Runs the ambiguity check (Recovery Path A).
      2. Picks the next page to scan from the file map.
      3. Calls the VLM on that page.
      4. Sets `vision_outcome` for the graph router.
    """
    query = state.get("rewritten_query") or state.get("query")
    top_chunks = state.get("top_chunks", [])
    collection_name = state.get("collection_name")
    current_steps = state.get("steps_taken", 0)
    
    vision_service = await get_vision_service()
    qdrant = await get_qdrant()
    ambiguity_detector = await get_ambiguity_detector()
    conversation_store = await get_conversation_store()
    
    # ── 5.1. Ambiguity Check (Recovery Path A) ──
    # We check if the low confidence is because of a "Fork in the road"
    history = []
    session_id = state.get("session_id")
    if session_id and session_id != "stateless":
        history = await conversation_store.get_history(session_id)
        
    logger.info("Confidence is LOW. Triggering Ambiguity Assessment as recovery path...")
    is_ambiguous, clarification_q, options = await ambiguity_detector.detect(
        query=state.get("query"), 
        search_results=top_chunks, 
        history=history
    )
    
    if is_ambiguous:
        return {
            "clarification_needed": True,
            "clarification_question": clarification_q,
            "clarification_options": options,
            "final_answer": "", # Chips do not render without answer=""
            "confidence": "MEDIUM",
            "escalated": False,
            "strategy_used": "clarification",
            "vision_outcome": "confident_answer",  # route to audit
            "steps_taken": current_steps
        }

    # ── 5.2. Vision Fallback (Recovery Path B) — single page scan ──
    vlm_log_lines = [
        "="*70,
        " ⛑️ [VISION FALLBACK INITIATED]",
        f" - Query........: {query}",
        f" - Steps taken..: {current_steps}",
        "="*70
    ]
    
    # Group top chunks by file_name to handle multi-doc
    file_map: dict[str, list[int]] = {}
    for chunk in top_chunks:
        fn = chunk.metadata.get("file_name") or getattr(chunk, "file_name", None)
        if not fn: continue
        if fn not in file_map: file_map[fn] = []
        pg = chunk.metadata.get("page_number") or getattr(chunk, "page_number", None)
        if pg and pg not in file_map[fn] and pg > 0:
            file_map[fn].append(pg)

    # Default return values (exhausted case)
    answer_text = state.get("answer_text", "No answer found through vision fallback.")
    confidence = state.get("confidence", "LOW")
    escalated = True
    strategy_used_name = "VisionFallback"
    source_locations = state.get("source_locations", [])
    citation_map = state.get("citation_map", {})
    vision_outcome = "exhausted"
    discovered_pages: list[int] = list(state.get("vision_pages_discovered", []))
    
    for file_name, suggested_pages in file_map.items():
        # ── Resolve PDF path using centralized config (C-4 fix) ──
        file_path = _resolve_pdf_path(file_name, top_chunks)
        msg = f" 🔍 [Discovery Mode] Scanning file: {file_name} at {file_path}"
        logger.info(msg); vlm_log_lines.append(msg)

        # Pick the first unscanned page
        page_num = None
        for pg in suggested_pages:
            page_num = pg
            break
        
        if page_num is None:
            msg = f" ⚠️ [Vision SKIP] No pages available for {file_name}"
            logger.info(msg); vlm_log_lines.append(msg)
            continue
        
        msg = f" 📸 [Vision Scanner] Analyzing Page {page_num} of {file_name}..."
        logger.info(msg); vlm_log_lines.append(msg)
        
        base64_img = await get_page_image_base64(file_path, page_num)
        if not base64_img:
            msg = f" ⚠️ [Vision ERROR] Image rendering failed for Page {page_num}"
            logger.error(msg); vlm_log_lines.append(msg)
            # Try TOC fallback
            toc_page = await qdrant.get_toc_page(collection_name, file_name)
            if toc_page:
                discovered_pages.append(toc_page)
                vision_outcome = "found_pages"
                msg = f" 🧭 [TOC Found] Will re-retrieve with page hint: {toc_page}"
                logger.info(msg); vlm_log_lines.append(msg)
            break

        v_answer, v_conf = await vision_service.execute(query, base64_img)
        
        if v_conf == "HIGH":
            # ── SUCCESS ──
            msg = f" ✅ [Vision SUCCESS] Answer found on Page {page_num}."
            logger.info(msg); vlm_log_lines.append(msg)
            
            answer_text = v_answer
            confidence = "HIGH"
            escalated = False
            vision_outcome = "confident_answer"

            # Override source attribution
            doc_id = top_chunks[0].metadata.get("document_id") or top_chunks[0].metadata.get("doc_id") or "unknown"
            source_locations = [{
                "citation_index": 1,
                "chunk_index": 0,
                "page_number": page_num,
                "section_heading": None,
                "file_name": file_name,
                "document_id": doc_id,
                "score": 1.0,
                "chunk_preview": f"[VLM] Full page {page_num} analysis",
                "is_primary": True,
                "bounding_box": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            }]
            citation_map = {}
            break
        
        elif v_conf == "REDIR":
            # ── VLM found a page reference — hand back to the orchestrator ──
            target_page = extract_vlm_page(v_answer)
            if target_page:
                msg = f" 🔄 [Vision REDIRECTION] VLM found reference pointing to Page {target_page}. Handing back to search."
                logger.info(msg); vlm_log_lines.append(msg)
                discovered_pages.append(target_page)
                vision_outcome = "found_pages"
            else:
                msg = f" ❌ [Vision DEAD END] VLM returned REDIR but no parseable page number."
                logger.info(msg); vlm_log_lines.append(msg)
            break
        
        else:
            # LOW / no answer on this page — try TOC as a last resort
            toc_page = await qdrant.get_toc_page(collection_name, file_name)
            if toc_page:
                discovered_pages.append(toc_page)
                vision_outcome = "found_pages"
                msg = f" 🧭 [TOC Fallback] Handing TOC page {toc_page} back to search."
                logger.info(msg); vlm_log_lines.append(msg)
            else:
                msg = f" 🛑 [Vision EXHAUSTED] No answer, no redirection, no TOC for {file_name}."
                logger.info(msg); vlm_log_lines.append(msg)
            break

    if vision_outcome == "exhausted":
        msg = " 🛑 [Vision TERMINATED] All navigation paths failed."
        logger.info(msg); vlm_log_lines.append(msg)
    
    vlm_log_lines.append("="*70)

    # Save VLM log to isolated file
    try:
        is_failure = vision_outcome == "exhausted"
        log_subdir = os.path.join("logs", "vlm", "failures") if is_failure else os.path.join("logs", "vlm")
        os.makedirs(log_subdir, exist_ok=True)
        
        vlm_log_path = os.path.join(log_subdir, f"vlm_session_{state.get('session_id', 'none')}.log")
        with open(vlm_log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(vlm_log_lines))
    except Exception as e:
        logger.error(f"Failed to save VLM log to file: {e}")

    return {
        "final_answer": answer_text,
        "confidence": confidence,
        "escalated": escalated,
        "strategy_used": strategy_used_name,
        "source_locations": source_locations,
        "citation_map": citation_map,
        "vision_outcome": vision_outcome,
        "vision_pages_discovered": discovered_pages,
        "steps_taken": current_steps + 1,
    }

