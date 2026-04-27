import os
import re
import base64
import fitz
import logging
from typing import Any
from core.state import EstherState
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

async def vision_node(state: EstherState) -> EstherState:
    """
    Wraps VisionFallbackService. 
    Implements the triple-tier navigation loop (Suggested -> TOC -> Redir).
    Records logs to logs/vlm.
    """
    query = state.get("rewritten_query") or state.get("query")
    top_chunks = state.get("top_chunks", [])
    collection_name = state.get("collection_name")
    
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
            "steps_taken": 0
        }

    # ── 5.2. Vision Fallback (Recovery Path B) ──
    vlm_log_lines = [
        "="*70,
        " ⛑️ [VISION FALLBACK INITIATED]",
        f" - Query........: {query}",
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

    vlm_success = False
    pages_scanned_count = 0
    
    # Initialize return variables to prevent UnboundLocalError if loop finishes without success
    answer_text = state.get("answer_text", "No answer found through vision fallback.")
    confidence = state.get("confidence", "LOW")
    escalated = state.get("escalated", True)
    strategy_used_name = "VisionFallback"
    source_locations = state.get("source_locations", [])
    citation_map = state.get("citation_map", {})
    
    for file_name, suggested_pages in file_map.items():
        if vlm_success: break
        
        file_path = os.path.join("uploads", file_name)
        msg = f" 🔍 [Discovery Mode] Scanning file: {file_name}"
        logger.info(msg); vlm_log_lines.append(msg)

        pages_to_check = suggested_pages[:3]
        scanned_pages = set()
        toc_added = False
        jump_count = 0
        
        # Plan says "refusal at steps_taken >= 4" so we cap jump_count at 4
        while pages_to_check and jump_count < 4:
            page_num = pages_to_check.pop(0)
            if page_num in scanned_pages: continue
            scanned_pages.add(page_num)
            jump_count += 1
            pages_scanned_count += 1
            
            msg = f" 📸 [Vision Scanner] Analyzing Page {page_num} of {file_name}..."
            logger.info(msg); vlm_log_lines.append(msg)
            
            base64_img = await get_page_image_base64(file_path, page_num)
            if not base64_img:
                msg = f" ⚠️ [Vision ERROR] Image rendering failed for Page {page_num}"; logger.error(msg); vlm_log_lines.append(msg)
                continue

            v_answer, v_conf = await vision_service.execute(query, base64_img)
            
            if v_conf == "HIGH":
                msg = f" ✅ [Vision SUCCESS] Answer found on Page {page_num}."
                logger.info(msg); vlm_log_lines.append(msg)
                
                answer_text = v_answer
                confidence = "HIGH"
                escalated = False
                strategy_used_name = "VisionFallback"
                vlm_success = True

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
                target_page = extract_vlm_page(v_answer)
                if target_page and target_page not in scanned_pages:
                    msg = f" 🔄 [Vision REDIRECTION] VLM found reference pointing to Page {target_page}. Jumping..."
                    logger.info(msg); vlm_log_lines.append(msg)
                    pages_to_check.insert(0, target_page)
                else:
                    msg = f" ❌ [Vision DEAD END] VLM pointed to Page {target_page} but it was already scanned or invalid."
                    logger.info(msg); vlm_log_lines.append(msg)
            
            # Tier 2: If Tier 1 exhausted, check the TOC using metadata
            if not pages_to_check and not vlm_success and not toc_added:
                msg = f" 🗺️ [TOC Fallback] RAG-suggested pages exhausted. Searching for Document TOC..."
                logger.info(msg); vlm_log_lines.append(msg)
                toc_page = await qdrant.get_toc_page(collection_name, file_name)
                if toc_page and toc_page not in scanned_pages:
                    msg = f" 🧭 [TOC Found] Jumping to Page {toc_page} to find navigation links."
                    logger.info(msg); vlm_log_lines.append(msg)
                    pages_to_check.append(toc_page)
                else:
                    msg = f" ⚠️ [TOC Missing] No 'is_toc' tag found. Attempting hardcoded Page 2 sweep..."
                    logger.info(msg); vlm_log_lines.append(msg)
                    if 2 not in scanned_pages: pages_to_check.append(2)
                toc_added = True

        if not vlm_success:
            msg = f" 🛑 [Vision TERMINATED] All navigation paths in {file_name} failed."
            logger.info(msg); vlm_log_lines.append(msg)
            vlm_log_lines.append("="*70)

    # Save to isolated file
    try:
        is_ultimate_failure = not vlm_success
        log_subdir = os.path.join("logs", "vlm", "failures") if is_ultimate_failure else os.path.join("logs", "vlm")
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
        "steps_taken": pages_scanned_count
    }
