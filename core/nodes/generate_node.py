import asyncio
import time
import logging
from core.state import EstherState
from dependencies import get_llm

logger = logging.getLogger(__name__)

async def generate_node(state: EstherState) -> EstherState:
    """
    Wraps llm.answer_with_confidence(). 
    Adds asyncio.wait_for(timeout=30). Records timing.
    """
    from opentelemetry import trace
    tracer = trace.get_tracer("esther-rag")
    
    with tracer.start_as_current_span("node.generate") as span:
        llm = await get_llm()
        top_chunks = state.get("top_chunks", [])
        query = state.get("rewritten_query") or state.get("query")
        
        llm_start = time.perf_counter()
        try:
            # 30-second timeout as per plan
            answer_text, confidence, prompt_info = await asyncio.wait_for(
                llm.answer_with_confidence(top_chunks, query),
                timeout=30
            )
        except asyncio.TimeoutError:
            logger.error("LLM generation timed out after 30s")
            answer_text = "The request timed out. Please try again."
            confidence = "LOW"
            prompt_info = {}
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            answer_text = "An error occurred during generation."
            confidence = "LOW"
            prompt_info = {}
        
        llm_ms = int((time.perf_counter() - llm_start) * 1000)
        
        span.set_attribute("llm.confidence", confidence)
        span.set_attribute("llm.latency_ms", llm_ms)
        
        latency_ms = state.get("latency_ms", {"total": 0, "router": 0, "retrieval": 0, "llm": 0})
        latency_ms["llm"] = llm_ms

        return {
            "answer_text": answer_text,
            "confidence": confidence,
            "final_answer": answer_text,
            "latency_ms": latency_ms
        }
