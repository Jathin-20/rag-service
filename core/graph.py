from langgraph.graph import StateGraph, START, END
from core.state import EstherState
from core.nodes.memory_node import memory_node
from core.nodes.search_node import search_node
from core.nodes.abac_node import abac_node
from core.nodes.strategy_node import strategy_node
from core.nodes.generate_node import generate_node
from core.nodes.vision_node import vision_node
from core.nodes.audit_node import audit_node

# ── Total iteration cap across the entire graph ──────────────────
MAX_TOTAL_STEPS = 6

def route_after_generate(state: EstherState) -> str:
    """
    Routes to audit if confidence is HIGH/MEDIUM or if total steps are exhausted.
    Otherwise routes to vision.
    """
    if state.get("confidence") in ("HIGH", "MEDIUM"):
        return "audit"
    
    # Check if we've already exceeded the global step cap
    if state.get("steps_taken", 0) >= MAX_TOTAL_STEPS:
        # Maps to audit with escalated=True in state
        return "refuse"
    
    return "vision"

def route_after_vision(state: EstherState) -> str:
    """
    Routes after the vision node based on `vision_outcome`:
      - confident_answer  → audit  (VLM answered successfully)
      - found_pages       → search (VLM found page hints, re-retrieve)
      - exhausted         → audit  (all navigation paths failed)
    """
    outcome = state.get("vision_outcome", "exhausted")
    
    if outcome == "confident_answer":
        return "audit"
    
    if outcome == "found_pages":
        # Only loop back if we haven't hit the cap
        if state.get("steps_taken", 0) < MAX_TOTAL_STEPS:
            return "search"
        return "audit"
    
    # exhausted or unknown
    return "audit"


# Define the graph
builder = StateGraph(EstherState)

builder.add_node("memory",   memory_node)
builder.add_node("search",   search_node)
builder.add_node("abac",     abac_node)
builder.add_node("strategy", strategy_node)
builder.add_node("generate", generate_node)
builder.add_node("vision",   vision_node)
builder.add_node("audit",    audit_node)

builder.add_edge(START, "memory")
builder.add_edge("memory",   "search")
builder.add_edge("search",   "abac")
builder.add_edge("abac",     "strategy")
builder.add_edge("strategy", "generate")

builder.add_conditional_edges(
    "generate", 
    route_after_generate, 
    {
        "audit":  "audit",   # HIGH or MEDIUM confidence
        "vision": "vision",  # LOW confidence AND steps_taken < MAX
        "refuse": "audit",   # LOW confidence AND steps_taken >= MAX
    }
)

builder.add_conditional_edges(
    "vision",
    route_after_vision,
    {
        "audit":  "audit",   # confident_answer OR exhausted
        "search": "search",  # found_pages → re-retrieve with VLM hints
    }
)

builder.add_edge("audit", END)

# Compile graph
compiled_graph = builder.compile()
