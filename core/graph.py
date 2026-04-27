from langgraph.graph import StateGraph, START, END
from core.state import EstherState
from core.nodes.memory_node import memory_node
from core.nodes.search_node import search_node
from core.nodes.strategy_node import strategy_node
from core.nodes.generate_node import generate_node
from core.nodes.vision_node import vision_node
from core.nodes.audit_node import audit_node

def route_after_generate(state: EstherState) -> str:
    """
    Routes to audit if confidence is HIGH/MEDIUM or if VLM steps are exhausted.
    Otherwise routes to vision.
    """
    if state.get("confidence") in ("HIGH", "MEDIUM"):
        return "audit"
    
    # Check if we've already exceeded VLM steps (cap is 4)
    if state.get("steps_taken", 0) >= 4:
        # Maps to audit with escalated=True in state
        return "refuse"
    
    return "vision"

# Define the graph
builder = StateGraph(EstherState)

builder.add_node("memory",   memory_node)
builder.add_node("search",   search_node)
builder.add_node("strategy", strategy_node)
builder.add_node("generate", generate_node)
builder.add_node("vision",   vision_node)
builder.add_node("audit",    audit_node)

builder.add_edge(START, "memory")
builder.add_edge("memory",   "search")
builder.add_edge("search",   "strategy")
builder.add_edge("strategy", "generate")

builder.add_conditional_edges(
    "generate", 
    route_after_generate, 
    {
        "audit":  "audit",   # HIGH or MEDIUM confidence
        "vision": "vision",  # LOW confidence AND steps_taken < 4
        "refuse": "audit",   # LOW confidence AND steps_taken >= 4
    }
)

builder.add_edge("vision", "audit")
builder.add_edge("audit", END)

# Compile graph
compiled_graph = builder.compile()
