from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor

def setup_telemetry(project_name: str = "esther-rag") -> None:
    """Call once at application startup. Auto-instruments all LangGraph nodes,
    LangChain LLM calls, and retriever calls via OpenInference."""
    tracer_provider = register(
        project_name=project_name,
        endpoint="http://localhost:4317",   # Phoenix OTLP gRPC
        auto_instrument=True,
    )
    
    # LangChainInstrumentor also handles LangGraph if configured correctly
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
