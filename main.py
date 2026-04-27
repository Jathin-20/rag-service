"""
Esther RAG Service – application factory and lifespan.
"""

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
# Silence verbose HTTP request logs from Qdrant/OpenAI clients
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings
from core.telemetry import setup_telemetry

# Initialize telemetry before any LangChain/LangGraph imports
setup_telemetry()

import dependencies
from api.routes import ingest, query, collections, documents

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize singletons at startup and clean up on shutdown."""
    settings = get_settings()

    # ── startup ─────────────────────────────────────────────────
    from core.qdrant import QdrantManager
    from core.llm import LLMClient
    from core.storage import FileStore
    from services.embedding.encoder import EmbeddingEncoder
    from services.extraction.adi import ADIExtractor
    from services.search.reranker import CrossEncoderReranker
    from services.embedding.reranker import CrossEncoderReranker as NewCrossEncoderReranker
    from services.query.expansion import QueryExpander

    dependencies._qdrant_manager = QdrantManager(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
    )
    dependencies._llm_client = LLMClient(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        deployment=settings.azure_openai_deployment,
    )
    dependencies._embedding_encoder = EmbeddingEncoder(
        dense_model_name=settings.dense_model_name,
        sparse_model_name=settings.sparse_model_name,
        late_model_name=settings.late_model_name,
        batch_size=settings.embedding_batch_size,
    )
    dependencies._adi_extractor = ADIExtractor(
        endpoint=settings.azure_doc_intelligence_endpoint,
        key=settings.azure_doc_intelligence_key,
    )
    dependencies._file_store = FileStore()
    dependencies._reranker = CrossEncoderReranker()
    dependencies._new_reranker = NewCrossEncoderReranker()
    dependencies._query_expander = QueryExpander(llm_client=dependencies._llm_client)

    from services.routing.router import AgenticQueryRouter
    dependencies._query_router = AgenticQueryRouter(
        llm_model=dependencies._llm_client._model,
    )

    from services.observability.audit_logger import QueryAuditLogger
    dependencies._audit_logger = QueryAuditLogger(log_dir="logs")

    from core.redis import redis_manager
    from services.memory.conversation_store import ConversationStore
    dependencies._conversation_store = ConversationStore(
        redis_manager=redis_manager,
        llm_client=dependencies._llm_client
    )

    from services.vision.fallback import VisionFallbackService
    dependencies._vision_service = VisionFallbackService(
        llm_client=dependencies._llm_client
    )

    logger.info("Esther RAG Service started.")
    yield

    # ── shutdown ─────────────────────────────────────────────────
    logger.info("Esther RAG Service shutting down.")


def create_app() -> FastAPI:
    """Application factory."""
    application = FastAPI(
        title="Esther RAG Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(ingest.router)
    application.include_router(query.router)
    application.include_router(collections.router)
    application.include_router(documents.router)

    @application.get("/health")
    async def health_check():
        return {"status": "healthy", "version": "B5.3.1"}

    return application


app = create_app()
