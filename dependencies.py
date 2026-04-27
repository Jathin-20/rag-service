"""Dependency injection – singleton providers for FastAPI Depends()."""

from fastapi import Depends
import fastapi.params

from core.qdrant import QdrantManager
from core.llm import LLMClient
from core.storage import FileStore
from services.embedding.encoder import EmbeddingEncoder
from services.extraction.adi import ADIExtractor
from services.search.hybrid_search import HybridSearcher
from services.search.reranker import CrossEncoderReranker
from services.embedding.reranker import CrossEncoderReranker as NewCrossEncoderReranker
from services.query.expansion import QueryExpander
from services.routing.router import AgenticQueryRouter
from services.routing.ambiguity import AmbiguityDetector
from services.observability.audit_logger import QueryAuditLogger
from services.observability.audit_logger import QueryAuditLogger

from services.memory.conversation_store import ConversationStore

from services.vision.fallback import VisionFallbackService

# ── singleton slots (set during lifespan startup) ───────────────
_qdrant_manager: QdrantManager | None = None
_llm_client: LLMClient | None = None
_embedding_encoder: EmbeddingEncoder | None = None
_adi_extractor: ADIExtractor | None = None
_file_store: FileStore | None = None
_reranker: CrossEncoderReranker | None = None
_new_reranker: NewCrossEncoderReranker | None = None
_query_expander: QueryExpander | None = None
_query_router: AgenticQueryRouter | None = None
_ambiguity_detector: AmbiguityDetector | None = None
_audit_logger: QueryAuditLogger | None = None
_conversation_store: ConversationStore | None = None
_vision_service: VisionFallbackService | None = None


# ── getters ─────────────────────────────────────────────────────

async def get_qdrant() -> QdrantManager:
    if _qdrant_manager is None:
        raise RuntimeError("QdrantManager has not been initialized.")
    return _qdrant_manager


async def get_llm() -> LLMClient:
    if _llm_client is None:
        raise RuntimeError("LLMClient has not been initialized.")
    return _llm_client


async def get_embedder() -> EmbeddingEncoder:
    if _embedding_encoder is None:
        raise RuntimeError("EmbeddingEncoder has not been initialized.")
    return _embedding_encoder


async def get_adi_extractor() -> ADIExtractor:
    if _adi_extractor is None:
        raise RuntimeError("ADIExtractor has not been initialized.")
    return _adi_extractor


async def get_file_store() -> FileStore:
    if _file_store is None:
        raise RuntimeError("FileStore has not been initialized.")
    return _file_store


async def get_reranker() -> CrossEncoderReranker:
    if _reranker is None:
        raise RuntimeError("CrossEncoderReranker has not been initialized.")
    return _reranker


async def get_new_reranker() -> NewCrossEncoderReranker:
    if _new_reranker is None:
        raise RuntimeError("NewCrossEncoderReranker has not been initialized.")
    return _new_reranker


async def get_query_expander() -> QueryExpander:
    if _query_expander is None:
        raise RuntimeError("QueryExpander has not been initialized.")
    return _query_expander


async def get_router() -> AgenticQueryRouter:
    if _query_router is None:
        raise RuntimeError("AgenticQueryRouter has not been initialized.")
    return _query_router


async def get_ambiguity_detector(
    llm: LLMClient = Depends(get_llm)
) -> AmbiguityDetector:
    if isinstance(llm, fastapi.params.Depends):
        llm = await get_llm()
    return AmbiguityDetector(llm=llm)


async def get_audit_logger() -> QueryAuditLogger:
    if _audit_logger is None:
        raise RuntimeError("QueryAuditLogger has not been initialized.")
    return _audit_logger


async def get_conversation_store() -> ConversationStore:
    if _conversation_store is None:
        raise RuntimeError("ConversationStore has not been initialized.")
    return _conversation_store


async def get_vision_service() -> VisionFallbackService:
    if _vision_service is None:
        raise RuntimeError("VisionFallbackService has not been initialized.")
    return _vision_service


async def get_searcher(
    qdrant: QdrantManager = Depends(get_qdrant),
) -> HybridSearcher:
    if isinstance(qdrant, fastapi.params.Depends):
        qdrant = await get_qdrant()
    return HybridSearcher(qdrant)
