"""Centralized configuration using Pydantic V2 BaseSettings."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Single source of truth for all application settings.

    Values are loaded from environment variables (or a `.env` file).
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Azure OpenAI ─────────────────────────────────────────────
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-06-01"
    azure_openai_deployment: str = "gpt-4o-mini"

    # ── Azure Document Intelligence ─────────────────────────────
    azure_doc_intelligence_endpoint: str = ""
    azure_doc_intelligence_key: str = ""

    # ── Qdrant ──────────────────────────────────────────────────
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    # ── Embedding ───────────────────────────────────────────────
    dense_model_name: str = "all-MiniLM-L6-v2"
    sparse_model_name: str = "bm25"
    late_model_name: str = "colbertv2.0"
    embedding_batch_size: int = 32

    # ── Chunking ────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── LLM ─────────────────────────────────────────────────────
    max_context_chars: int = 12_000

    # ── PDF Storage ──────────────────────────────────────────────
    pdf_storage_path: str = "./storage/documents"

    # ── Auth ─────────────────────────────────────────────────────
    auth_secret_key: str = "change-me-must-match-user-management-service"
    user_management_url: str = "http://localhost:8001"


@lru_cache()
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
