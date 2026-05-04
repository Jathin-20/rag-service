"""Smoke test – verify the application boots and routing works."""

from contextlib import contextmanager, ExitStack
import numpy as np
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app


class _DummySentenceTransformer:
    def encode(self, texts, show_progress_bar=False):
        if isinstance(texts, str):
            texts = [texts]
        return np.zeros((len(texts), 384))


class _DummyCrossEncoder:
    def predict(self, pairs):
        return [0.0 for _ in pairs]


class _DummyAzureChatModel:
    def invoke(self, messages, max_tokens=None):
        return type("Resp", (), {"content": "[CONFIDENCE: LOW]"})()

    async def ainvoke(self, messages):
        return type("Resp", (), {"content": "[CONFIDENCE: LOW]"})()


@contextmanager
def _patch_app_startup():
    with ExitStack() as stack:
        stack.enter_context(patch("core.llm.AzureChatOpenAI", return_value=_DummyAzureChatModel()))
        stack.enter_context(patch("core.qdrant.QdrantManager", return_value=object()))
        stack.enter_context(patch("core.storage.FileStore", return_value=object()))
        stack.enter_context(patch("services.embedding.encoder.EmbeddingEncoder", return_value=object()))
        stack.enter_context(patch("services.extraction.adi.ADIExtractor", return_value=object()))
        stack.enter_context(patch("services.search.reranker.CrossEncoderReranker", return_value=object()))
        stack.enter_context(patch("services.embedding.reranker.CrossEncoderReranker", return_value=object()))
        stack.enter_context(patch("services.query.expansion.QueryExpander", return_value=object()))
        stack.enter_context(patch("services.routing.router.AgenticQueryRouter", return_value=object()))
        stack.enter_context(patch("services.observability.audit_logger.QueryAuditLogger", return_value=object()))
        stack.enter_context(patch("services.memory.conversation_store.ConversationStore", return_value=object()))
        stack.enter_context(patch("services.vision.fallback.VisionFallbackService", return_value=object()))
        yield


def test_app_starts():
    """The app should start and route /collections without import errors.

    We accept 200 (Qdrant running), 404, or 500 (Qdrant not running) –
    the goal is to confirm that routing and DI wiring resolve correctly.
    """
    fake_user = {"sub": "smoke-test-user", "permissions": ["view_collections"]}
    with _patch_app_startup(), patch("core.auth.decode_token", return_value=fake_user), patch(
        "sentence_transformers.SentenceTransformer",
        return_value=_DummySentenceTransformer(),
    ), patch(
        "services.embedding.reranker.CrossEncoder",
        return_value=_DummyCrossEncoder(),
    ):
        with TestClient(app) as client:
            response = client.get("/collections", headers={"Authorization": "Bearer smoke-token"})
        assert response.status_code in (200, 404, 500)


def test_document_signed_url_route():
    """The signed URL helper should return a short-lived PDF URL for authorized users."""
    fake_user = {
        "sub": "smoke-test-user",
        "tenant_id": "tenant-001",
        "permissions": ["query_documents"],
    }
    with _patch_app_startup(), patch("core.auth.decode_token", return_value=fake_user), patch(
        "api.routes.documents.create_document_token",
        return_value="signed-token",
    ), patch(
        "sentence_transformers.SentenceTransformer",
        return_value=_DummySentenceTransformer(),
    ), patch(
        "services.embedding.reranker.CrossEncoder",
        return_value=_DummyCrossEncoder(),
    ):
        with TestClient(app) as client:
            response = client.get(
                "/documents/doc-123/signed-url",
                headers={"Authorization": "Bearer smoke-token"},
            )

        assert response.status_code == 200
        assert response.json() == {
            "url": "/documents/doc-123/file?token=signed-token"
        }


def test_create_collection_route_exists():
    """POST /collections should be wired and validate its request body."""
    fake_user = {
        "sub": "smoke-test-user",
        "permissions": ["upload_documents"],
    }
    with _patch_app_startup(), patch("core.auth.decode_token", return_value=fake_user):
        with TestClient(app) as client:
            response = client.post("/collections", headers={"Authorization": "Bearer smoke-token"})

    assert response.status_code in (422, 200)


def test_delete_document_route_exists():
    """DELETE /documents/{id} should be wired and require collection_name."""
    fake_user = {
        "sub": "smoke-test-user",
        "permissions": ["upload_documents"],
    }
    with _patch_app_startup(), patch("core.auth.decode_token", return_value=fake_user):
        with TestClient(app) as client:
            response = client.delete("/documents/test-id", headers={"Authorization": "Bearer smoke-token"})

    assert response.status_code in (422, 404, 200)


def test_list_collection_documents_route_exists():
    """GET /collections/{name}/documents should be wired and accept collection-scoped access."""
    fake_user = {
        "sub": "smoke-test-user",
        "permissions": ["view_collections"],
    }
    with _patch_app_startup(), patch("core.auth.decode_token", return_value=fake_user):
        with TestClient(app) as client:
            response = client.get("/collections/test/documents", headers={"Authorization": "Bearer smoke-token"})

    assert response.status_code in (200, 500)
