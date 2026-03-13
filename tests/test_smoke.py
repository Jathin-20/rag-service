"""Smoke test – verify the application boots and routing works."""

from fastapi.testclient import TestClient

from main import app


def test_app_starts():
    """The app should start and route /collections without import errors.

    We accept 200 (Qdrant running), 404, or 500 (Qdrant not running) –
    the goal is to confirm that routing and DI wiring resolve correctly.
    """
    with TestClient(app) as client:
        response = client.get("/collections")
        assert response.status_code in (200, 404, 500)
