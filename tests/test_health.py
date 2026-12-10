"""Tests for the FastAPI health endpoint."""

from fastapi.testclient import TestClient

from testpilot.api.app import create_app
from testpilot.config import Settings


def test_health_endpoint_returns_ok() -> None:
    """GET /health returns 200 with expected service metadata."""
    settings = Settings(_env_file=None, environment="test")
    client = TestClient(create_app(settings=settings))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app_name": "TestPilot AI",
        "version": "0.1.0",
        "environment": "test",
    }
