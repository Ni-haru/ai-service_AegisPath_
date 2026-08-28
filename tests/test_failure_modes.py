"""
Failure-path tests with MOCK_MODE=false.

The behaviour under test: when the model is unavailable or misbehaving,
the service must fail honestly rather than serving fabricated CV
feedback that a user would reasonably believe came from a real model.
"""

import pytest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.ollama_client import OllamaUnavailable, OllamaBadOutput

client = TestClient(app)

SAMPLE = {"cv": {"skills": ["Python"], "education": [], "projects": [], "experience": []}}


def test_ollama_down_returns_503_not_fake_data(real_mode):
    async def boom(prompt, mock_response):
        raise OllamaUnavailable("connection refused")

    with patch("app.main.generate_json", boom):
        resp = client.post("/ai/cv/analyze", json=SAMPLE)

    assert resp.status_code == 503
    # Critically: no fabricated analysis in the body.
    assert "score" not in resp.json()


def test_malformed_model_output_returns_502(real_mode):
    async def garbage(prompt, mock_response):
        raise OllamaBadOutput("not json")

    with patch("app.main.generate_json", garbage):
        resp = client.post("/ai/cv/analyze", json=SAMPLE)

    assert resp.status_code == 502


def test_wrong_schema_from_model_returns_502_without_leaking_internals(real_mode):
    async def wrong_shape(prompt, mock_response):
        return {"totally": "wrong", "keys": 123}

    with patch("app.main.generate_json", wrong_shape):
        resp = client.post("/ai/cv/analyze", json=SAMPLE)

    assert resp.status_code == 502
    detail = resp.json()["detail"]
    # Should not echo raw model output or internal field names back.
    assert "totally" not in detail
    assert "validation error" not in detail.lower()


def test_readiness_fails_when_ollama_unreachable(real_mode):
    async def unreachable():
        return False

    with patch("app.main.check_health", unreachable):
        resp = client.get("/health/ready")

    assert resp.status_code == 503


def test_stream_surfaces_error_in_band(real_mode):
    async def failing_stream(prompt):
        raise OllamaUnavailable("gone")
        yield  # pragma: no cover

    with patch("app.main.stream_generate", failing_stream):
        with client.stream("POST", "/ai/cv/analyze/stream", json=SAMPLE) as resp:
            body = "".join(resp.iter_text())

    assert "[error]" in body
