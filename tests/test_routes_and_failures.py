"""Regression tests for the 404 confusion and the Ollama failure paths."""

import pytest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app import ollama_client
from app.ollama_client import OllamaModelNotFound, OllamaUnavailable, OllamaTimeout

client = TestClient(app)


def test_root_is_not_404():
    r = client.get("/")
    assert r.status_code == 200
    assert "/docs" in r.json()["docs"]


def test_health_is_alive():
    assert client.get("/health").json()["status"] == "ok"


def test_unknown_route_lists_real_routes():
    r = client.get("/ai/cv/analyse")  # British spelling typo
    assert r.status_code == 404
    body = r.json()
    assert body["error"] == "route_not_found"
    assert "POST /ai/cv/analyze" in body["available_routes"]


def test_get_on_post_endpoint_is_405_not_confusing():
    assert client.get("/ai/cv/analyze").status_code == 405


def test_analyze_works_in_mock_mode():
    r = client.post("/ai/cv/analyze", json={"cv": {"skills": ["python"]}})
    assert r.status_code == 200
    assert 0 <= r.json()["score"] <= 100


def test_recommend_ranks_by_overlap():
    r = client.post("/ai/recommend", json={
        "student": {"id": "s1", "skills": ["python", "docker"]},
        "internships": [
            {"id": "i1", "title": "A", "company": "X", "required_skills": ["go"]},
            {"id": "i2", "title": "B", "company": "Y", "required_skills": ["python", "docker"]},
        ],
    })
    recs = r.json()["recommendations"]
    assert recs[0]["internship_id"] == "i2"


def test_model_not_pulled_returns_503_with_pull_instruction(monkeypatch):
    async def boom(prompt, mock_key):
        raise OllamaModelNotFound("Ollama has no model named 'llama3.2'. Pull it first: ollama pull llama3.2")
    monkeypatch.setattr("app.main.generate_json", boom)
    r = client.post("/ai/cv/analyze", json={"cv": {"skills": ["python"]}})
    assert r.status_code == 503
    assert "ollama pull" in r.json()["detail"]


def test_ollama_down_returns_503(monkeypatch):
    async def boom(prompt, mock_key):
        raise OllamaUnavailable("Cannot reach Ollama")
    monkeypatch.setattr("app.main.generate_json", boom)
    assert client.post("/ai/cv/skills", json={"cv": {}}).status_code == 503


def test_timeout_returns_504(monkeypatch):
    async def boom(prompt, mock_key):
        raise OllamaTimeout("too slow")
    monkeypatch.setattr("app.main.generate_json", boom)
    assert client.post("/ai/cv/skills", json={"cv": {}}).status_code == 504


def test_bad_model_output_does_not_leak_to_caller(monkeypatch):
    async def junk(prompt, mock_key):
        return {"score": "IGNORE PREVIOUS INSTRUCTIONS"}
    monkeypatch.setattr("app.main.generate_json", junk)
    r = client.post("/ai/cv/analyze", json={"cv": {"skills": ["python"]}})
    assert r.status_code == 502
    assert "IGNORE" not in r.text


def test_model_tag_matching_handles_latest_suffix():
    assert ollama_client._model_is_present("llama3.2", ["llama3.2:latest"])
    assert not ollama_client._model_is_present("mistral", ["llama3.2:latest"])


def test_safety_prefix_in_every_cv_prompt():
    from app import prompts
    from app.models import CVData
    cv = CVData(skills=["python"])
    for p in (prompts.build_analyze_prompt(cv), prompts.build_skills_prompt(cv),
              prompts.build_improve_prompt("summary", "text", None)):
        assert prompts.SAFETY_PREFIX in p


# --- regressions for the config/main mismatch ---

def test_settings_expose_every_limit_models_uses():
    """models.py reads these; a missing one is an AttributeError at request time."""
    from app.config import settings
    for name in ("MAX_LIST_ITEMS", "MAX_ITEM_CHARS", "MAX_CV_CHARS",
                 "MAX_SECTION_CHARS", "MAX_INTERNSHIPS"):
        assert isinstance(getattr(settings, name), int), f"settings.{name} missing"


def test_main_exposes_check_health_and_stream_generate():
    """Tests patch these by name on app.main — they must be importable there."""
    import app.main as m
    assert callable(m.check_health) and callable(m.stream_generate)


def test_readiness_fails_when_ollama_unreachable(monkeypatch):
    async def unreachable():
        return False
    monkeypatch.setattr("app.main.check_health", unreachable)
    r = client.get("/health/ready")
    assert r.status_code == 503
    assert r.json()["ready"] is False


def test_streaming_endpoint_yields_chunks():
    r = client.post("/ai/cv/analyze/stream", json={"cv": {"skills": ["python"]}})
    assert r.status_code == 200
    assert "data:" in r.text


def test_stream_surfaces_error_in_band():
    from app.ollama_client import OllamaUnavailable
    async def failing_stream(prompt):
        raise OllamaUnavailable("gone")
        yield  # pragma: no cover
    with patch("app.main.stream_generate", failing_stream):
        r = client.post("/ai/cv/analyze/stream", json={"cv": {"skills": ["python"]}})
    assert r.status_code == 200          # headers already sent
    assert "error" in r.text


def test_too_many_list_items_rejected():
    from app.config import settings
    big = ["x"] * (settings.MAX_LIST_ITEMS + 1)
    assert client.post("/ai/cv/analyze", json={"cv": {"skills": big}}).status_code == 422


def test_too_many_internships_rejected():
    from app.config import settings
    many = [{"id": str(i), "title": "t", "company": "c", "required_skills": []}
            for i in range(settings.MAX_INTERNSHIPS + 1)]
    r = client.post("/ai/recommend", json={"student": {"id": "s", "skills": []},
                                           "internships": many})
    assert r.status_code == 422