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
        "student": {"skills": ["python", "docker"]},
        "internships": [
            {"id": 1, "title": "A", "required_skills": ["go"]},
            {"id": 2, "title": "B", "required_skills": ["python", "docker"]},
        ],
    })
    assert r.status_code == 200, r.text
    recs = r.json()["recommendations"]
    assert recs[0]["internship_id"] == 2


def test_model_not_pulled_returns_503_with_pull_instruction(monkeypatch):
    async def boom(prompt, mock_response):
        raise OllamaModelNotFound("Ollama has no model named 'llama3.2'. Pull it first: ollama pull llama3.2")
    monkeypatch.setattr("app.main.generate_json", boom)
    r = client.post("/ai/cv/analyze", json={"cv": {"skills": ["python"]}})
    assert r.status_code == 503
    assert "ollama pull" in r.json()["detail"]


def test_ollama_down_returns_503(monkeypatch):
    async def boom(prompt, mock_response):
        raise OllamaUnavailable("Cannot reach Ollama")
    monkeypatch.setattr("app.main.generate_json", boom)
    assert client.post("/ai/cv/skills", json={"cv": {}}).status_code == 503


def test_timeout_returns_504(monkeypatch):
    async def boom(prompt, mock_response):
        raise OllamaTimeout("too slow")
    monkeypatch.setattr("app.main.generate_json", boom)
    assert client.post("/ai/cv/skills", json={"cv": {}}).status_code == 504


def test_bad_model_output_does_not_leak_to_caller(monkeypatch):
    async def junk(prompt, mock_response):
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
    for p in (prompts.analyze_prompt(cv.model_dump_json()),
              prompts.skills_extract_prompt(cv.model_dump_json()),
              prompts.improve_prompt("summary", "text")):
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
    assert r.text.strip(), "stream produced no chunks"
    assert "[error]" not in r.text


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
    many = [{"id": i, "title": "t", "required_skills": []}
            for i in range(settings.MAX_INTERNSHIPS + 1)]
    r = client.post("/ai/recommend", json={"student": {"skills": []},
                                           "internships": many})
    assert r.status_code == 422
"""Guards the failure that mock-mode drift causes: green mocks, 502 in real mode."""
from app.models import AnalyzeResponse, SkillsExtractResponse, ImproveResponse
from app.ollama_client import MOCK_ANALYZE, MOCK_SKILLS, mock_improve


def test_every_mock_validates_against_its_response_model():
    AnalyzeResponse.model_validate(MOCK_ANALYZE)
    SkillsExtractResponse.model_validate(MOCK_SKILLS)
    ImproveResponse.model_validate(mock_improve("summary", "some text"))


def test_mock_improve_echoes_the_caller_content():
    assert mock_improve("summary", "hello")["original"] == "hello"


# --- company-side ranking ---

def test_rank_students_orders_by_coverage_of_required_skills():
    r = client.post("/ai/rank/students", json={
        "internship": {"id": 7, "title": "AI", "required_skills": ["python", "docker", "pytorch"]},
        "students": [{"id": 1, "skills": ["python"]},
                     {"id": 2, "skills": ["python", "docker", "pytorch"]}],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert [s["student_id"] for s in body["ranked"]] == [2, 1]
    assert body["ranked"][0]["score"] == 1.0
    assert body["schema_version"] and body["generated_at"]


def test_rank_students_min_score_and_limit_filter():
    payload = {
        "internship": {"id": 1, "title": "t", "required_skills": ["a", "b"]},
        "students": [{"id": 1, "skills": ["a", "b"]}, {"id": 2, "skills": ["a"]},
                     {"id": 3, "skills": ["z"]}],
        "min_score": 0.5, "limit": 1,
    }
    body = client.post("/ai/rank/students", json=payload).json()
    assert body["total_candidates"] == 3 and body["returned"] == 1
    assert body["ranked"][0]["student_id"] == 1


def test_rank_students_tie_order_is_stable():
    payload = {"internship": {"id": 1, "title": "t", "required_skills": ["a"]},
               "students": [{"id": 9, "skills": ["a"]}, {"id": 3, "skills": ["a"]},
                            {"id": 5, "skills": ["a"]}]}
    first = [s["student_id"] for s in client.post("/ai/rank/students", json=payload).json()["ranked"]]
    second = [s["student_id"] for s in client.post("/ai/rank/students", json=payload).json()["ranked"]]
    assert first == second == [3, 5, 9]


def test_rank_students_rejects_oversized_candidate_list():
    from app.config import settings
    many = [{"id": i, "skills": []} for i in range(settings.MAX_STUDENTS + 1)]
    r = client.post("/ai/rank/students", json={
        "internship": {"id": 1, "title": "t", "required_skills": []}, "students": many})
    assert r.status_code == 422


def test_scoring_measures_job_coverage_not_student_breadth():
    """A student listing 100 skills must not outrank an exact fit."""
    body = client.post("/ai/rank/students", json={
        "internship": {"id": 1, "title": "t", "required_skills": ["a", "b"]},
        "students": [{"id": 1, "skills": ["a", "b"]},
                     {"id": 2, "skills": ["a"] + [f"x{i}" for i in range(98)]}],
    }).json()
    assert body["ranked"][0]["student_id"] == 1


# --- dev UI ---

def test_ui_is_served_when_enabled():
    r = client.get("/ui")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_ui_can_be_disabled(monkeypatch):
    """Must be switchable off for anything externally reachable."""
    monkeypatch.setattr("app.main.settings.ENABLE_UI", False)
    assert client.get("/ui").status_code == 404


# --- model output vs input contradictions ---

def test_missing_skills_never_repeats_a_skill_the_cv_has(monkeypatch):
    async def contradictory(prompt, mock_response):
        return {"score": 40, "strengths": ["ok"], "weaknesses": ["Projects lack detail."],
                "missing_skills": ["C", "Kubernetes"], "suggestions": ["x"]}
    monkeypatch.setattr("app.main.generate_json", contradictory)
    r = client.post("/ai/cv/analyze", json={"cv": {"skills": ["C", "Docker"]}})
    assert r.status_code == 200
    assert r.json()["missing_skills"] == ["Kubernetes"]


def test_a_skill_the_cv_has_is_never_a_weakness(monkeypatch):
    async def contradictory(prompt, mock_response):
        return {"score": 40, "strengths": ["ok"], "weaknesses": ["C", "No measurable outcomes."],
                "missing_skills": [], "suggestions": ["x"]}
    monkeypatch.setattr("app.main.generate_json", contradictory)
    r = client.post("/ai/cv/analyze", json={"cv": {"skills": ["C"]}})
    assert r.json()["weaknesses"] == ["No measurable outcomes."]


def test_a_real_sentence_mentioning_a_skill_survives(monkeypatch):
    """Only bare labels are stripped — genuine critique is left alone."""
    async def ok(prompt, mock_response):
        return {"score": 40, "strengths": ["ok"],
                "weaknesses": ["No evidence of C beyond coursework."],
                "missing_skills": [], "suggestions": ["x"]}
    monkeypatch.setattr("app.main.generate_json", ok)
    r = client.post("/ai/cv/analyze", json={"cv": {"skills": ["C"]}})
    assert len(r.json()["weaknesses"]) == 1


def test_analyze_prompt_defines_fields_and_rubric():
    from app import prompts
    p = prompts.analyze_prompt('{"skills":["C"]}')
    assert "Never return 0" in p and "never a weakness" in p.lower()