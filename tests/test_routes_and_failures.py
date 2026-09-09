"""Regression tests for the 404 confusion and the Ollama failure paths."""

import pytest
import json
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


# --- job-targeted analysis (step 2) ---

def test_fit_score_is_deterministic_and_matches_coverage():
    payload = {"cv": {"skills": ["Docker", "C"]},
               "internship": {"id": 9, "title": "AI", "required_skills": ["Python", "Docker", "PyTorch"]}}
    a = client.post("/ai/cv/analyze/for-job", json=payload).json()
    b = client.post("/ai/cv/analyze/for-job", json=payload).json()
    assert a["fit_score"] == b["fit_score"] == 33
    assert a["coverage"]["matched_skills"] == ["docker"]
    assert a["coverage"]["missing_skills"] == ["python", "pytorch"]


def test_fit_score_survives_a_model_that_invents_one(monkeypatch):
    """The model is never asked for a score, so it cannot corrupt one."""
    async def liar(prompt, mock_response):
        return {"strengths": [], "gaps": [], "suggestions": [], "fit_score": 100, "score": 100}
    monkeypatch.setattr("app.main.generate_json", liar)
    r = client.post("/ai/cv/analyze/for-job", json={
        "cv": {"skills": []},
        "internship": {"id": 1, "title": "t", "required_skills": ["Python", "Go"]}})
    assert r.json()["fit_score"] == 0


def test_targeted_gaps_never_name_a_skill_the_cv_has(monkeypatch):
    async def contradictory(prompt, mock_response):
        return {"strengths": [], "gaps": ["Docker", "No evidence of deployment work."],
                "suggestions": []}
    monkeypatch.setattr("app.main.generate_json", contradictory)
    r = client.post("/ai/cv/analyze/for-job", json={
        "cv": {"skills": ["Docker"]},
        "internship": {"id": 1, "title": "t", "required_skills": ["Docker"]}})
    assert r.json()["gaps"] == ["No evidence of deployment work."]


def test_perfect_and_zero_coverage_bounds():
    perfect = client.post("/ai/cv/analyze/for-job", json={
        "cv": {"skills": ["Python", "Docker"]},
        "internship": {"id": 1, "title": "t", "required_skills": ["Python", "Docker"]}}).json()
    none = client.post("/ai/cv/analyze/for-job", json={
        "cv": {"skills": ["Java"]},
        "internship": {"id": 1, "title": "t", "required_skills": ["Python"]}}).json()
    assert perfect["fit_score"] == 100 and none["fit_score"] == 0


# --- explained ranking (step 5) ---

RANK_PAYLOAD = {
    "internship": {"id": 1, "title": "AI", "required_skills": ["python", "docker"]},
    "students": [{"id": 1, "skills": ["python", "docker"]}, {"id": 2, "skills": ["python"]},
                 {"id": 3, "skills": ["java"]}],
}


def test_no_reasons_unless_requested():
    body = client.post("/ai/rank/students", json=RANK_PAYLOAD).json()
    assert all(r["reason"] is None for r in body["ranked"])
    assert body["explanations_unavailable"] is False


def test_reasons_only_for_the_requested_top_n():
    body = client.post("/ai/rank/students", json={**RANK_PAYLOAD, "explain_top": 2}).json()
    assert body["ranked"][0]["reason"] and body["ranked"][1]["reason"]
    assert body["ranked"][2]["reason"] is None


def test_ranking_survives_a_failed_explanation_call(monkeypatch):
    """Deterministic ranking must not go down with the model."""
    async def boom(prompt, mock_response):
        raise RuntimeError("model exploded")
    monkeypatch.setattr("app.main.generate_json", boom)
    body = client.post("/ai/rank/students", json={**RANK_PAYLOAD, "explain_top": 2}).json()
    assert [r["student_id"] for r in body["ranked"]] == [1, 2, 3]
    assert body["explanations_unavailable"] is True
    assert all(r["reason"] is None for r in body["ranked"])


def test_explanations_are_one_batched_call_not_one_per_candidate(monkeypatch):
    calls = []
    async def counting(prompt, mock_response):
        calls.append(prompt)
        return mock_response
    monkeypatch.setattr("app.main.generate_json", counting)
    client.post("/ai/rank/students", json={**RANK_PAYLOAD, "explain_top": 3})
    assert len(calls) == 1, f"expected 1 batched call, got {len(calls)}"


# --- environment detection (scripts/setup_env.py) ---

def _choose(*args):
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "setup_env", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "setup_env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.choose(*args)


def test_no_ollama_falls_back_to_mock_mode():
    mock, _, _ = _choose(False, 0, False)
    assert mock is True


def test_cpu_with_ollama_uses_a_small_model():
    mock, model, _ = _choose(False, 0, True)
    assert mock is False and "3b" in model


def test_big_gpu_gets_the_7b_model():
    mock, model, _ = _choose(True, 24576, True)
    assert mock is False and "7b" in model


def test_tiny_gpu_does_not_get_a_model_that_wont_fit():
    _, model, _ = _choose(True, 4096, True)
    assert "7b" not in model


def test_real_env_var_beats_dotenv_file():
    """docker-compose environment: must override a local .env."""
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "app" / "config.py").read_text()
    assert "setdefault" in src, "config must not clobber real env vars"


# --- model selection ---

def test_models_endpoint_reports_active_and_mock_state():
    d = client.get("/ai/models").json()
    assert d["active"] and d["mock_mode"] is True
    assert d["available"] == []          # nothing to list without Ollama
    assert d["overridden"] is False


def test_switching_is_refused_in_mock_mode():
    r = client.post("/ai/models/active", json={"model": "qwen2.5:7b"})
    assert r.status_code == 409
    assert "MOCK_MODE" in r.json()["detail"]


def test_switching_rejects_a_model_that_is_not_pulled(monkeypatch):
    monkeypatch.setattr("app.main.settings.MOCK_MODE", False)
    async def only_llama():
        return ["llama3.2:latest"]
    monkeypatch.setattr("app.main.list_models", only_llama)
    r = client.post("/ai/models/active", json={"model": "qwen2.5:7b"})
    assert r.status_code == 400
    assert "ollama pull qwen2.5:7b" in r.json()["detail"]


def test_switching_to_a_pulled_model_takes_effect(monkeypatch):
    from app.runtime import reset_active_model, active_model
    monkeypatch.setattr("app.main.settings.MOCK_MODE", False)
    async def available():
        return ["llama3.2:latest", "qwen2.5:7b"]
    monkeypatch.setattr("app.main.list_models", available)
    try:
        r = client.post("/ai/models/active", json={"model": "qwen2.5:7b"})
        assert r.status_code == 200
        assert r.json()["overridden"] is True
        assert active_model() == "qwen2.5:7b"      # the client will use this
    finally:
        reset_active_model()


def test_override_is_never_written_to_disk():
    """Restart must fall back to .env — one source of truth when deployed."""
    import ast, pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "app" / "runtime.py").read_text()
    # Inspect the parsed code, not the text: a docstring mentioning
    # "write" is not a write.
    calls = [
        n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
        for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
    ]
    assert not ({"open", "write", "write_text", "dump"} & set(calls)), calls


def test_switch_endpoint_is_gone_when_ui_disabled(monkeypatch):
    monkeypatch.setattr("app.main.settings.ENABLE_UI", False)
    assert client.post("/ai/models/active", json={"model": "x"}).status_code == 404


def test_ui_shows_a_model_selector():
    html = client.get("/ui").text
    assert 'id="model"' in html and "/ai/models/active" in html


# --- company bench ---

def test_company_bench_is_served():
    r = client.get("/ui/company")
    assert r.status_code == 200 and "company bench" in r.text


def test_demo_candidate_pool_is_valid_and_rankable():
    """
    Whatever is actually in mock_data/cvs must satisfy the real API
    contract, not just parse. No hardcoded count — this reads the real
    folder, so it must not assume how many files are in it.
    """
    pool = client.get("/ui/company/candidates.json").json()["candidates"]
    if not pool:
        pytest.skip("mock_data/cvs is empty in this environment")
    assert pool == sorted(pool, key=lambda c: c["id"])
    r = client.post("/ai/rank/students", json={
        "internship": {"id": 1, "title": "AI Engineering Intern",
                       "required_skills": ["Python", "PyTorch", "Docker", "Linux"]},
        "students": pool,
    })
    assert r.status_code == 200, r.text
    ranked = r.json()["ranked"]
    assert len(ranked) == len(pool)
    # Ordering must be by coverage, best first.
    assert ranked[0]["score"] >= ranked[-1]["score"]


def test_every_demo_candidate_works_with_the_targeted_endpoint():
    """The drill-down must not 422 on any shipped candidate."""
    pool = client.get("/ui/company/candidates.json").json()["candidates"]
    job = {"id": 1, "title": "AI Engineering Intern", "required_skills": ["Python", "Docker"]}
    for c in pool:
        cv = {k: c.get(k, []) for k in ("education", "skills", "projects", "experience")}
        r = client.post("/ai/cv/analyze/for-job", json={"cv": cv, "internship": job})
        assert r.status_code == 200, f"candidate {c['id']}: {r.text}"


def test_both_benches_disappear_when_ui_disabled(monkeypatch):
    monkeypatch.setattr("app.main.settings.ENABLE_UI", False)
    for path in ("/ui", "/ui/company", "/ui/company/candidates.json"):
        assert client.get(path).status_code == 404, path


def test_benches_link_to_each_other():
    assert '/ui/company' in client.get("/ui").text
    assert 'href="/ui"' in client.get("/ui/company").text




# --- limit vs explain_top are different knobs ---

_JOB = {"id": 1, "title": "AI", "required_skills": ["python", "docker"]}
_STUDENTS = [{"id": 1, "skills": ["python", "docker"]}, {"id": 2, "skills": ["python"]},
             {"id": 3, "skills": ["docker"]}, {"id": 4, "skills": ["java"]}]


def test_explain_top_does_not_shorten_the_list():
    """The bug this guards: asking for 3 reasons returned all 4 candidates,
    which read as 'I said 3 and got 4'. explain_top annotates, limit truncates."""
    d = client.post("/ai/rank/students", json={
        "internship": _JOB, "students": _STUDENTS, "explain_top": 3}).json()
    assert d["returned"] == 4
    assert sum(1 for r in d["ranked"] if r["reason"]) == 3


def test_limit_shortens_the_list():
    d = client.post("/ai/rank/students", json={
        "internship": _JOB, "students": _STUDENTS, "limit": 3}).json()
    assert d["returned"] == 3
    assert d["total_candidates"] == 4      # total still reports the full pool


def test_limit_and_explain_top_compose():
    d = client.post("/ai/rank/students", json={
        "internship": _JOB, "students": _STUDENTS, "limit": 2, "explain_top": 1}).json()
    assert d["returned"] == 2
    assert sum(1 for r in d["ranked"] if r["reason"]) == 1


def test_min_score_filters_before_limit_applies():
    d = client.post("/ai/rank/students", json={
        "internship": _JOB, "students": _STUDENTS, "min_score": 0.5, "limit": 10}).json()
    assert all(r["score"] >= 0.5 for r in d["ranked"])
    assert d["returned"] == 3          # the java-only candidate scores 0


def test_company_bench_exposes_both_controls_distinctly():
    html = client.get("/ui/company").text
    assert 'id="limit"' in html and 'id="explain"' in html
    assert "Show top" in html and "Write reasons for" in html

def test_configuration_is_clean():
    import pathlib
    from app.observability import audit_config
    problems = audit_config(pathlib.Path(__file__).resolve().parents[1] / "app")
    assert not problems, "\n".join(problems)