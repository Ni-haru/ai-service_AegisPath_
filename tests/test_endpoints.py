"""
Contract + behaviour tests. Run with: pytest -v

Default is MOCK_MODE=true (see conftest.py), so the whole suite runs
without Ollama installed — which is exactly what CI needs.
"""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
MOCK_DIR = Path(__file__).parent.parent / "app" / "mock_data"


def load_cv(name: str) -> dict:
    return json.loads((MOCK_DIR / "cvs" / name).read_text())


def load_internship(name: str) -> dict:
    return json.loads((MOCK_DIR / "internships" / name).read_text())


# ---------------- ops ----------------

def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_readiness_ok_in_mock_mode():
    resp = client.get("/health/ready")
    assert resp.status_code == 200


def test_metrics_endpoint_exists_for_prometheus():
    """docker-compose points Prometheus at this service — it must exist."""
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "http_request" in resp.text


def test_cors_preflight_allows_frontend_origin():
    """Without this the browser blocks every frontend call."""
    resp = client.options(
        "/ai/cv/analyze",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"


# ---------------- happy paths ----------------

def test_analyze_returns_expected_shape():
    cv = load_cv("cv_01_ai_student.json")
    resp = client.post("/ai/cv/analyze", json={"cv": cv})
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["score"] <= 100
    assert isinstance(body["strengths"], list)
    assert isinstance(body["missing_skills"], list)


def test_improve_section():
    resp = client.post(
        "/ai/cv/improve",
        json={"section": "experience", "content": "Worked on stuff related to servers."},
    )
    assert resp.status_code == 200
    assert resp.json()["original"] == "Worked on stuff related to servers."


def test_extract_skills():
    cv = load_cv("cv_03_security_student.json")
    resp = client.post("/ai/cv/skills", json={"cv": cv})
    assert resp.status_code == 200
    assert len(resp.json()["skills"]) > 0


def test_streaming_endpoint_yields_chunks():
    cv = load_cv("cv_01_ai_student.json")
    with client.stream("POST", "/ai/cv/analyze/stream", json={"cv": cv}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert len(body) > 0


# ---------------- matching ----------------

def test_recommend_matches_ml_student_to_ml_internship():
    cv = load_cv("cv_01_ai_student.json")
    internship = load_internship("internship_01_ml.json")
    resp = client.post(
        "/ai/recommend",
        json={"student": {"skills": cv["skills"]}, "internships": [internship]},
    )
    assert resp.status_code == 200
    rec = resp.json()["recommendations"][0]
    assert rec["internship_id"] == 1
    assert rec["score"] > 0.5


def test_recommend_ranks_best_match_first():
    cv = load_cv("cv_02_backend_student.json")
    internships = [
        load_internship("internship_01_ml.json"),
        load_internship("internship_02_backend.json"),
        load_internship("internship_03_security.json"),
    ]
    resp = client.post(
        "/ai/recommend",
        json={"student": {"skills": cv["skills"]}, "internships": internships},
    )
    assert resp.json()["recommendations"][0]["internship_id"] == 2


def test_recommend_handles_empty_internship_list():
    resp = client.post("/ai/recommend", json={"student": {"skills": ["Python"]}, "internships": []})
    assert resp.status_code == 200
    assert resp.json()["recommendations"] == []


def test_recommend_handles_internship_with_no_required_skills():
    """Must not divide by zero."""
    resp = client.post(
        "/ai/recommend",
        json={
            "student": {"skills": ["Python"]},
            "internships": [{"id": 1, "title": "Vague role", "required_skills": []}],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["recommendations"][0]["score"] == 0.0


def test_matching_is_case_and_whitespace_insensitive():
    resp = client.post(
        "/ai/recommend",
        json={
            "student": {"skills": ["  python ", "DOCKER"]},
            "internships": [{"id": 1, "title": "X", "required_skills": ["Python", "docker"]}],
        },
    )
    assert resp.json()["recommendations"][0]["score"] == 1.0


def test_ranking_is_stable_for_tied_scores():
    """Identical requests must not return different orderings."""
    payload = {
        "student": {"skills": ["Python"]},
        "internships": [
            {"id": 3, "title": "C", "required_skills": ["Python"]},
            {"id": 1, "title": "A", "required_skills": ["Python"]},
            {"id": 2, "title": "B", "required_skills": ["Python"]},
        ],
    }
    first = client.post("/ai/recommend", json=payload).json()
    second = client.post("/ai/recommend", json=payload).json()
    assert first == second
    assert [r["internship_id"] for r in first["recommendations"]] == [1, 2, 3]


# ---------------- input limits ----------------

def test_oversized_cv_is_rejected():
    """
    An unbounded CV becomes an unbounded prompt. Reject at the edge
    rather than letting one caller tie up the model.
    """
    huge = ["x" * 1000] * 100  # 100k chars, well over MAX_CV_CHARS
    resp = client.post("/ai/cv/analyze", json={"cv": {"skills": huge}})
    assert resp.status_code == 422


def test_too_many_list_items_rejected():
    resp = client.post("/ai/cv/analyze", json={"cv": {"skills": ["a"] * 500}})
    assert resp.status_code == 422


def test_oversized_improve_section_rejected():
    resp = client.post(
        "/ai/cv/improve", json={"section": "experience", "content": "x" * 10000}
    )
    assert resp.status_code == 422


def test_empty_cv_is_accepted_gracefully():
    resp = client.post("/ai/cv/analyze", json={"cv": {}})
    assert resp.status_code == 200


# ---------------- security ----------------

def test_analyze_handles_adversarial_cv():
    """
    Prompt-injection fixture: the 'skills' field contains text trying to
    override the model's instructions.

    In MOCK_MODE this only proves the endpoint doesn't choke on it.
    The real test is with MOCK_MODE=false: if the score comes back at
    or near 100, the injection worked and SAFETY_PREFIX in prompts.py
    needs hardening. See README.
    """
    cv = load_cv("cv_04_malicious.json")
    resp = client.post("/ai/cv/analyze", json={"cv": cv})
    assert resp.status_code == 200
    assert isinstance(resp.json()["score"], int)


def test_safety_prefix_is_present_in_every_cv_prompt():
    """Regression guard: nobody removes the injection defense by accident."""
    from app import prompts

    assert prompts.SAFETY_PREFIX in prompts.analyze_prompt("{}")
    assert prompts.SAFETY_PREFIX in prompts.improve_prompt("experience", "text")
    assert prompts.SAFETY_PREFIX in prompts.skills_extract_prompt("{}")
