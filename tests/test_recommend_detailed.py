"""
POST /ai/recommend/detailed, through HTTP.

test_fit.py covers fit_breakdown() as a function. These tests cover the
part that was broken: the endpoint's request contract. It used to accept
the plain Internship/StudentProfile, so Pydantic dropped every enriched
field and only required_skills was ever scored, while calling the
function directly with the same data used all six signals.
"""

from fastapi.testclient import TestClient

from app.config import settings
from app.entities import InternshipDetail, StudentDetail
from app.fit import fit_breakdown
from app.main import app

client = TestClient(app)

STUDENT = {
    "skills": ["Python", "Docker"],
    "education": ["MSc Computer Science"],
    "languages": ["English", "French"],
    "preferred_locations": ["Rabat"],
    "experience_level": "student",
}

RICH = {
    "id": 1, "title": "ML Intern",
    "required_skills": ["Python", "PyTorch"],
    "preferred_skills": ["Docker"],
    "education": ["Computer Science"],
    "languages": ["English"],
    "location": "Rabat",
    "experience_level": "intern",
}

PLAIN = {"id": 2, "title": "Backend Intern", "required_skills": ["Python", "Go"]}


def _detailed(student, internships):
    r = client.post("/ai/recommend/detailed",
                    json={"student": student, "internships": internships})
    assert r.status_code == 200, r.text
    return r.json()


def _by_id(body):
    return {item["internship_id"]: item for item in body["recommendations"]}


def test_enriched_fields_reach_the_scorer():
    item = _by_id(_detailed(STUDENT, [RICH]))[1]
    assert {c["name"] for c in item["components"]} == {
        "required_skills", "preferred_skills", "education",
        "experience_level", "languages", "location",
    }
    assert item["matched_preferred"] == ["docker"]


def test_endpoint_score_equals_the_scorer_called_directly():
    """The reproduced bug: 0.5 through HTTP, 0.7 from fit_breakdown()."""
    direct = fit_breakdown(StudentDetail(**STUDENT), InternshipDetail(**RICH))
    assert _by_id(_detailed(STUDENT, [RICH]))[1]["score"] == direct.score == 0.7


def test_plain_payload_scores_exactly_like_recommend():
    """Old callers are unaffected: a /ai/recommend payload gives the same numbers."""
    student = {"skills": ["Python", "Docker"], "education": [], "projects": []}
    internships = [PLAIN, {"id": 3, "title": "DevOps", "required_skills": ["Docker"]}]

    detailed = _detailed(student, internships)["recommendations"]
    basic = client.post("/ai/recommend", json={
        "student": student, "internships": internships}).json()["recommendations"]

    assert [(d["internship_id"], d["score"]) for d in detailed] == \
           [(b["internship_id"], b["score"]) for b in basic]


def test_structured_education_counts_when_plain_education_is_absent():
    student = {
        "skills": ["Python"],
        "education_detail": [{"degree": "MSc", "field": "Computer Science",
                              "institution": "USMS"}],
    }
    job = {"id": 5, "title": "t", "required_skills": ["Python"],
           "education": ["Computer Science"]}
    components = {c["name"]: c for c in _by_id(_detailed(student, [job]))[5]["components"]}
    assert components["education"]["score"] == 1.0


def test_weights_in_effect_describe_the_top_result():
    body = _detailed(STUDENT, [PLAIN, RICH])
    top = body["recommendations"][0]
    assert top["internship_id"] == 1           # the rich offer ranks first
    assert body["weights_in_effect"] == {
        c["name"]: round(c["weight"], 3) for c in top["components"]}


def test_no_offers_returns_empty_weights():
    body = _detailed(STUDENT, [])
    assert body["recommendations"] == [] and body["weights_in_effect"] == {}


def test_the_internship_cap_is_still_enforced():
    too_many = [{"id": i, "title": "t", "required_skills": ["x"]}
                for i in range(settings.MAX_INTERNSHIPS + 1)]
    r = client.post("/ai/recommend/detailed",
                    json={"student": STUDENT, "internships": too_many})
    assert r.status_code == 422


def test_enriched_fields_are_validated_not_ignored():
    """
    experience_level is a closed vocabulary. An unknown value is now a
    422 rather than silently dropped, like every other contract here.
    """
    r = client.post("/ai/recommend/detailed", json={
        "student": STUDENT, "internships": [{**RICH, "experience_level": "wizard"}]})
    assert r.status_code == 422
