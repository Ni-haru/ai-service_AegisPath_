"""
Profiles bigger than CVData allows.

IdentifiedStudent (/ai/rank/students) and StudentDetail have no size
limits, but the CV rubric scores a CVData, which caps the total at
MAX_CV_CHARS. Clipping each entry and each list used to be the only
guard, and four full lists are ten times that cap. One candidate with
25 projects of 1000 characters made the whole ranking request a 500.

cv_within_limits() fits any profile into CVData by shortening the
longest entries to a common length. These tests pin three properties:
the result always validates, profiles that already fit are untouched,
and what the rubric weighs (entry counts, "detailed" entries) survives.
"""

from fastapi.testclient import TestClient

from app.config import settings
from app.entities import ProjectEntry, StudentDetail
from app.evidence import depth_score
from app.fixtures import load_candidates
from app.main import app
from app.models import CVData, cv_within_limits
from app.scoring import score_cv

client = TestClient(app)

FIELDS = ("education", "skills", "projects", "experience")


def _total(cv: CVData) -> int:
    return sum(len(s) for f in FIELDS for s in getattr(cv, f))


# ------------------------------------------------- the reproduced bug

def test_one_large_candidate_does_not_fail_the_whole_ranking():
    big = {"id": 1, "skills": ["python"], "projects": ["x" * 1000] * 25}
    normal = {"id": 2, "skills": ["python"], "projects": ["Built a Python API"]}
    r = client.post("/ai/rank/students", json={
        "internship": {"id": 1, "title": "t", "required_skills": ["python"]},
        "students": [big, normal]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["returned"] == 2
    assert all(0.0 <= c["depth_score"] <= 1.0 for c in body["ranked"])


def test_large_structured_profile_flattens_without_error():
    student = StudentDetail(skills=["Python"], projects_detail=[
        ProjectEntry(name=f"project {i}", description="y" * 3000) for i in range(50)])
    cv = student.flatten()
    assert len(cv.projects) == 50
    assert _total(cv) <= settings.MAX_CV_CHARS


# ---------------------------------------------- the helper's properties

def test_the_worst_case_input_always_fits():
    n, m = settings.MAX_LIST_ITEMS + 10, settings.MAX_ITEM_CHARS + 500
    huge = ["z" * m] * n
    cv = cv_within_limits(huge, huge, huge, huge)       # would raise if it did not fit
    assert _total(cv) <= settings.MAX_CV_CHARS
    assert all(len(getattr(cv, f)) == settings.MAX_LIST_ITEMS for f in FIELDS)


def test_profiles_that_already_fit_are_unchanged():
    """No realistic profile may score differently because of this."""
    candidates = load_candidates()
    assert candidates, "fixture pool is empty"
    for c in candidates:
        fields = {f: c[f] for f in FIELDS}
        assert cv_within_limits(**fields) == CVData(**fields), c["file"]
        expected, _ = score_cv(CVData(**fields))
        assert depth_score(**fields) == round(expected / 100, 3), c["file"]


def test_only_the_longest_entries_are_shortened():
    cv = cv_within_limits(
        education=["BSc Computer Science"],
        skills=["Python", "Docker"],
        projects=["p" * 1000] * 30,
        experience=["Teaching assistant for intro ML course"],
    )
    assert cv.education == ["BSc Computer Science"]
    assert cv.skills == ["Python", "Docker"]
    assert cv.experience == ["Teaching assistant for intro ML course"]
    assert len(cv.projects) == 30
    assert len({len(p) for p in cv.projects}) == 1         # one common length
    assert _total(cv) <= settings.MAX_CV_CHARS


def test_shortened_entries_still_count_as_detailed():
    """Counts and detail survive, so a large profile is not scored as a thin one."""
    _, breakdown = score_cv(cv_within_limits(projects=["Built and shipped " + "q" * 980] * 25))
    assert breakdown["projects"] == 30                     # 5+ entries, all detailed


def test_blank_entries_do_not_take_a_slot():
    cv = cv_within_limits(skills=["", "  ", "Python"])
    assert cv.skills == ["Python"]
