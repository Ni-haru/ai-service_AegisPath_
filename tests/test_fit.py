"""
Fit scoring and enriched data model.

The load-bearing test is the first one: the new scorer must reproduce
the old one exactly on old data. Without that, this is a rewrite with a
migration, not an upgrade.
"""

import pytest

from app.entities import (
    Company, InternshipDetail, StudentDetail,
    EducationEntry, ProjectEntry, ExperienceEntry,
)
from app.fit import WEIGHTS, fit_breakdown, explain, weights_in_effect
from app.matching import score_match
from app.models import Internship, StudentProfile


# ---------------- backwards compatibility ----------------

@pytest.mark.parametrize("skills,required", [
    (["Python", "Docker", "FastAPI"], ["Python", "PyTorch", "Docker"]),
    (["Python"], ["Python"]),
    (["Java"], ["Python", "Docker"]),
    ([], ["Python"]),
    (["Python", "Docker"], []),
])
def test_new_scorer_reproduces_the_old_one_on_old_data(skills, required):
    """
    With only required_skills present it is the only applicable
    component, so its weight renormalises to 1.0 and the result is the
    plain coverage fraction the MVP returned. This is what makes the
    upgrade safe.
    """
    student = StudentProfile(skills=skills)
    job = Internship(id=1, title="X", required_skills=required)

    old = score_match(student, job)
    new = fit_breakdown(student, job)

    assert new.score == old.score
    assert new.matched_skills == old.matched_skills
    assert new.missing_skills == old.missing_skills


def test_scoring_is_still_case_and_whitespace_insensitive():
    student = StudentProfile(skills=["  python ", "DOCKER"])
    job = Internship(id=1, title="X", required_skills=["Python", "docker"])
    assert fit_breakdown(student, job).score == 1.0


def test_internship_with_no_requirements_scores_zero_not_a_crash():
    b = fit_breakdown(StudentProfile(skills=["Python"]),
                      Internship(id=1, title="Vague", required_skills=[]))
    assert b.score == 0.0
    assert b.components == []


def test_detailed_internship_is_accepted_by_the_old_contract():
    """
    InternshipDetail subclasses Internship, so anything typed against
    the old model takes a rich payload unchanged.
    """
    job = InternshipDetail(id=1, title="AI Intern", required_skills=["Python"],
                           preferred_skills=["Docker"], location="Rabat")
    assert isinstance(job, Internship)
    assert score_match(StudentProfile(skills=["Python"]), job).score == 1.0


# ---------------- missing data is not a penalty ----------------

def test_a_component_the_job_does_not_specify_is_dropped():
    student = StudentDetail(skills=["Python"], languages=["English"])
    job = InternshipDetail(id=1, title="X", required_skills=["Python"])
    b = fit_breakdown(student, job)
    assert [c.name for c in b.components] == ["required_skills"]
    assert b.score == 1.0


def test_a_component_the_student_left_blank_is_dropped_not_scored_zero():
    """
    The classic bug: a job requires English, the student never filled in
    languages, and a detailed profile ranks below a sparse one for
    answering more questions.
    """
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           languages=["English"])
    silent = fit_breakdown(StudentDetail(skills=["Python"]), job)
    assert "languages" not in [c.name for c in silent.components]
    assert silent.score == 1.0


def test_answering_more_questions_never_lowers_the_score():
    job = InternshipDetail(id=1, title="X", required_skills=["Python", "Docker"],
                           preferred_skills=["FastAPI"], languages=["English"],
                           education=["Computer Science"])
    sparse = StudentDetail(skills=["Python", "Docker"])
    full = StudentDetail(skills=["Python", "Docker"], languages=["English"],
                         education=["MSc Computer Science, USMS"])
    assert fit_breakdown(full, job).score >= fit_breakdown(sparse, job).score


def test_weights_renormalise_to_one():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           preferred_skills=["Docker"], languages=["English"])
    student = StudentDetail(skills=["Python"], languages=["English"])
    b = fit_breakdown(student, job)
    assert sum(c.weight for c in b.components) == pytest.approx(1.0)


def test_required_skills_stay_the_dominant_signal():
    job = InternshipDetail(id=1, title="X", required_skills=["Python", "Docker"],
                           preferred_skills=["FastAPI"], languages=["English"],
                           education=["Computer Science"], experience_level="junior",
                           location="Rabat", remote=False)
    student = StudentDetail(skills=[], languages=["English"],
                            education=["BSc Computer Science"],
                            experience_level="junior", preferred_locations=["Rabat"])
    # Everything matches except the actual job requirements.
    assert fit_breakdown(student, job).score < 0.6


# ---------------- individual components ----------------

def test_preferred_skills_lift_a_score_without_deciding_it():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           preferred_skills=["Docker", "FastAPI"])
    bare = fit_breakdown(StudentDetail(skills=["Python"]), job)
    plus = fit_breakdown(StudentDetail(skills=["Python", "Docker", "FastAPI"]), job)
    assert plus.score > bare.score
    assert plus.matched_preferred == ["docker", "fastapi"]


def test_education_matches_on_substring():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           education=["Computer Science"])
    student = StudentDetail(skills=["Python"],
                            education=["MSc Computer Science, USMS Béni Mellal"])
    edu = [c for c in fit_breakdown(student, job).components if c.name == "education"]
    assert edu and edu[0].score == 1.0


def test_one_level_below_is_a_stretch_not_a_rejection():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           experience_level="junior")
    student = StudentDetail(skills=["Python"], experience_level="intern")
    level = [c for c in fit_breakdown(student, job).components
             if c.name == "experience_level"]
    assert level and level[0].score == 0.5


def test_two_levels_below_scores_zero_on_that_signal():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           experience_level="mid")
    student = StudentDetail(skills=["Python"], experience_level="student")
    level = [c for c in fit_breakdown(student, job).components
             if c.name == "experience_level"]
    assert level and level[0].score == 0.0


def test_remote_removes_location_as_a_signal_entirely():
    """
    Remote is 1.0 for everyone, so keeping it would only dilute the
    signals that actually separate candidates.
    """
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           location="Paris", remote=True)
    student = StudentDetail(skills=["Python"], preferred_locations=["Rabat"])
    assert "location" not in [c.name for c in fit_breakdown(student, job).components]


def test_onsite_location_counts_when_both_sides_stated_one():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           location="Rabat", remote=False)
    near = StudentDetail(skills=["Python"], preferred_locations=["Rabat", "Casablanca"])
    far = StudentDetail(skills=["Python"], preferred_locations=["Tanger"])
    assert fit_breakdown(near, job).score > fit_breakdown(far, job).score


# ---------------- explanation ----------------

def test_reason_names_the_missing_skills():
    job = InternshipDetail(id=1, title="X",
                           required_skills=["Python", "Docker", "Kubernetes"])
    reason = explain(fit_breakdown(StudentDetail(skills=["Python"]), job))
    assert "1 of 3" in reason
    assert "kubernetes" in reason.lower()


def test_reason_truncates_a_long_missing_list():
    job = InternshipDetail(id=1, title="X",
                           required_skills=[f"skill{i}" for i in range(10)])
    reason = explain(fit_breakdown(StudentDetail(skills=[]), job))
    assert "more" in reason
    assert len(reason) < 300


def test_reason_is_deterministic_and_needs_no_model():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"])
    student = StudentDetail(skills=["Python"])
    a = explain(fit_breakdown(student, job))
    b = explain(fit_breakdown(student, job))
    assert a == b and a


def test_empty_comparison_explains_itself():
    b = fit_breakdown(StudentDetail(), InternshipDetail(id=1, title="X"))
    assert "Not enough information" in explain(b)


def test_weights_in_effect_reports_what_decided_the_score():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           preferred_skills=["Docker"])
    w = weights_in_effect(fit_breakdown(StudentDetail(skills=["Python"]), job))
    assert set(w) == {"required_skills", "preferred_skills"}
    assert sum(w.values()) == pytest.approx(1.0, abs=0.01)


def test_weight_table_covers_every_component_name():
    job = InternshipDetail(id=1, title="X", required_skills=["Python"],
                           preferred_skills=["Docker"], education=["CS"],
                           experience_level="junior", languages=["English"],
                           location="Rabat", remote=False)
    student = StudentDetail(skills=["Python"], education=["CS"],
                            experience_level="junior", languages=["English"],
                            preferred_locations=["Rabat"])
    names = {c.name for c in fit_breakdown(student, job).components}
    assert names <= set(WEIGHTS)
    assert names == set(WEIGHTS)      # all six reachable


# ---------------- entities ----------------

def test_flatten_prefers_structured_entries_over_string_lists():
    student = StudentDetail(
        skills=["Python"],
        projects=["old flat entry"],
        projects_detail=[ProjectEntry(name="StegoScan",
                                      description="CNN steganography detector",
                                      technologies=["PyTorch"])],
    )
    cv = student.flatten()
    assert any("StegoScan" in p for p in cv.projects)
    assert "old flat entry" not in cv.projects


def test_flatten_falls_back_to_string_lists_when_no_structured_data():
    student = StudentDetail(skills=["Python"], projects=["only flat"])
    assert student.flatten().projects == ["only flat"]


def test_flatten_truncates_to_cvdata_limits():
    """
    StudentDetail has no size cap and CVData does. Without clipping,
    a large profile raises ValidationError *inside* scoring and turns a
    valid request into a 500.
    """
    from app.config import settings

    student = StudentDetail(skills=[f"s{i}" for i in range(settings.MAX_LIST_ITEMS + 40)])
    cv = student.flatten()
    assert len(cv.skills) <= settings.MAX_LIST_ITEMS


def test_education_entry_flattens_to_readable_text():
    entry = EducationEntry(degree="MSc", field="Artificial Intelligence",
                           institution="USMS")
    assert entry.as_text() == "MSc Artificial Intelligence USMS"


def test_experience_entry_flattens_to_readable_text():
    entry = ExperienceEntry(title="Backend Intern", company="Example",
                            description="Built REST APIs.")
    assert entry.as_text() == "Backend Intern at Example: Built REST APIs."


def test_student_detail_is_accepted_wherever_student_profile_is():
    assert isinstance(StudentDetail(skills=["Python"]), StudentProfile)


def test_oversized_tag_lists_are_rejected():
    with pytest.raises(Exception):
        InternshipDetail(id=1, title="X", preferred_skills=["x"] * 100)
    with pytest.raises(Exception):
        Company(id=1, name="X", technologies=["x"] * 100)


def test_enum_fields_reject_free_text():
    with pytest.raises(Exception):
        InternshipDetail(id=1, title="X", experience_level="expert")
    with pytest.raises(Exception):
        Company(id=1, name="X", size="a few people")