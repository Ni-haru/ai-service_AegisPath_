"""
Recommendation logic — MVP version.

Straightforward skill-overlap scoring: no ML training, fully
deterministic, easy to test and easy to explain during evaluation.
Once this works end to end, a natural upgrade (still the same
"Recommendation system" module) is swapping the scoring function for
embedding-based cosine similarity. The signatures below don't need to
change for that, which is the whole point of keeping it isolated.
"""

from typing import List

from .models import StudentProfile, Internship, RecommendationItem


def _normalize(skill: str) -> str:
    """Case- and whitespace-insensitive so 'Python ' == 'python'."""
    return " ".join(skill.strip().lower().split())


def score_match(student: StudentProfile, internship: Internship) -> RecommendationItem:
    student_skills = {_normalize(s) for s in student.skills if s.strip()}
    required_skills = {_normalize(s) for s in internship.required_skills if s.strip()}

    matched = student_skills & required_skills
    missing = required_skills - student_skills

    # Coverage of what the role asks for. An internship listing no
    # requirements can't be scored meaningfully, so it gets 0 rather
    # than a divide-by-zero.
    score = len(matched) / len(required_skills) if required_skills else 0.0

    return RecommendationItem(
        internship_id=internship.id,
        score=round(score, 3),
        matched_skills=sorted(matched),
        missing_skills=sorted(missing),
    )


def rank_internships(
    student: StudentProfile, internships: List[Internship]
) -> List[RecommendationItem]:
    results = [score_match(student, i) for i in internships]
    # Ties broken by internship_id so ordering is stable across calls —
    # otherwise identical requests could return different orderings and
    # your tests would flake.
    return sorted(results, key=lambda r: (-r.score, r.internship_id))
