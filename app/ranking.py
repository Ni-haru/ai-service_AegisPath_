"""
Company-side ranking.

Deterministic set overlap, no LLM. Two reasons that matters:
a recruiter's candidate list must be reproducible and explainable
("matched 3 of 5 required skills"), and it must return in milliseconds
for a search box. An LLM gives you neither.
"""

from typing import List

from .models import Internship
from .rank_models import IdentifiedStudent, StudentRankItem


def _normalize(skill: str) -> str:
    return skill.strip().lower()


def score_student(student: IdentifiedStudent, internship: Internship) -> StudentRankItem:
    required = {_normalize(s) for s in internship.required_skills}
    have = {_normalize(s) for s in student.skills}
    matched = have & required
    missing = required - have
    # Coverage of what the job asks for, not of what the student knows —
    # otherwise a student listing 100 skills outranks a perfect fit.
    score = len(matched) / len(required) if required else 0.0
    return StudentRankItem(
        student_id=student.id,
        score=round(score, 3),
        matched_skills=sorted(matched),
        missing_skills=sorted(missing),
    )


def rank_students(
    internship: Internship,
    students: List[IdentifiedStudent],
    min_score: float = 0.0,
    limit: int | None = None,
) -> List[StudentRankItem]:
    scored = [score_student(s, internship) for s in students]
    kept = [r for r in scored if r.score >= min_score]
    # Sort by score, then student_id: ties must not reorder between calls,
    # or paging through results silently drops and repeats candidates.
    kept.sort(key=lambda r: (-r.score, r.student_id))
    return kept[:limit] if limit else kept