"""
Company-side ranking.

Deterministic throughout. A recruiter's candidate list must be
reproducible ("why did this change since yesterday?"), explainable
("matched 3 of 5 required skills, 2 of them evidenced in projects"),
and fast enough for a search box. An LLM gives none of those, so it is
used only for optional prose, never for ordering.

Three orderings are available via `rank_by`:

  skills    fraction of required skills LISTED. The default, and what
            this endpoint has always done.
  evidence  fraction also demonstrated in project/experience text.
            Surfaces people who have actually used the tools.
  combined  weighted blend of skills, evidence and profile depth.
            See evidence.py for the weights.

All three numbers are returned regardless of which one sorts, so the
recruiter can see whether a candidate ranks high on claims or on proof.
"""

from typing import List

from .evidence import combined_score, depth_score, evidence_breakdown
from .injection import scan_fields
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
    skill_score = len(matched) / len(required) if required else 0.0

    scores, detail = evidence_breakdown(
        student.skills, student.projects, student.experience,
        internship.required_skills,
    )
    depth = depth_score(student.education, student.skills,
                        student.projects, student.experience)

    return StudentRankItem(
        student_id=student.id,
        score=round(skill_score, 3),
        matched_skills=sorted(matched),
        missing_skills=sorted(missing),
        evidence_score=scores["evidence_score"],
        depth_score=depth,
        combined_score=combined_score(skill_score, scores["evidence_score"], depth),
        claimed_only=detail["claimed_only"],
        demonstrated=detail["demonstrated"],
        # Flag, don't filter. The candidate is still ranked on their real
        # qualifications; a human sees the warning and decides.
        content_warnings=scan_fields(
            student.education, student.skills, student.projects, student.experience
        ),
    )


_SORT_KEY = {
    "skills":   lambda r: (-r.score, -r.evidence_score, r.student_id),
    "evidence": lambda r: (-r.evidence_score, -r.score, r.student_id),
    "combined": lambda r: (-r.combined_score, -r.score, r.student_id),
}


def rank_students(
    internship: Internship,
    students: List[IdentifiedStudent],
    min_score: float = 0.0,
    limit: int | None = None,
    rank_by: str = "skills",
) -> List[StudentRankItem]:
    scored = [score_student(s, internship) for s in students]

    # min_score always filters on the skills coverage, whatever the sort
    # order — it is the hard requirement, and a threshold that moved with
    # rank_by would be impossible to reason about.
    kept = [r for r in scored if r.score >= min_score]

    # Ties break on student_id so paging never drops or repeats anyone.
    kept.sort(key=_SORT_KEY.get(rank_by, _SORT_KEY["skills"]))
    return kept[:limit] if limit else kept