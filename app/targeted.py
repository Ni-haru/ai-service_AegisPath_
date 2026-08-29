"""
Job-targeted CV analysis.

Split by failure mode, which is the whole point of this module:

  coverage / fit_score   pure set overlap, no model. Reproducible,
                         explainable ("3 of 5 required skills"), and
                         impossible to hallucinate.
  strengths/gaps/…       LLM, but written against THIS job rather than
                         in the abstract.

The number a student sees is never invented by a model. Two runs of the
same CV against the same internship always produce the same fit_score —
which matters, because a score that moves on refresh is indefensible.

Kept out of models.py so the existing contract is untouched; merge it in
later if you want one file.
"""

from datetime import datetime, timezone
from typing import List

from pydantic import BaseModel, Field

from .models import CVData, Internship

SCHEMA_VERSION = "1.0"


def _norm(s: str) -> str:
    return s.strip().lower()


class SkillCoverage(BaseModel):
    """Deterministic half of the answer."""
    required_count: int
    matched_count: int
    ratio: float = Field(ge=0.0, le=1.0)
    matched_skills: List[str]
    missing_skills: List[str]


class TargetedAnalyzeRequest(BaseModel):
    cv: CVData
    internship: Internship


class TargetedAnalyzeResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    internship_id: int
    internship_title: str
    # Derived from coverage, NOT from the model.
    fit_score: int = Field(ge=0, le=100)
    coverage: SkillCoverage
    strengths: List[str]
    gaps: List[str]
    suggestions: List[str]


def compute_coverage(cv: CVData, internship: Internship) -> SkillCoverage:
    required = {_norm(s) for s in internship.required_skills}
    have = {_norm(s) for s in cv.skills}
    matched = required & have
    return SkillCoverage(
        required_count=len(required),
        matched_count=len(matched),
        # Coverage of the JOB's requirements, not of the student's skill
        # list — otherwise listing 100 skills inflates every score.
        ratio=round(len(matched) / len(required), 3) if required else 0.0,
        matched_skills=sorted(matched),
        missing_skills=sorted(required - have),
    )


def fit_score(coverage: SkillCoverage) -> int:
    return int(round(coverage.ratio * 100))


def sanitize_targeted(data: dict, cv: CVData) -> dict:
    """
    Same contradiction guard as the generic analyze path: a skill the
    candidate already has can never be a gap.
    """
    if not isinstance(data, dict):
        return data
    have = {_norm(s) for s in cv.skills}
    gaps = data.get("gaps")
    if isinstance(gaps, list) and have:
        data = dict(data)
        data["gaps"] = [
            g for g in gaps
            if not (isinstance(g, str) and _norm(g) in have and len(g.split()) <= 3)
        ]
    return data