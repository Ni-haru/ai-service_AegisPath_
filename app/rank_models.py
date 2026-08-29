"""
Company-side ranking contract.

Kept in its own module so it can be merged into models.py later without
a conflict — the shapes here are additive, nothing in the existing
contract changes.

The asymmetry is deliberate:
  /ai/recommend     student-side — one student, many internships
  /ai/rank/students company-side — one internship, many students

Same overlap maths, opposite direction. A recruiter searching for
candidates and a student browsing jobs are two different queries.
"""

from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from .config import settings
from .models import Internship, StudentProfile

# Bump when a response shape changes in a way consumers must react to.
# Stored JSON without a version is unreadable a year later.
SCHEMA_VERSION = "1.0"


class IdentifiedStudent(StudentProfile):
    """StudentProfile carries no id — ranking needs one to point back at."""
    id: int


class StudentRankItem(BaseModel):
    student_id: int
    score: float = Field(ge=0.0, le=1.0)
    matched_skills: List[str]
    missing_skills: List[str]
    # Filled only for the top `explain_top` candidates, and only when the
    # model call succeeds. None is a normal value, not an error.
    reason: Optional[str] = None


class RankStudentsRequest(BaseModel):
    internship: Internship
    students: List[IdentifiedStudent] = Field(default_factory=list)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    limit: Optional[int] = Field(default=None, ge=1)
    # Ask the model for a one-line justification for the top N only.
    # Capped low on purpose: this is the one part of ranking that costs
    # a model call, and a recruiter reads the first few results.
    explain_top: int = Field(default=0, ge=0, le=10)

    @field_validator("students")
    @classmethod
    def _check_count(cls, v):
        if len(v) > settings.MAX_STUDENTS:
            raise ValueError(f"too many students (max {settings.MAX_STUDENTS})")
        return v


class RankStudentsResponse(BaseModel):
    # True when explanations were requested but the model call failed.
    # Ranking still succeeded — the caller should know the difference.
    explanations_unavailable: bool = False
    # Provenance travels with the payload. Whoever stores this JSON can
    # tell what produced it and when, without a separate lookup.
    schema_version: str = SCHEMA_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    internship_id: int
    total_candidates: int
    returned: int
    ranked: List[StudentRankItem]