"""
API contract for the AI service.

Single source of truth for what the rest of the team's backend can send
to / expect from this service. Share this file (or the table in the
README) with whoever owns profile-cv-service and company-service so
nobody guesses field names later.

Note the size limits: every field here eventually ends up inside an LLM
prompt. Unbounded input means an unbounded prompt, which means a blown
context window and a very slow request that any caller can trigger at
will. Rejecting oversized input at the edge is the cheap fix.
"""

from typing import List
from pydantic import BaseModel, Field, field_validator, model_validator

from .config import settings


# ---------- shared building blocks ----------

class CVData(BaseModel):
    education: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    experience: List[str] = Field(default_factory=list)

    @field_validator("education", "skills", "projects", "experience")
    @classmethod
    def _check_list(cls, v: List[str]) -> List[str]:
        if len(v) > settings.MAX_LIST_ITEMS:
            raise ValueError(f"too many items (max {settings.MAX_LIST_ITEMS})")
        for item in v:
            if len(item) > settings.MAX_ITEM_CHARS:
                raise ValueError(f"item too long (max {settings.MAX_ITEM_CHARS} chars)")
        return v

    @model_validator(mode="after")
    def _check_total_size(self):
        total = sum(
            len(s)
            for group in (self.education, self.skills, self.projects, self.experience)
            for s in group
        )
        if total > settings.MAX_CV_CHARS:
            raise ValueError(f"CV too large: {total} chars (max {settings.MAX_CV_CHARS})")
        return self


def cv_within_limits(education=(), skills=(), projects=(), experience=()) -> CVData:
    """
    Build a CVData for internal scoring from lists that have no size
    limits of their own (IdentifiedStudent, StudentDetail).

    Clipping each entry and each list is not enough. Four lists of
    MAX_LIST_ITEMS entries of MAX_ITEM_CHARS characters is ten times
    MAX_CV_CHARS, and CVData rejects the total, which turned a single large
    candidate into a 500 for a whole ranking request.

    When the total is over budget, the longest entries are shortened to one
    common length and nothing is dropped. Entry counts survive, and the
    rubric weighs them most. With the default limits the common length
    cannot fall below 100 characters (200 entries × 100 = 20 000), well past
    the 40 at which score_cv counts an entry as detailed. A profile that
    already fits comes back unchanged, apart from blank entries, which
    score_cv ignores anyway.
    """
    n, m = settings.MAX_LIST_ITEMS, settings.MAX_ITEM_CHARS
    fields = [
        [str(x)[:m] for x in (values or []) if str(x).strip()][:n]
        for values in (education, skills, projects, experience)
    ]

    lengths = sorted(len(s) for field in fields for s in field)
    if sum(lengths) > settings.MAX_CV_CHARS:
        cap = _common_cap(lengths, settings.MAX_CV_CHARS)
        fields = [[s[:cap] for s in field] for field in fields]

    education, skills, projects, experience = fields
    return CVData(education=education, skills=skills,
                  projects=projects, experience=experience)


def _common_cap(sorted_lengths, budget: int) -> int:
    """
    The largest length L such that every entry cut to at most L fits the
    budget. Short entries keep their full length, and only entries longer
    than L are cut.
    """
    remaining, left = budget, len(sorted_lengths)
    for length in sorted_lengths:
        share = remaining // left
        if length > share:
            return share
        remaining -= length
        left -= 1
    return sorted_lengths[-1] if sorted_lengths else 0


class SkillItem(BaseModel):
    name: str
    category: str  # programming | infrastructure | security | data | soft-skill | other
    confidence: float = Field(ge=0.0, le=1.0)


# ---------- POST /ai/cv/analyze ----------

class AnalyzeRequest(BaseModel):
    cv: CVData


class AnalyzeResponse(BaseModel):
    score: int = Field(ge=0, le=100)
    strengths: List[str]
    weaknesses: List[str]
    missing_skills: List[str]
    suggestions: List[str]


# ---------- POST /ai/cv/improve ----------

class ImproveRequest(BaseModel):
    section: str = Field(max_length=100)
    content: str

    @field_validator("content")
    @classmethod
    def _check_content(cls, v: str) -> str:
        if len(v) > settings.MAX_SECTION_CHARS:
            raise ValueError(f"section too long (max {settings.MAX_SECTION_CHARS} chars)")
        return v


class ImproveResponse(BaseModel):
    original: str
    suggested: str
    explanation: str


# ---------- POST /ai/cv/skills ----------

class SkillsExtractRequest(BaseModel):
    cv: CVData


class SkillsExtractResponse(BaseModel):
    skills: List[SkillItem]


# ---------- POST /ai/recommend ----------

class Internship(BaseModel):
    id: int
    title: str = Field(max_length=300)
    required_skills: List[str] = Field(default_factory=list)


class StudentProfile(BaseModel):
    skills: List[str] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)


class RecommendRequest(BaseModel):
    student: StudentProfile
    internships: List[Internship] = Field(default_factory=list)

    @field_validator("internships")
    @classmethod
    def _check_count(cls, v):
        if len(v) > settings.MAX_INTERNSHIPS:
            raise ValueError(f"too many internships (max {settings.MAX_INTERNSHIPS})")
        return v


class RecommendationItem(BaseModel):
    internship_id: int
    score: float = Field(ge=0.0, le=1.0)
    matched_skills: List[str]
    missing_skills: List[str]


class RecommendResponse(BaseModel):
    recommendations: List[RecommendationItem]
