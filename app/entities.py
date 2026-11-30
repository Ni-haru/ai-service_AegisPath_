"""
The enriched data model.

Everything here EXTENDS `models.py` rather than replacing it. Every new
field is optional with a default, and every class subclasses the one
the endpoints already accept. Consequences worth being explicit about:

  * A request built against the old shape still validates.
  * A request built against the new shape validates on the old
    endpoints too — Pydantic ignores unknown fields by default, so a
    caller sending `preferred_skills` to something that predates it
    loses the field rather than getting a 422.
  * `fit.py` activates a scoring component only when the data is
    present, so the richer payloads score better without the sparse
    ones scoring worse.

That is the whole migration strategy: nothing is a breaking change, and
the backend can populate fields one at a time as its own schema grows.

The field list is not "everything a job board could store". Each field
earns its place by feeding at least one of: fit scoring, RAG retrieval,
or a filter the UI actually offers. Anything that fails that test —
age, photo, nationality, marital status — is deliberately absent, and
most of it would be a discrimination problem as well as dead weight.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .models import (
    CVData, Internship, RecommendRequest, StudentProfile, cv_within_limits,
)

SCHEMA_VERSION = "2.0"

# Shared vocabulary. Free-text here would mean the same concept arriving
# as "Internship", "internship", "INTERN" and "stage" from three
# different frontends.
ExperienceLevel = Literal["student", "intern", "junior", "mid", "senior"]
EmploymentType = Literal["internship", "apprenticeship", "part-time", "full-time"]
CompanySize = Literal["1-10", "11-50", "50-200", "200-1000", "1000+"]

_MAX_TEXT = 4000       # description fields
_MAX_TAGS = 30         # any tag-like list


def _tags(value: List[str], label: str) -> List[str]:
    if len(value) > _MAX_TAGS:
        raise ValueError(f"too many {label} (max {_MAX_TAGS})")
    for item in value:
        if len(item) > 120:
            raise ValueError(f"{label} entry too long (max 120 chars)")
    return value


# ---------------------------------------------------------------- company

class Company(BaseModel):
    """
    New table, new concept. `Internship` currently has no owner, which
    makes "which companies work with Python?" unanswerable — one of the
    questions RAG is supposed to handle.
    """
    id: int
    name: str = Field(max_length=200)
    description: str = Field(default="", max_length=_MAX_TEXT)
    industry: str = Field(default="", max_length=120)
    location: str = Field(default="", max_length=120)
    size: Optional[CompanySize] = None
    technologies: List[str] = Field(default_factory=list)
    values: List[str] = Field(default_factory=list)
    website: str = Field(default="", max_length=300)

    @field_validator("technologies", "values")
    @classmethod
    def _check_tags(cls, v):
        return _tags(v, "entries")


# -------------------------------------------------------------- internship

class InternshipDetail(Internship):
    """
    `Internship` plus everything fit scoring and RAG can use.

    Inherits id / title / required_skills unchanged, so every existing
    endpoint accepts one of these.
    """
    company_id: Optional[int] = None
    description: str = Field(default="", max_length=_MAX_TEXT)

    preferred_skills: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    # Fields of study, matched as substrings: "Computer Science" hits
    # "MSc Computer Science, USMS".
    education: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)

    experience_level: Optional[ExperienceLevel] = None
    employment_type: EmploymentType = "internship"

    location: str = Field(default="", max_length=120)
    remote: Optional[bool] = None
    duration_months: Optional[int] = Field(default=None, ge=1, le=24)
    # Present or absent, never a number here: a stipend figure invites a
    # ranking signal, and ranking students by what they will be paid is
    # not a feature anyone asked for.
    paid: Optional[bool] = None

    @field_validator("preferred_skills", "responsibilities", "education", "languages")
    @classmethod
    def _check_tags(cls, v):
        return _tags(v, "entries")


# ----------------------------------------------------------------- student

class EducationEntry(BaseModel):
    degree: str = Field(default="", max_length=200)
    institution: str = Field(default="", max_length=200)
    field: str = Field(default="", max_length=200)
    start_year: Optional[int] = Field(default=None, ge=1950, le=2100)
    end_year: Optional[int] = Field(default=None, ge=1950, le=2100)

    def as_text(self) -> str:
        """Flatten to the string form the existing CVData expects."""
        return " ".join(p for p in (self.degree, self.field, self.institution) if p).strip()


class ProjectEntry(BaseModel):
    name: str = Field(default="", max_length=200)
    description: str = Field(default="", max_length=_MAX_TEXT)
    technologies: List[str] = Field(default_factory=list)
    url: str = Field(default="", max_length=300)

    def as_text(self) -> str:
        tech = f" ({', '.join(self.technologies)})" if self.technologies else ""
        return f"{self.name}: {self.description}{tech}".strip(": ").strip()


class ExperienceEntry(BaseModel):
    title: str = Field(default="", max_length=200)
    company: str = Field(default="", max_length=200)
    description: str = Field(default="", max_length=_MAX_TEXT)
    technologies: List[str] = Field(default_factory=list)

    def as_text(self) -> str:
        head = " at ".join(p for p in (self.title, self.company) if p)
        return f"{head}: {self.description}".strip(": ").strip()


class StudentDetail(StudentProfile):
    """
    `StudentProfile` plus the fields fit scoring reads.

    Structured education/projects/experience live in PARALLEL fields
    (`education_detail`, …), not on top of the inherited string lists.
    Two reasons: the inherited lists keep working untouched, and
    `flatten()` can derive them from the structured ones, so a caller
    populates whichever it has and every existing scorer still gets its
    strings.
    """
    id: Optional[int] = None
    experience: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    interests: List[str] = Field(default_factory=list)
    preferred_locations: List[str] = Field(default_factory=list)
    experience_level: ExperienceLevel = "student"
    open_to_remote: Optional[bool] = None

    education_detail: List[EducationEntry] = Field(default_factory=list)
    projects_detail: List[ProjectEntry] = Field(default_factory=list)
    experience_detail: List[ExperienceEntry] = Field(default_factory=list)

    @field_validator("languages", "certifications", "interests", "preferred_locations")
    @classmethod
    def _check_tags(cls, v):
        return _tags(v, "entries")

    def flatten(self) -> CVData:
        """
        Collapse to the flat `CVData` every existing scorer expects.

        Structured entries win when present; the inherited string lists
        are the fallback. Fitted to CVData's limits (`cv_within_limits`),
        including the total, because StudentDetail has no size cap and
        CVData does. Clipping only each entry and each list still let a
        large profile raise a ValidationError inside scoring.
        """
        education = [e.as_text() for e in self.education_detail] or list(self.education)
        projects = [p.as_text() for p in self.projects_detail] or list(self.projects)
        experience = [x.as_text() for x in self.experience_detail] or list(self.experience)

        return cv_within_limits(education=education, skills=list(self.skills),
                                projects=projects, experience=experience)


# --------------------------------------------------------- richer requests

class DetailedRecommendRequest(RecommendRequest):
    """
    Request for /ai/recommend/detailed.

    The same shape as `RecommendRequest`, with the enriched classes in
    place of the plain ones. Both are subclasses of what they replace, so
    a payload built for /ai/recommend still validates here, and the
    internship-count limit is inherited.

    Declaring the plain classes is what used to break this endpoint.
    Pydantic drops unknown fields, so preferred_skills, education,
    languages, location and level never reached fit.py, and every offer
    was scored on required skills alone.
    """
    student: StudentDetail
    internships: List[InternshipDetail] = Field(default_factory=list)


# ------------------------------------------------------- richer responses

class ComponentScore(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    detail: str


class RichRecommendationItem(BaseModel):
    """
    What `/ai/recommend?detailed=true` returns.

    A separate model rather than extra fields on `RecommendationItem`,
    because a response model declared as the parent class silently drops
    a subclass's fields on serialisation — a bug that looks like the
    scorer failing.
    """
    internship_id: int
    score: float = Field(ge=0.0, le=1.0)
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    matched_preferred: List[str] = Field(default_factory=list)
    components: List[ComponentScore] = Field(default_factory=list)
    reason: str = ""


class RichRecommendResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    total_offers: int
    returned: int
    # The signals and weights behind the TOP result. Offers that carry
    # different fields are scored on different components, so each
    # item's `components` holds its own weights; this summarises the
    # one ranked first. Empty when there are no offers.
    weights_in_effect: dict = Field(default_factory=dict)
    recommendations: List[RichRecommendationItem] = Field(default_factory=list)