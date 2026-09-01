"""
Student-side job search: one CV + a desired job title -> ranked offers.

The mirror image of /ai/rank/students:

    /ai/rank/students   company: one job,  many CVs
    /ai/jobs/search     student: one CV,   many jobs, filtered by a query

Two independent signals, kept separate on purpose rather than blended
into one opaque number:

  relevance  does the TITLE match what the student asked for? Token
             overlap against the query. This FILTERS.
  fit        does the CV cover what the job REQUIRES? Skill set
             overlap. This RANKS.

Filter-then-rank, not a weighted blend. A student searching "AI
engineer" wants AI roles — a perfect-fit backend job is not a better
answer than a decent-fit AI one. Blending the two would need weights
nobody can justify, and would silently trade away the thing the student
explicitly asked for. Both numbers are returned so the UI can show why
an offer appeared.

Fully deterministic — no model call. Same reasoning as the ranking
endpoints: a search box has to be fast and reproducible, and the
numbers must be explainable ("you have 3 of 5 required skills").
"""

import re
from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from .config import settings
from .models import CVData, Internship
from .targeted import SkillCoverage, compute_coverage, fit_score

SCHEMA_VERSION = "1.0"

# Words that appear in nearly every posting and would match everything.
# Dropping them stops a query of "intern" returning the whole pool with
# relevance 1.0, which is a match in name only.
_NOISE = {"intern", "internship", "junior", "entry", "level", "the", "a", "an",
          "and", "or", "for", "of", "in", "at", "position", "role", "job"}


def _tokens(text: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9+#]+", text.lower()) if t]


def _meaningful(tokens: List[str]) -> List[str]:
    kept = [t for t in tokens if t not in _NOISE]
    # If the query was ALL noise ("internship"), fall back to the raw
    # tokens rather than matching nothing — the student still meant
    # something, even if it was vague.
    return kept or tokens


def _matches(query_token: str, title_token: str) -> bool:
    """
    Exact, or a shared prefix of 4+ characters.

    Cheap stemming so "engineer" matches "engineering" and "develop"
    matches "developer". Deliberately not a real stemmer: this is a
    title search over short strings, and a dependency plus its failure
    modes would cost more than it returns.
    """
    if query_token == title_token:
        return True
    shorter, longer = sorted((query_token, title_token), key=len)
    return len(shorter) >= 4 and longer.startswith(shorter)


def title_relevance(query: str, title: str) -> float:
    """
    Fraction of the student's meaningful query terms present in the title.

    Denominator is the QUERY, not the title: a student typing "AI" should
    fully match "AI/ML Engineering Intern" rather than being penalised
    for the words they didn't type.
    """
    q = _meaningful(_tokens(query))
    if not q:
        return 1.0          # empty query filters nothing
    t = _tokens(title)
    hits = sum(1 for qt in q if any(_matches(qt, tt) for tt in t))
    return round(hits / len(q), 3)


class JobMatch(BaseModel):
    internship_id: int
    title: str
    # Skill coverage — how well this student fits the job's requirements.
    fit_score: int = Field(ge=0, le=100)
    # Title match against the student's query.
    relevance: float = Field(ge=0.0, le=1.0)
    coverage: SkillCoverage


class JobSearchRequest(BaseModel):
    cv: CVData
    # Empty query = browse everything, ranked by fit alone.
    query: str = Field(default="", max_length=200)
    internships: List[Internship] = Field(default_factory=list)
    # Minimum title relevance to appear at all. 0 keeps everything and
    # turns this into a pure fit ranking.
    min_relevance: float = Field(default=0.5, ge=0.0, le=1.0)
    min_fit: int = Field(default=0, ge=0, le=100)
    limit: Optional[int] = Field(default=None, ge=1)

    @field_validator("internships")
    @classmethod
    def _check_count(cls, v):
        if len(v) > settings.MAX_INTERNSHIPS:
            raise ValueError(f"too many internships (max {settings.MAX_INTERNSHIPS})")
        return v


class JobSearchResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    query: str
    total_offers: int
    matched_query: int      # survived the relevance filter
    returned: int           # survived min_fit and limit
    results: List[JobMatch]


def search_jobs(req: JobSearchRequest) -> JobSearchResponse:
    scored: List[JobMatch] = []
    for job in req.internships:
        rel = title_relevance(req.query, job.title)
        if rel < req.min_relevance:
            continue
        coverage = compute_coverage(req.cv, job)
        scored.append(JobMatch(
            internship_id=job.id,
            title=job.title,
            fit_score=fit_score(coverage),
            relevance=rel,
            coverage=coverage,
        ))

    matched_query = len(scored)
    kept = [m for m in scored if m.fit_score >= req.min_fit]

    # Rank by fit within the relevant set; relevance then id break ties
    # so paging is stable across identical requests.
    kept.sort(key=lambda m: (-m.fit_score, -m.relevance, m.internship_id))
    if req.limit:
        kept = kept[: req.limit]

    return JobSearchResponse(
        query=req.query,
        total_offers=len(req.internships),
        matched_query=matched_query,
        returned=len(kept),
        results=kept,
    )