"""
Multi-signal fit scoring.

The old scorer answered one question: what fraction of the required
skills does this person list? That was the right MVP, and it is still
the largest single signal here. It just stopped being the only one once
internships started carrying preferred skills, education, level,
languages and location.

Two rules make this safe to roll out:

  1. **Missing data never counts against anyone.** A component applies
     only when both sides supply it. Otherwise it is dropped and the
     remaining weights are renormalised. Scoring a blank field as 0
     would rank a detailed profile below a sparse one for the crime of
     answering more questions.

  2. **The old behaviour is a special case of the new one.** Give this
     an internship carrying nothing but `required_skills` and it returns
     exactly what `matching.score_match()` returned — required skills is
     then the only applicable component, so its weight renormalises to
     1.0. That property is tested, and it is why this can replace the
     old scorer without a migration.

Still fully deterministic, still no model call, still explainable by
hand. `explain()` builds the `reason` string in Python, so /ai/recommend
keeps working with Ollama down.

This module deliberately imports nothing from the rest of the app —
only stdlib — so `models.py` is free to import it without a cycle. It
reads its inputs with getattr and default values, which means it works
on the plain `Internship`/`StudentProfile` as well as the richer
`entities.py` versions.
"""

import re
from typing import Dict, List, NamedTuple, Optional, Sequence

# Weight per signal, before renormalisation. Required skills dominate on
# purpose: everything else is context around the question "can they
# actually do the job".
WEIGHTS: Dict[str, float] = {
    "required_skills": 0.50,
    "preferred_skills": 0.15,
    "education": 0.10,
    "experience_level": 0.10,
    "languages": 0.05,
    "location": 0.10,
}

# Ordered, so "junior wanted, student applying" is one step short rather
# than a flat mismatch.
_LEVELS: List[str] = ["student", "intern", "junior", "mid", "senior"]


def _norm(text: str) -> str:
    """Case- and whitespace-insensitive, matching the old `_normalize`."""
    return " ".join(str(text).strip().lower().split())


def _norm_set(values: Optional[Sequence]) -> set:
    return {_norm(v) for v in (values or []) if str(v).strip()}


def _get(obj, name: str, default):
    """
    Read a field that may not exist.

    The point of the whole module: a plain three-field Internship and a
    fully populated one go through the same code path, and the sparse
    one simply activates fewer components.
    """
    value = getattr(obj, name, None)
    if value is None:
        return default
    return value


# ---------------------------------------------------------------- results

class Component(NamedTuple):
    name: str
    score: float          # 0.0-1.0 within this signal
    weight: float         # after renormalisation
    detail: str           # human-readable, e.g. "3 of 4"


class FitBreakdown(NamedTuple):
    score: float                  # 0.0-1.0, weighted
    matched_skills: List[str]
    missing_skills: List[str]
    matched_preferred: List[str]
    components: List[Component]

    def as_dict(self) -> dict:
        return {
            "score": self.score,
            "matched_skills": self.matched_skills,
            "missing_skills": self.missing_skills,
            "matched_preferred": self.matched_preferred,
            "components": [
                {"name": c.name, "score": c.score,
                 "weight": round(c.weight, 3), "detail": c.detail}
                for c in self.components
            ],
        }


# ------------------------------------------------------------- components

def _skills_component(student_skills: set, required: set) -> Optional[tuple]:
    if not required:
        return None
    matched = student_skills & required
    return (len(matched) / len(required),
            f"{len(matched)} of {len(required)}",
            sorted(matched), sorted(required - student_skills))


def _preferred_component(student_skills: set, preferred: set) -> Optional[tuple]:
    if not preferred:
        return None
    matched = student_skills & preferred
    return (len(matched) / len(preferred),
            f"{len(matched)} of {len(preferred)}",
            sorted(matched))


def _education_component(student_education: Sequence, wanted: Sequence) -> Optional[tuple]:
    """
    Substring match, not set equality: a job asking for "Computer
    Science" should match "MSc Computer Science, USMS Béni Mellal".
    """
    wanted_n = [_norm(w) for w in (wanted or []) if str(w).strip()]
    have = " ; ".join(_norm(e) for e in (student_education or []) if str(e).strip())
    if not wanted_n or not have:
        return None
    hits = [w for w in wanted_n if w in have]
    return (1.0 if hits else 0.0,
            f"{'matches' if hits else 'no match on'} {', '.join(wanted_n[:3])}")


def _level_component(student_level: str, wanted_level: str) -> Optional[tuple]:
    student_level, wanted_level = _norm(student_level), _norm(wanted_level)
    if student_level not in _LEVELS or wanted_level not in _LEVELS:
        return None
    gap = _LEVELS.index(wanted_level) - _LEVELS.index(student_level)
    if gap <= 0:
        return 1.0, f"{student_level} meets {wanted_level}"
    if gap == 1:
        # One step short is a stretch, not a rejection — most internship
        # postings that say "junior" will still read a student's CV.
        return 0.5, f"{student_level} is one level below {wanted_level}"
    return 0.0, f"{student_level} is {gap} levels below {wanted_level}"


def _languages_component(student_langs: set, wanted: set) -> Optional[tuple]:
    # Both sides must speak up. A job requiring English against a profile
    # that never listed languages is missing data, not a mismatch.
    if not wanted or not student_langs:
        return None
    matched = student_langs & wanted
    return len(matched) / len(wanted), f"{len(matched)} of {len(wanted)}"


def _location_component(student_locations: set, remote: Optional[bool],
                        job_location: str) -> Optional[tuple]:
    if remote:
        # Remote removes the constraint for everyone, so it is not a
        # signal that separates candidates. Scoring it 1.0 for all would
        # only dilute the others.
        return None
    job_location = _norm(job_location)
    if not job_location or not student_locations:
        return None
    return (1.0 if job_location in student_locations else 0.0,
            f"{'in' if job_location in student_locations else 'outside'} preferred locations")


# ------------------------------------------------------------------ main

def fit_breakdown(student, internship) -> FitBreakdown:
    """
    Score one student against one internship.

    Works on plain `StudentProfile`/`Internship` and on the richer
    `entities.py` versions. Fields that are absent simply do not
    contribute a component.
    """
    student_skills = _norm_set(_get(student, "skills", []))
    raw: List[tuple] = []          # (name, score, detail)

    matched_skills: List[str] = []
    missing_skills: List[str] = []
    matched_preferred: List[str] = []

    req = _skills_component(student_skills, _norm_set(_get(internship, "required_skills", [])))
    if req:
        score, detail, matched_skills, missing_skills = req
        raw.append(("required_skills", score, detail))

    pref = _preferred_component(student_skills, _norm_set(_get(internship, "preferred_skills", [])))
    if pref:
        score, detail, matched_preferred = pref
        raw.append(("preferred_skills", score, detail))

    edu = _education_component(_get(student, "education", []),
                              _get(internship, "education", []))
    if edu:
        raw.append(("education", edu[0], edu[1]))

    lvl = _level_component(_get(student, "experience_level", ""),
                           _get(internship, "experience_level", ""))
    if lvl:
        raw.append(("experience_level", lvl[0], lvl[1]))

    lang = _languages_component(_norm_set(_get(student, "languages", [])),
                                _norm_set(_get(internship, "languages", [])))
    if lang:
        raw.append(("languages", lang[0], lang[1]))

    loc = _location_component(_norm_set(_get(student, "preferred_locations", [])),
                              _get(internship, "remote", None),
                              _get(internship, "location", ""))
    if loc:
        raw.append(("location", loc[0], loc[1]))

    if not raw:
        # Nothing comparable on either side. 0.0, same as the old scorer
        # returned for an internship listing no requirements — a
        # divide-by-zero dressed up as a score would be worse.
        return FitBreakdown(0.0, [], [], [], [])

    total_weight = sum(WEIGHTS[name] for name, _, _ in raw)
    components = [
        Component(name, round(score, 3), WEIGHTS[name] / total_weight, detail)
        for name, score, detail in raw
    ]
    score = sum(c.score * c.weight for c in components)

    return FitBreakdown(
        score=round(score, 3),
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        matched_preferred=matched_preferred,
        components=components,
    )


def explain(breakdown: FitBreakdown) -> str:
    """
    A one-line reason, written in Python.

    The model already writes these for the company-side shortlist, at
    one call per request. Doing it deterministically here means
    /ai/recommend keeps its "no model call at all" property — and a
    reason nobody can reproduce is worth less than a plain one that is
    always identical for identical input.
    """
    if not breakdown.components:
        return "Not enough information on either side to compare."

    parts: List[str] = []
    by_name = {c.name: c for c in breakdown.components}

    if "required_skills" in by_name:
        c = by_name["required_skills"]
        text = f"covers {c.detail} required skills"
        if breakdown.missing_skills:
            shown = ", ".join(breakdown.missing_skills[:3])
            more = len(breakdown.missing_skills) - 3
            text += f" (missing {shown}{f', +{more} more' if more > 0 else ''})"
        parts.append(text)

    if "preferred_skills" in by_name:
        parts.append(f"{by_name['preferred_skills'].detail} preferred skills")

    for name in ("education", "experience_level", "languages", "location"):
        if name in by_name:
            parts.append(by_name[name].detail)

    return "Profile " + "; ".join(parts) + "."


def weights_in_effect(breakdown: FitBreakdown) -> Dict[str, float]:
    """Which signals actually decided this score. Useful in logs and in a demo."""
    return {c.name: round(c.weight, 3) for c in breakdown.components}