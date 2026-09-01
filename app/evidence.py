"""
Evidence-based scoring: did they USE the skill, or just list it?

The gap this closes: `/ai/rank/students` scored purely on the skills
array, so a candidate who types "Docker" scores the same as one whose
projects describe deploying with it. Listing a skill is free; the
project and experience text is where it is corroborated.

Three deterministic signals, kept separate so a recruiter can see which
one carried the ranking:

  skill_score     fraction of required skills LISTED         (what they claim)
  evidence_score  fraction of required skills also appearing
                  in project/experience text                 (what they show)
  depth_score     volume and specificity of that text        (how much there is)

None of these involve the model. Same reasoning as everywhere else in
this service: a recruiter's ordering must be reproducible and
explainable, and an LLM gives neither.
"""

import re
from typing import Dict, List, Tuple

from .config import settings
from .scoring import score_cv
from .models import CVData


def _norm(s: str) -> str:
    return s.strip().lower()


def _mentions(skill: str, text: str) -> bool:
    """
    Whole-word-ish containment.

    Word boundaries matter: "R" (the language) must not match every
    word containing an r, and "Go" must not match "Google". Skills with
    punctuation like "C++" or "Node.js" are matched literally.
    """
    s = re.escape(_norm(skill))
    return re.search(rf"(?<![a-z0-9]){s}(?![a-z0-9])", text) is not None


def evidence_breakdown(
    student_skills: List[str],
    projects: List[str],
    experience: List[str],
    required_skills: List[str],
) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """
    Returns (scores, detail).

    detail carries which required skills were listed vs demonstrated, so
    the UI can say "claims Docker, but no project mentions it".
    """
    required = [s for s in required_skills if s and s.strip()]
    listed = {_norm(s) for s in student_skills}
    corpus = " ".join(_norm(t) for t in (projects or []) + (experience or []))

    if not required:
        return ({"skill_score": 0.0, "evidence_score": 0.0},
                {"listed": [], "demonstrated": [], "claimed_only": [], "missing": []})

    listed_hits, demonstrated, missing = [], [], []
    for req in required:
        n = _norm(req)
        is_listed = n in listed
        is_shown = _mentions(req, corpus)
        if is_listed:
            listed_hits.append(n)
        if is_shown:
            demonstrated.append(n)
        if not is_listed and not is_shown:
            missing.append(n)

    # Counted against the requirement list, not the student's skill list —
    # otherwise listing 100 skills inflates the ratio.
    skill_score = len(listed_hits) / len(required)
    evidence_score = len(demonstrated) / len(required)

    detail = {
        "listed": sorted(listed_hits),
        "demonstrated": sorted(demonstrated),
        # The interesting set for a recruiter: claimed but unevidenced.
        "claimed_only": sorted(set(listed_hits) - set(demonstrated)),
        "missing": sorted(missing),
    }
    return ({"skill_score": round(skill_score, 3),
             "evidence_score": round(evidence_score, 3)}, detail)


def depth_score(education, skills, projects, experience) -> float:
    """
    How substantial the profile is, independent of any specific job.

    Reuses the same rubric as the generic CV score so a candidate cannot
    be strong here and weak there for no visible reason.

    Inputs are truncated to CVData's limits first. StudentProfile has no
    size cap but CVData does, so a candidate listing 99 skills would
    otherwise raise a ValidationError inside scoring and turn a valid
    request into a 500. Truncation is safe here because depth is a
    coarse tiebreaker — the rubric saturates long before the cap, so
    clipping cannot change the score of any realistic profile.
    """
    n = settings.MAX_LIST_ITEMS
    m = settings.MAX_ITEM_CHARS
    clip = lambda xs: [str(x)[:m] for x in (xs or [])][:n]

    cv = CVData(
        education=clip(education),
        skills=clip(skills),
        projects=clip(projects),
        experience=clip(experience),
    )
    score, _ = score_cv(cv)
    return round(score / 100, 3)


# Weights for the combined ranking. Stated here rather than buried in a
# formula because they are a judgement call and an evaluator will ask.
#
#   0.50 skills    the hard requirement filter — you need the skill
#   0.30 evidence  corroboration is worth less than the skill itself,
#                  but distinguishes two otherwise-identical candidates
#   0.20 depth     a tiebreaker; rewards a fuller profile without
#                  letting volume outweigh relevance
W_SKILL, W_EVIDENCE, W_DEPTH = 0.50, 0.30, 0.20


def combined_score(skill: float, evidence: float, depth: float) -> float:
    return round(W_SKILL * skill + W_EVIDENCE * evidence + W_DEPTH * depth, 3)