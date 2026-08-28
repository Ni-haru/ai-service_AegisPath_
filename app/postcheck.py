"""
Post-checks on model output.

The model is not trustworthy about its own consistency. Two failures show
up constantly with small models and both are checkable in pure Python
against the input, so there is no reason to ship them to the frontend:

  1. a skill listed as "missing" that the candidate already has
  2. a skill the candidate has, listed as a weakness

These are contradictions with the INPUT, so they need no judgement to
detect. Anything requiring judgement — is this a good suggestion? — is
left alone: silently rewriting the model's opinions would be inventing
content and hiding a quality problem instead of surfacing it.

The score is deliberately NOT corrected. A wrong score is a prompt or
model problem; clamping it here would fabricate a number and mask the
real fix.
"""

import logging
from typing import List, Tuple

logger = logging.getLogger("ai-service.postcheck")


def _norm(s: str) -> str:
    return s.strip().lower()


def sanitize_analysis(data: dict, cv) -> Tuple[dict, List[str]]:
    """
    Returns (cleaned_data, corrections_made).

    `cv` is a CVData. Corrections are logged, not returned to the caller —
    they describe a model failure, which is our problem, not the user's.
    """
    if not isinstance(data, dict):
        return data, []

    have = {_norm(s) for s in getattr(cv, "skills", []) if isinstance(s, str)}
    if not have:
        return data, []

    corrections: List[str] = []
    out = dict(data)

    # 1. "missing" skills the candidate already listed
    missing = out.get("missing_skills")
    if isinstance(missing, list):
        kept = [m for m in missing if not (isinstance(m, str) and _norm(m) in have)]
        dropped = [m for m in missing if m not in kept]
        if dropped:
            corrections.append(f"missing_skills already in CV: {dropped}")
        out["missing_skills"] = kept

    # 2. a bare skill name used as a weakness. Only bare names are
    #    removed — "no evidence of C beyond coursework" is a legitimate
    #    weakness that happens to mention a skill, so length is the
    #    discriminator between a label and a sentence.
    weaknesses = out.get("weaknesses")
    if isinstance(weaknesses, list):
        kept = [
            w for w in weaknesses
            if not (isinstance(w, str) and _norm(w) in have and len(w.split()) <= 3)
        ]
        dropped = [w for w in weaknesses if w not in kept]
        if dropped:
            corrections.append(f"weaknesses naming a skill the CV has: {dropped}")
        out["weaknesses"] = kept

    if corrections:
        logger.warning("Model output contradicted the input CV: %s", "; ".join(corrections))

    return out, corrections