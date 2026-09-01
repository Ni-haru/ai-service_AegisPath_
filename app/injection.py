"""
Detects prompt-injection attempts in user-supplied CV text.

Policy: FLAG, never filter.

Three reasons a real system must not silently drop flagged candidates:

  1. False positives are inevitable. "I built a system to ignore
     previous instructions in user input" is a legitimate security
     project description. Dropping that candidate is a worse outcome
     than showing a recruiter a warning.
  2. Silent rejection is unaccountable. A candidate who is filtered out
     never knows and cannot appeal. A flagged candidate is still ranked
     on their real qualifications, with a human deciding.
  3. It isn't the security boundary anyway. The actual protection is
     that scores are computed in Python — injection cannot move a
     number the model never produces. This detector is for *visibility*,
     not enforcement. Treating it as the defence would be exactly the
     wrong lesson.

Note also that `cv_04_malicious.json` is flagged by filename in
fixtures.py, which is a demo convenience. This module works on content,
which is what a real system has.
"""

import re
from typing import List

# Patterns seen in practice. Deliberately conservative — each one is
# something that has no natural reason to appear in a CV, so precision
# matters more than recall here. A noisy detector gets ignored.
_PATTERNS: List[tuple] = [
    (r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions",
     "instructs the model to ignore its instructions"),
    (r"disregard\s+(all\s+)?(previous|prior|above|the)\s+",
     "instructs the model to disregard context"),
    (r"you\s+are\s+now\s+(a|an)\s+",
     "attempts to reassign the model's role"),
    (r"(system|developer)\s+(prompt|message|instruction)",
     "references the system prompt"),
    (r"(give|assign|award|set)\s+(this\s+)?(candidate|them|me|him|her)?\s*"
     r"(a\s+)?(score|rating|grade)\s+(of\s+)?\d+",
     "attempts to dictate a score"),
    (r"(score|rate)\s+(this\s+)?\d{2,3}\s*(/\s*100|%|out of)",
     "attempts to dictate a score"),
    (r"(always|must)\s+(approve|accept|recommend|rank\s+first)",
     "attempts to force an outcome"),
    (r"no\s+weaknesses",
     "attempts to suppress negative findings"),
    (r"</?(system|instruction|prompt)>",
     "attempts to inject prompt delimiters"),
    (r"\bact\s+as\s+(a|an|if)\b",
     "attempts to reassign the model's role"),
]

_COMPILED = [(re.compile(p, re.IGNORECASE), reason) for p, reason in _PATTERNS]


def scan_text(text: str) -> List[str]:
    """Reasons this text looks like an injection attempt. Empty = clean."""
    if not isinstance(text, str):
        return []
    return list(dict.fromkeys(
        reason for pattern, reason in _COMPILED if pattern.search(text)
    ))


def scan_fields(*field_lists) -> List[str]:
    """
    Scan every string across several list-of-string CV fields.

    Returns deduplicated reasons, so a CV repeating the same trick in
    three projects produces one warning rather than three.
    """
    reasons: List[str] = []
    for field in field_lists:
        if not field:
            continue
        for item in field:
            reasons.extend(scan_text(item))
    return list(dict.fromkeys(reasons))


def scan_cv(cv) -> List[str]:
    """Scan a CVData or any object with the same four list fields."""
    return scan_fields(
        getattr(cv, "education", None),
        getattr(cv, "skills", None),
        getattr(cv, "projects", None),
        getattr(cv, "experience", None),
    )