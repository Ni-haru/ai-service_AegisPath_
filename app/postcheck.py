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
import re
from typing import Dict, List, Tuple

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


# ------------------------------------------------------------- streaming

# A section header from prompts.analyze_stream_prompt, tolerating the
# markdown small models add anyway ("**Weaknesses:**", "## Missing skills").
_HEADER = re.compile(
    r"^[\s#*_]*(strengths|weaknesses|missing[\s_]+skills|suggestions)[\s*_]*:?[\s*_]*$",
    re.IGNORECASE,
)

# A line that states a score: "Score: 100", "**Rating:** 9/10",
# "Overall CV score is 95", '"score": 100,'. A digit must follow, so
# prose that starts with the word ("Grade point average of 3.8 …") is
# left alone. Matched after _LEAD is stripped from the line's start.
_SCORE_LINE = re.compile(
    r"^(?:overall\s+|final\s+|total\s+)?(?:cv\s+)?(?:score|rating|grade)[\"'*_]*\s*"
    r"(?:[:=]|is\b|of\b)?[\s*_]*\d",
    re.IGNORECASE,
)

# A score key anywhere in a JSON-looking line: '{"strengths": [...], "score": 100}'.
_SCORE_PAIR = re.compile(r"\b(?:score|rating|grade)[\"']?\s*[:=]\s*\d", re.IGNORECASE)

_LEAD = " \t-*•#>_{[\"'"
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


class StreamGuard:
    """
    `sanitize_analysis` for a stream: the same checks, one line at a time.

    The streaming endpoint cannot validate the model's output after the
    fact, because by then the student has read it. So text is held back
    only as long as a decision needs:

      * Lines under "Weaknesses" and "Missing skills" are held until they
        are complete, then checked with `sanitize_analysis` itself, so the
        stream and the JSON endpoint cannot drift apart on what counts as
        a contradiction.
      * Lines that start like JSON are held until complete too, and
        dropped if they carry a score.
      * Any other line is held for its first HOLD_CHARS characters, which
        is enough to tell whether it is a score line. If it is, the line
        is dropped. If not, it is released and the rest of it streams
        token by token, so the typing effect survives.

    Usage: `feed()` every chunk and send what it returns; call `flush()`
    once the model is done.
    """

    HOLD_CHARS = 32
    _CHECKED: Dict[str, str] = {"weaknesses": "weaknesses",
                                "missing skills": "missing_skills"}

    def __init__(self, cv):
        self.cv = cv
        self.section = ""        # normalised header of the current section
        self.line = ""           # the current line so far
        self.state = "hold"      # hold | pass | drop
        self.dropped: List[str] = []   # for logging and tests

    def feed(self, chunk: str) -> str:
        out: List[str] = []
        for ch in chunk or "":
            if ch == "\n":
                out.append(self._finish_line("\n"))
                continue
            self.line += ch
            if self.state == "pass":
                out.append(ch)
            elif self.state == "hold" and self._can_release_early():
                if _SCORE_LINE.match(self.line.lstrip(_LEAD)):
                    self.state = "drop"
                else:
                    self.state = "pass"
                    out.append(self.line)
        return "".join(out)

    def flush(self) -> str:
        """The last line, if the model ended without a newline."""
        return self._finish_line("") if self.line else ""

    # -- internals ---------------------------------------------------

    def _can_release_early(self) -> bool:
        if self.section in self._CHECKED:
            return False
        if self.line.lstrip().startswith(("{", "[")):
            return False
        return len(self.line.lstrip(_LEAD)) >= self.HOLD_CHARS

    def _finish_line(self, newline: str) -> str:
        line, state = self.line, self.state
        self.line, self.state = "", "hold"

        if state == "drop":
            self._drop(line, "score written by the model")
            return ""
        if state == "pass":
            # Already sent. Still read it: a long header changes section.
            self._note_header(line)
            return newline
        if self._keep(line):
            self._note_header(line)
            return line + newline
        return ""

    def _keep(self, line: str) -> bool:
        if _HEADER.match(line):
            return True
        if _SCORE_LINE.match(line.lstrip(_LEAD)):
            self._drop(line, "score written by the model")
            return False
        if line.lstrip().startswith(("{", "[")) and _SCORE_PAIR.search(line):
            self._drop(line, "JSON carrying a score")
            return False

        field = self._CHECKED.get(self.section)
        if field and line.strip():
            item = _BULLET.sub("", line).strip().strip("*_`").strip().rstrip(".,;:")
            cleaned, _ = sanitize_analysis({field: [item]}, self.cv)
            if not cleaned.get(field):
                self.dropped.append(line)
                return False
        return True

    def _note_header(self, line: str) -> None:
        match = _HEADER.match(line)
        if match:
            self.section = re.sub(r"[\s_]+", " ", match.group(1).lower())

    def _drop(self, line: str, why: str) -> None:
        self.dropped.append(line)
        logger.warning("Stream line dropped (%s)", why)