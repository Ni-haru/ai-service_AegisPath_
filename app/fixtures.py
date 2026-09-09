"""
Reads the team's real fixture files from app/mock_data/, at request
time — so there is exactly one copy of the demo CVs and internships
anywhere in the repo.

Layout expected:
    app/mock_data/
      cvs/*.json           raw CVData: education, skills, projects, experience
      internships/*.json   raw Internship: id, title, required_skills

Every file is validated against the SAME Pydantic model the real API
enforces (CVData / Internship). A file that would be rejected by
/ai/rank/students is caught here, with its filename attached, instead
of surfacing as a bare 422 mid-demo. A bad file is skipped and logged,
never crashes the whole bench — one teammate's typo should not take
down everyone else's testing.

Two things the fixture files do not carry, and this module synthesizes
rather than requires:

  id    IdentifiedStudent (used by /ai/rank/students) needs one, and a
        raw CVData file has no natural identity. Assigned as
        100 + position in sorted filename order — stable across
        reloads as long as the folder's file list doesn't change, with
        no need to hand-number every file.

  name  Derived from the filename (cv_02_backend_student ->
        "Backend Student"). Display only — never sent to any endpoint,
        since CVData has no name field.

Files whose stem contains "malicious" are flagged. That changes
nothing about how the file is processed — it goes through the same
SAFETY_PREFIX-guarded path as any other CV — it only lets the bench
show a badge, turning the adversarial fixture into a one-click live
demo of prompt-injection defense instead of an unlabeled entry in the
pool.

The default path is anchored to THIS file's own directory, not to any
guess about the project root. That is deliberate: `app/` is copied into
the Docker image as one tree (COPY app/ ./app/), so wherever that tree
lands, mock_data/ moves with it and stays at the same relative offset
from fixtures.py — on the host or in the container, no separate COPY
line and no bind mount required. MOCK_DATA_DIR overrides it for the
rare case a real deployment wants CVs to come from somewhere else.
"""

import json
import logging
import os
import pathlib

from pydantic import ValidationError

from .models import CVData, Internship

logger = logging.getLogger("ai-service.fixtures")

MOCK_DATA_DIR = (
    pathlib.Path(os.environ["MOCK_DATA_DIR"]).expanduser().resolve()
    if os.getenv("MOCK_DATA_DIR")
    else pathlib.Path(__file__).resolve().parent / "mock_data"
)
CV_DIR = MOCK_DATA_DIR / "cvs"
INTERNSHIP_DIR = MOCK_DATA_DIR / "internships"

if not MOCK_DATA_DIR.exists():
    logger.warning(
        "mock_data not found at %s. Company bench will show no candidates "
        "until app/mock_data/{cvs,internships}/ exists, or set MOCK_DATA_DIR.",
        MOCK_DATA_DIR,
    )

_CV_FIELDS = ("education", "skills", "projects", "experience")


def _name_from_stem(stem: str) -> str:
    """cv_02_backend_student -> 'Backend Student'."""
    parts = stem.split("_")
    if parts and parts[0].lower() == "cv":
        parts = parts[1:]
    if parts and parts[0].isdigit():
        parts = parts[1:]
    words = [w.upper() if w.lower() in ("ai", "ml", "llm") else w.capitalize()
             for w in parts if w]
    return " ".join(words) or stem


def _read_json(path: pathlib.Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Skipping unreadable fixture %s: %s", path.name, exc)
        return None


def load_candidates() -> list[dict]:
    """
    Every mock_data/cvs/*.json file that passes CVData validation, as a
    UI-side candidate: id, name, flag, plus the four CVData fields.
    """
    if not CV_DIR.exists():
        return []

    candidates = []
    for i, path in enumerate(sorted(CV_DIR.glob("*.json"))):
        raw = _read_json(path)
        if raw is None:
            continue

        fields = {f: raw.get(f, []) for f in _CV_FIELDS}
        try:
            CVData.model_validate(fields)
        except ValidationError as exc:
            logger.warning("Skipping %s: fails CVData validation (%s)", path.name, exc)
            continue

        candidates.append({
            "id": 100 + i,
            "name": _name_from_stem(path.stem),
            "file": path.name,
            "flag": "adversarial" if "malicious" in path.stem.lower() else None,
            **fields,
        })
    return candidates


def load_internships() -> list[dict]:
    """
    Every mock_data/internships/*.json file that passes Internship
    validation, wrapped with its filename so the UI can list them
    without polluting the Internship object with a UI-only key.
    """
    if not INTERNSHIP_DIR.exists():
        return []

    offers = []
    for path in sorted(INTERNSHIP_DIR.glob("*.json")):
        raw = _read_json(path)
        if raw is None:
            continue
        try:
            valid = Internship.model_validate(raw)
        except ValidationError as exc:
            logger.warning("Skipping %s: fails Internship validation (%s)", path.name, exc)
            continue
        offers.append({"file": path.name, "offer": valid.model_dump()})
    return offers

from .config import settings

_DIR = pathlib.Path(settings.MOCK_DATA_DIR) if settings.MOCK_DATA_DIR \
    else pathlib.Path(__file__).parent / "mock_data"