"""
API contract for POST /ai/moderate and POST /ai/moderate/batch.

Split out of models.py for the same reason rank_models.py is: this is a
different consumer. The backend teammate who wires moderation into
internship creation needs this file and nothing else.

Size limits are enforced here, before a token reaches the model, for
the reason given in config.py: every field ends up inside a prompt.
"""

from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

from .config import settings
from .moderation import ACTIONS, CATEGORIES

# Where the text came from. The model is told this, because the same
# sentence is fine in one place and not in another: a phone number in
# an internship post is contact information, in a public message it is
# doxxing. Not free text — an unknown value would silently change the
# prompt.
Surface = Literal["internship", "message", "profile", "comment", "other"]


# ---------- shared verdict shape ----------

class ModerationVerdict(BaseModel):
    # Validated against moderation.ACTIONS below rather than declared as
    # a Literal, so the vocabulary lives in exactly one place.
    action: str = Field(
        description="allow | warn | block. Computed in Python, never returned by the model."
    )
    categories: List[str] = Field(
        default_factory=list,
        description=f"Subset of {list(CATEGORIES)}. ['safe'] when nothing was found.",
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Agreement between the rule layer and the model. Computed, not a probability.",
    )
    reasons: List[str] = Field(
        default_factory=list,
        description="Human-readable explanations. Rule reasons first, model prose after.",
    )
    rule_hits: List[str] = Field(
        default_factory=list,
        description="Ids of deterministic rules that fired. Stable, safe to log and alert on.",
    )
    content_warnings: List[str] = Field(
        default_factory=list,
        description="Prompt-injection findings. Informational — never a moderation category.",
    )
    review_required: bool = Field(
        description="A human should look at this before the decision is final."
    )
    degraded: bool = Field(
        description="True when the model layer did not run. Rules only."
    )

    @field_validator("action")
    @classmethod
    def _known_action(cls, v: str) -> str:
        if v not in ACTIONS:
            raise ValueError(f"unknown action: {v!r}")
        return v

    @field_validator("categories")
    @classmethod
    def _known_categories(cls, v: List[str]) -> List[str]:
        unknown = [c for c in v if c not in CATEGORIES]
        if unknown:
            raise ValueError(f"unknown categories: {unknown}")
        return v


# ---------- POST /ai/moderate ----------

class ModerateRequest(BaseModel):
    content: str = Field(min_length=1)
    surface: Surface = "other"

    @field_validator("content")
    @classmethod
    def _check_length(cls, v: str) -> str:
        if len(v) > settings.MAX_MODERATION_CHARS:
            raise ValueError(
                f"content too long (max {settings.MAX_MODERATION_CHARS} chars)"
            )
        return v


class ModerateResponse(ModerationVerdict):
    schema_version: str = "1.0"


# ---------- POST /ai/moderate/batch ----------

class ModerateItem(BaseModel):
    id: int
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _check_length(cls, v: str) -> str:
        if len(v) > settings.MAX_MODERATION_CHARS:
            raise ValueError(
                f"content too long (max {settings.MAX_MODERATION_CHARS} chars)"
            )
        return v


class ModerateBatchRequest(BaseModel):
    items: List[ModerateItem]
    surface: Surface = "other"

    @field_validator("items")
    @classmethod
    def _check_count(cls, v: List[ModerateItem]) -> List[ModerateItem]:
        if not v:
            raise ValueError("items must not be empty")
        if len(v) > settings.MAX_MODERATION_ITEMS:
            raise ValueError(f"too many items (max {settings.MAX_MODERATION_ITEMS})")
        ids = [i.id for i in v]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in items")
        return v


class ModerateBatchResult(ModerationVerdict):
    id: int


class ModerateBatchResponse(BaseModel):
    schema_version: str = "1.0"
    total: int
    blocked: int
    warned: int
    results: List[ModerateBatchResult]