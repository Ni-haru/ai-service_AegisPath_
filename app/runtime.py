"""
Runtime-switchable model selection.

The active model is normally just settings.OLLAMA_MODEL. The bench at
/ui can override it in memory so you can compare llama3.2:3b against
qwen2.5:7b on the same CV without restarting.

Three deliberate limits:

  * in-memory only — never written to .env or disk. Restart and you are
    back to whatever the environment says, so there is exactly one
    source of truth for a deployed service.
  * process-local — with multiple workers each has its own override,
    which is fine for a dev tool and wrong for anything else. That is
    part of why the write path is gated behind ENABLE_UI.
  * validated before it takes effect — you cannot select a model that
    is not pulled, because that would turn every later request into a
    404 from Ollama.
"""

from .config import settings

_override: str | None = None


def active_model() -> str:
    """The model requests should use right now."""
    return _override or settings.OLLAMA_MODEL


def set_active_model(name: str) -> None:
    global _override
    _override = name.strip() or None


def reset_active_model() -> None:
    global _override
    _override = None


def is_overridden() -> bool:
    return _override is not None