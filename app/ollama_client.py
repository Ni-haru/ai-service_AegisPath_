"""
Thin wrapper around the Ollama HTTP API.

Failure policy: every way this can fail is a distinct exception type, so
`main.py` can translate each one into an HTTP status the caller can act
on. A generic "something broke" is useless to the frontend team.
"""

import json
import logging
from typing import AsyncIterator

import httpx

from .config import settings
from .runtime import active_model

logger = logging.getLogger("ai-service.ollama")


# ---------- typed failures ----------

class OllamaError(Exception):
    """Base class — anything that went wrong talking to the model."""


class OllamaUnavailable(OllamaError):
    """Container is down, wrong host, or DNS name doesn't resolve."""


class OllamaModelNotFound(OllamaError):
    """
    Ollama is up, but the requested model was never pulled.

    This is the classic 'not found' you hit right after switching
    MOCK_MODE to false: Ollama answers /api/generate with 404 because
    the model isn't on disk yet. The fix is `ollama pull <model>`,
    not a code change — so say so in the error.
    """


class OllamaTimeout(OllamaError):
    """Model took too long — usually a large model on a small machine."""


class OllamaBadOutput(OllamaError):
    """Model responded, but not with parseable JSON matching our schema."""


# ---------- mock responses ----------

# Canned responses used when MOCK_MODE is on. These MUST match the
# response models in models.py exactly — if they drift, mock mode goes
# green while real mode returns 502, which is the worst possible way to
# find out. The tests assert both paths for that reason.

MOCK_ANALYZE: dict = {
    "score": 72,
    "strengths": ["Solid systems programming background", "Real Docker experience"],
    "weaknesses": ["No measurable impact stated", "Projects lack outcomes"],
    "missing_skills": ["CI/CD", "Kubernetes", "Monitoring"],
    "suggestions": [
        "Quantify results: 'reduced build time by 40%' beats 'improved builds'.",
        "Add a line about testing to each project entry.",
    ],
}

MOCK_SKILLS: dict = {
    "skills": [
        {"name": "Python", "category": "programming", "confidence": 0.95},
        {"name": "Docker", "category": "infrastructure", "confidence": 0.9},
        {"name": "Threat modelling", "category": "security", "confidence": 0.6},
    ]
}

MOCK_MODERATE = {"categories": [], "reasons": []}

MOCK_RAG = {"answer": "Mock mode: retrieval ran, generation did not. "
                      "The retrieved documents are listed as sources."}

def mock_improve(section: str, content: str) -> dict:
    """Built per-request so 'original' echoes the caller's real input."""
    return {
        "original": content,
        "suggested": (
            f"Built and deployed a containerised {section} with Docker, cutting "
            "environment setup from hours to a single command."
        ),
        "explanation": "Led with the outcome and added a concrete measurement.",
    }


# ---------- client ----------

def _timeout() -> httpx.Timeout:
    """For actual generation — genuinely needs up to OLLAMA_READ_TIMEOUT."""
    return httpx.Timeout(
        connect=settings.OLLAMA_CONNECT_TIMEOUT,
        read=settings.OLLAMA_READ_TIMEOUT,
        write=settings.OLLAMA_READ_TIMEOUT,
        pool=settings.OLLAMA_CONNECT_TIMEOUT,
    )


def _probe_timeout() -> httpx.Timeout:
    """
    For /api/tags — list_models() and check_health().

    These run on every /ui page load (via /ai/models) and every
    /health/ready call. If they shared _timeout()'s long read window, a
    backend that's connected but not responding — a Colab/Kaggle tunnel
    whose Ollama process died while cloudflared kept running is the
    common case — makes the page itself hang for up to two minutes
    before showing anything. A liveness check that's as slow as the
    thing it's checking defeats the purpose of having one.
    """
    return httpx.Timeout(
        connect=settings.OLLAMA_CONNECT_TIMEOUT,
        read=settings.OLLAMA_CONNECT_TIMEOUT,
        write=settings.OLLAMA_CONNECT_TIMEOUT,
        pool=settings.OLLAMA_CONNECT_TIMEOUT,
    )


async def list_models() -> list[str]:
    """Names of models actually pulled. Used by the readiness probe."""
    url = f"{settings.OLLAMA_HOST}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=_probe_timeout()) as client:
            resp = await client.get(url)
            resp.raise_for_status()
    except httpx.TimeoutException as exc:
        raise OllamaTimeout(
            f"Ollama at {settings.OLLAMA_HOST} did not answer /api/tags within "
            f"{settings.OLLAMA_CONNECT_TIMEOUT}s. It's reachable but not responding — "
            f"check whether the process behind the tunnel is still alive."
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaUnavailable(f"Cannot reach Ollama at {settings.OLLAMA_HOST}") from exc

    return [m.get("name", "") for m in resp.json().get("models", [])]


def _model_is_present(wanted: str, available: list[str]) -> bool:
    """Ollama reports 'llama3.2:latest'; users configure 'llama3.2'."""
    base = wanted.split(":")[0]
    return any(name == wanted or name.split(":")[0] == base for name in available)


async def check_health() -> bool:
    """
    Can we reach Ollama at all? Returns a bool and never raises — it's a
    probe, and a probe that throws is worse than useless.

    Deliberately separate from check_model(): "the server answers" and
    "the model I need is pulled" are different questions with different
    fixes (start the container vs pull the model).
    """
    if settings.MOCK_MODE:
        return True
    try:
        await list_models()
        return True
    except OllamaError:
        return False


async def check_model() -> tuple[bool, str]:
    """(ready, human-readable reason). Never raises — it's a probe."""
    if settings.MOCK_MODE:
        return True, "mock mode — no model required"
    try:
        available = await list_models()
    except OllamaError as exc:
        return False, str(exc)

    if not _model_is_present(active_model(), available):
        return False, (
            f"model '{active_model()}' is not pulled. "
            f"Run: ollama pull {active_model()} "
            f"(available: {', '.join(available) or 'none'})"
        )
    return True, f"model '{active_model()}' ready"


async def generate_json(prompt: str, mock_response: dict) -> dict:
    """
    Send a prompt to Ollama and parse the reply as JSON.

    In mock mode this short-circuits to a canned response so the whole
    service — and the team's frontend — works before Ollama exists.
    """
    if settings.MOCK_MODE:
        logger.info("MOCK_MODE on — returning canned response")
        return mock_response

    url = f"{settings.OLLAMA_HOST}/api/generate"
    payload = {
        "model": active_model(),
        "prompt": prompt,
        "stream": False,
        "format": "json",          # ask Ollama to constrain output to JSON
        # keep_alive: hold the model in VRAM between requests. Ollama's
        # default unloads after 5 minutes, so an idle demo pays the full
        # multi-second (or on CPU, multi-minute) load cost again on the
        # next request — which reads as a random hang.
        "keep_alive": "30m",
        "options": {
            "temperature": 0.2,
            # num_predict caps output length. Without it a model that
            # fails to emit a closing brace keeps generating until the
            # context is full, which is one way a request that should
            # take 3s hits a 120s timeout instead. Our largest response
            # (analyze: 5 fields) fits comfortably under this.
            "num_predict": 800,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=_timeout()) as client:
            resp = await client.post(url, json=payload)
    except httpx.TimeoutException as exc:
        raise OllamaTimeout(
            f"Model '{active_model()}' did not respond within "
            f"{settings.OLLAMA_READ_TIMEOUT}s. A 7-8B model on a GPU answers in "
            f"seconds, so this usually means Ollama is running on CPU — check "
            f"'ollama ps' and look for 100% GPU in the PROCESSOR column. "
            f"Otherwise use a smaller model or raise OLLAMA_READ_TIMEOUT."
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaUnavailable(
            f"Cannot reach Ollama at {settings.OLLAMA_HOST}. In docker-compose "
            f"the host must be the service name (http://ollama:11434), not localhost."
        ) from exc

    # THE 404 CASE: Ollama is alive but the model was never pulled.
    if resp.status_code == 404:
        raise OllamaModelNotFound(
            f"Ollama has no model named '{active_model()}'. "
            f"Pull it first: ollama pull {active_model()}"
        )

    if resp.status_code >= 400:
        raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}")

    raw = resp.json().get("response", "")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        # Log the real output for debugging, but never return it to the
        # caller — model output is untrusted and may echo injected text.
        logger.error("Model returned non-JSON output: %r", raw[:500])
        raise OllamaBadOutput("Model did not return valid JSON") from exc


async def stream_generate(prompt: str) -> AsyncIterator[str]:
    """Token stream, for the 'typing' effect on the frontend later."""
    if settings.MOCK_MODE:
        for chunk in ("Analysing ", "your ", "CV..."):
            yield chunk
        return

    url = f"{settings.OLLAMA_HOST}/api/generate"
    payload = {"model": active_model(), "prompt": prompt, "stream": True}
    async with httpx.AsyncClient(timeout=_timeout()) as client:
        async with client.stream("POST", url, json=payload) as resp:
            if resp.status_code == 404:
                raise OllamaModelNotFound(
                    f"Ollama has no model named '{active_model()}'. "
                    f"Pull it first: ollama pull {active_model()}"
                )
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    yield json.loads(line).get("response", "")
                except json.JSONDecodeError:
                    continue