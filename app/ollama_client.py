"""
Thin wrapper around Ollama's REST API.

Two modes, and the distinction matters:

  MOCK_MODE=true   -> deliberately return canned fixtures. Ollama is
                      never contacted. This is how teammates develop
                      against the contract before Ollama exists.

  MOCK_MODE=false  -> real inference. If Ollama is down or returns
                      garbage, the caller gets an error. It does NOT
                      silently fall back to mock data — serving
                      fabricated CV feedback as if it were real model
                      output is worse than an honest failure.
"""

import json
import logging
from typing import AsyncIterator

import httpx

from .config import settings

logger = logging.getLogger("ai-service.ollama")


class OllamaUnavailable(Exception):
    """Ollama could not be reached, or timed out."""


class OllamaBadOutput(Exception):
    """Ollama responded, but the payload wasn't usable JSON."""


def _options() -> dict:
    return {
        "temperature": settings.OLLAMA_TEMPERATURE,
        "num_predict": settings.OLLAMA_NUM_PREDICT,
    }


async def generate_json(prompt: str, mock_response: dict) -> dict:
    """Send a prompt to Ollama and force JSON output."""
    if settings.MOCK_MODE:
        return mock_response

    payload = {
        "model": settings.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": _options(),
    }

    try:
        async with httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT) as client:
            resp = await client.post(f"{settings.OLLAMA_HOST}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise OllamaUnavailable(f"timed out after {settings.OLLAMA_TIMEOUT}s") from exc
    except httpx.HTTPError as exc:
        raise OllamaUnavailable(str(exc)) from exc

    raw_text = data.get("response", "")
    try:
        parsed = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise OllamaBadOutput(f"model did not return valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise OllamaBadOutput(f"expected a JSON object, got {type(parsed).__name__}")

    return parsed


async def stream_generate(prompt: str) -> AsyncIterator[str]:
    """
    Yield text chunks as the model produces them.

    Used by the streaming endpoint so the frontend can render output
    progressively instead of waiting for the full response.
    """
    if settings.MOCK_MODE:
        for chunk in ["This ", "is ", "a ", "mock ", "streamed ", "response."]:
            yield chunk
        return

    payload = {
        "model": settings.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": _options(),
    }

    try:
        async with httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT) as client:
            async with client.stream(
                "POST", f"{settings.OLLAMA_HOST}/api/generate", json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        # Skip a malformed line rather than killing the
                        # whole stream mid-response.
                        logger.warning("skipping malformed stream line")
                        continue
                    if data.get("response"):
                        yield data["response"]
                    if data.get("done"):
                        break
    except httpx.HTTPError as exc:
        raise OllamaUnavailable(str(exc)) from exc


async def check_health() -> bool:
    """Readiness probe: is Ollama actually reachable right now?"""
    if settings.MOCK_MODE:
        return True
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.OLLAMA_HOST}/api/tags")
            return resp.status_code == 200
    except httpx.HTTPError:
        return False
