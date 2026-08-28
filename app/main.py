"""
AI service — CV analysis, improvement, skill extraction, and
internship matching.

Failure policy worth understanding before you change anything here:
when MOCK_MODE is off, a failed model call returns 503 (or 502 for
malformed output). It does NOT quietly substitute mock data. A user
reading fabricated feedback and believing a real model produced it is
a worse outcome than an error message.
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import ValidationError

from . import prompts
from .config import settings
from .matching import rank_internships
from .models import (
    AnalyzeRequest, AnalyzeResponse,
    ImproveRequest, ImproveResponse,
    SkillsExtractRequest, SkillsExtractResponse,
    RecommendRequest, RecommendResponse,
)
from .ollama_client import (
    generate_json, stream_generate, check_health,
    OllamaUnavailable, OllamaBadOutput,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ai-service")

app = FastAPI(
    title="AI Service",
    version="1.0.0",
    description="CV analysis, improvement, skill extraction and internship matching.",
)

# The frontend runs on a different origin (localhost:3000 in dev), so
# without this every browser request is blocked by CORS before it ever
# reaches the handler.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exposes /metrics for Prometheus to scrape (request count, latency,
# error rate per endpoint). Latency matters here more than in a normal
# CRUD service — LLM calls are slow and you want to see that.
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


# ---------------- helpers ----------------

async def _run_model(prompt: str, mock_response: dict, response_model, endpoint: str):
    """
    Shared path for every LLM-backed endpoint: call the model, validate
    the output against our schema, and translate failures into honest
    HTTP status codes.
    """
    try:
        raw = await generate_json(prompt, mock_response)
    except OllamaUnavailable as exc:
        logger.error("[%s] Ollama unavailable: %s", endpoint, exc)
        raise HTTPException(
            status_code=503,
            detail="AI model is currently unavailable. Please try again shortly.",
        )
    except OllamaBadOutput as exc:
        logger.error("[%s] Ollama returned unusable output: %s", endpoint, exc)
        raise HTTPException(
            status_code=502,
            detail="AI model returned an unreadable response.",
        )

    try:
        return response_model(**raw)
    except (ValidationError, TypeError) as exc:
        # Log the full detail for us; return something generic to the
        # caller. Validation errors echo the raw input back, which
        # would leak model output and internal field names.
        logger.error("[%s] model output failed schema validation: %s", endpoint, exc)
        raise HTTPException(
            status_code=502,
            detail="AI model returned a response in an unexpected format.",
        )


# ---------------- health ----------------

@app.get("/health", tags=["ops"])
def health():
    """Liveness: is this process up? Always fast, never touches Ollama."""
    return {
        "status": "ok",
        "mock_mode": settings.MOCK_MODE,
        "model": settings.OLLAMA_MODEL,
    }


@app.get("/health/ready", tags=["ops"])
async def readiness():
    """
    Readiness: can this service actually do its job right now?
    Checks Ollama. Use this one for container orchestration, not /health.
    """
    ollama_ok = await check_health()
    if not ollama_ok:
        raise HTTPException(status_code=503, detail="Ollama not reachable")
    return {"status": "ready", "mock_mode": settings.MOCK_MODE}


# ---------------- endpoints ----------------

@app.post("/ai/cv/analyze", response_model=AnalyzeResponse, tags=["cv"])
async def analyze_cv(req: AnalyzeRequest):
    mock_response = {
        "score": 72,
        "strengths": [
            "Clear Python and Docker experience",
            "Relevant academic projects",
        ],
        "weaknesses": ["Experience section lacks quantified impact"],
        "missing_skills": ["cloud platforms (AWS/GCP)", "CI/CD tooling"],
        "suggestions": [
            "Add measurable outcomes to project descriptions",
            "Mention any security-related coursework or CTFs",
        ],
    }
    prompt = prompts.analyze_prompt(req.cv.model_dump_json())
    return await _run_model(prompt, mock_response, AnalyzeResponse, "analyze")


@app.post("/ai/cv/analyze/stream", tags=["cv"])
async def analyze_cv_stream(req: AnalyzeRequest):
    """
    Streaming variant: emits text chunks as the model generates them.

    Consume from the frontend with fetch + a ReadableStream reader
    (EventSource won't work here since this is a POST).
    """
    prompt = prompts.analyze_prompt(req.cv.model_dump_json())

    async def chunks():
        try:
            async for piece in stream_generate(prompt):
                yield piece
        except OllamaUnavailable as exc:
            # Headers are already sent by this point, so a status code
            # change isn't possible — surface the failure in-band.
            logger.error("[analyze/stream] Ollama unavailable: %s", exc)
            yield "\n[error] AI model unavailable."

    return StreamingResponse(chunks(), media_type="text/plain")


@app.post("/ai/cv/improve", response_model=ImproveResponse, tags=["cv"])
async def improve_section(req: ImproveRequest):
    mock_response = {
        "original": req.content,
        "suggested": f"{req.content} (rewritten for clarity and impact — mock output)",
        "explanation": "Mock response — set MOCK_MODE=false to get real suggestions.",
    }
    prompt = prompts.improve_prompt(req.section, req.content)
    return await _run_model(prompt, mock_response, ImproveResponse, "improve")


@app.post("/ai/cv/skills", response_model=SkillsExtractResponse, tags=["cv"])
async def extract_skills(req: SkillsExtractRequest):
    mock_response = {
        "skills": [
            {"name": "Python", "category": "programming", "confidence": 0.95},
            {"name": "Docker", "category": "infrastructure", "confidence": 0.90},
            {"name": "Network security", "category": "security", "confidence": 0.70},
        ]
    }
    prompt = prompts.skills_extract_prompt(req.cv.model_dump_json())
    return await _run_model(prompt, mock_response, SkillsExtractResponse, "skills")


@app.post("/ai/recommend", response_model=RecommendResponse, tags=["matching"])
async def recommend(req: RecommendRequest):
    """
    Deterministic — no LLM call. See matching.py for the scoring logic
    and the upgrade path to embeddings.
    """
    recommendations = rank_internships(req.student, req.internships)
    return RecommendResponse(recommendations=recommendations)
