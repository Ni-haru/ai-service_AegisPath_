"""
AI service entrypoint.

Run it from the folder that *contains* `app/`:

    uvicorn app.main:app --reload --port 8001

Running it from inside `app/` gives "Could not import module 'app.main'",
which looks like a 404 but is an import error — check your working
directory first.
"""

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import settings
from .models import (
    AnalyzeRequest, AnalyzeResponse,
    ImproveRequest, ImproveResponse,
    SkillsExtractRequest, SkillsExtractResponse,
    RecommendRequest, RecommendResponse,
)
from . import prompts
from .matching import rank_internships
from .ollama_client import (
    generate_json, check_model, check_health, stream_generate,
    OllamaError, OllamaUnavailable, OllamaModelNotFound,
    OllamaTimeout, OllamaBadOutput,
)

logging.basicConfig(
    level=settings.LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ai-service")

@asynccontextmanager
async def lifespan(_: FastAPI):
    """
    Log dependency state once at boot instead of failing silently later.

    Deliberately does NOT crash on a missing model — the service still
    serves /health and /docs so you can see *why* it isn't ready.
    """
    logger.info(
        "%s v%s starting — mode=%s host=%s model=%s",
        settings.SERVICE_NAME, settings.VERSION,
        "mock" if settings.MOCK_MODE else "ollama",
        settings.OLLAMA_HOST, settings.OLLAMA_MODEL,
    )
    ready, reason = await check_model()
    (logger.info if ready else logger.warning)("Readiness: %s", reason)
    yield


app = FastAPI(
    title="AI Service",
    version=settings.VERSION,
    lifespan=lifespan,
    description="CV analysis and internship recommendation, backed by a self-hosted LLM.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus /metrics for the DevOps module. Optional import so the
# service still boots if the package isn't installed yet.
try:
    from prometheus_fastapi_instrumentator import Instrumentator

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
except ImportError:  # pragma: no cover
    logger.warning("prometheus-fastapi-instrumentator not installed — /metrics disabled")


# ---------------------------------------------------------------- routes

@app.get("/", tags=["meta"])
def root():
    """
    Service index.

    Without this, GET / returns {"detail":"Not Found"} on a perfectly
    healthy service — the most common false alarm when testing by hand.
    """
    return {
        "service": settings.SERVICE_NAME,
        "version": settings.VERSION,
        "mode": "mock" if settings.MOCK_MODE else "ollama",
        "docs": "/docs",
        "endpoints": _route_list(),
    }


@app.get("/health", tags=["meta"])
def health():
    """Liveness: is the process up? Cheap, no external calls."""
    return {"status": "ok", "service": settings.SERVICE_NAME, "version": settings.VERSION}


@app.get("/health/ready", tags=["meta"])
async def readiness():
    """
    Readiness: can this service actually serve traffic right now?

    In real mode this checks the model is pulled. Returns 503 when it
    isn't, so docker-compose and Prometheus see the problem instead of
    every request failing one by one.
    """
    # Two questions, two checks: is Ollama reachable at all, and is the
    # model I need actually pulled? Different fixes, so report separately.
    if not await check_health():
        return JSONResponse(status_code=503, content={
            "ready": False,
            "reason": f"cannot reach Ollama at {settings.OLLAMA_HOST}",
            "mock_mode": settings.MOCK_MODE,
            "ollama_host": settings.OLLAMA_HOST,
            "model": settings.OLLAMA_MODEL,
        })

    ready, reason = await check_model()
    body = {
        "ready": ready,
        "reason": reason,
        "mock_mode": settings.MOCK_MODE,
        "ollama_host": settings.OLLAMA_HOST,
        "model": settings.OLLAMA_MODEL,
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)


@app.post("/ai/cv/analyze", response_model=AnalyzeResponse, tags=["cv"])
async def analyze_cv(req: AnalyzeRequest):
    data = await _call_model(prompts.build_analyze_prompt(req.cv), "analyze")
    return _validate(AnalyzeResponse, data)


@app.post("/ai/cv/improve", response_model=ImproveResponse, tags=["cv"])
async def improve_cv(req: ImproveRequest):
    prompt = prompts.build_improve_prompt(req.section, req.content, req.target_role)
    data = await _call_model(prompt, "improve")
    return _validate(ImproveResponse, data)


@app.post("/ai/cv/skills", response_model=SkillsExtractResponse, tags=["cv"])
async def extract_skills(req: SkillsExtractRequest):
    data = await _call_model(prompts.build_skills_prompt(req.cv), "skills")
    return _validate(SkillsExtractResponse, data)


@app.post("/ai/cv/analyze/stream", tags=["cv"])
async def analyze_cv_stream(req: AnalyzeRequest):
    """
    Token-by-token analysis, for the 'typing' effect on the frontend.

    Errors are surfaced IN BAND, not as a status code. Once streaming
    starts the HTTP status and headers are already on the wire, so a
    later failure cannot be reported as a 503 — the only honest option
    is to emit an error event in the stream itself and let the client
    handle it.
    """
    prompt = prompts.build_analyze_prompt(req.cv)

    async def event_stream():
        try:
            async for chunk in stream_generate(prompt):
                if chunk:
                    yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        except OllamaError as exc:
            logger.warning("Stream failed mid-flight: %s", exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        else:
            yield "data: {\"done\": true}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/ai/recommend", response_model=RecommendResponse, tags=["recommend"])
async def recommend(req: RecommendRequest):
    """Deterministic skill-overlap scoring — no LLM call, so no LLM failure modes."""
    return RecommendResponse(recommendations=rank_internships(req.student, req.internships))


# ------------------------------------------------------------- internals

def _route_list() -> list[str]:
    seen = []
    for r in app.routes:
        path = getattr(r, "path", None)
        methods = getattr(r, "methods", None) or set()
        if not path or path.startswith("/openapi"):
            continue
        for m in sorted(methods - {"HEAD", "OPTIONS"}):
            entry = f"{m} {path}"
            if entry not in seen:
                seen.append(entry)
    return sorted(seen)


async def _call_model(prompt: str, mock_key: str) -> dict:
    """Translate every Ollama failure into a status code the caller can act on."""
    try:
        return await generate_json(prompt, mock_key)
    except OllamaModelNotFound as exc:
        # 503, not 500: the service is fine, the dependency isn't ready.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaTimeout as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except OllamaBadOutput as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except OllamaError as exc:
        logger.exception("Unexpected Ollama failure")
        raise HTTPException(status_code=502, detail="Upstream model error") from exc


def _validate(model_cls, data: dict):
    """
    Model output is untrusted. Validate against our schema, and on failure
    log the details but return a generic message — a malicious CV must not
    be able to make the model echo text back to the caller.
    """
    try:
        return model_cls.model_validate(data)
    except Exception as exc:
        logger.error("Model output failed %s validation: %s", model_cls.__name__, exc)
        raise HTTPException(status_code=502, detail="Model returned an unexpected shape")


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """
    A 404 that tells you what *does* exist.

    Saves the team from guessing whether they typed the path wrong, hit
    the wrong port, or the service is genuinely broken.
    """
    if exc.status_code == 404:
        return JSONResponse(
            status_code=404,
            content={
                "error": "route_not_found",
                "message": f"No route for {request.method} {request.url.path}",
                "hint": "Paths are case-sensitive and CV endpoints are POST, not GET. See /docs.",
                "available_routes": _route_list(),
            },
        )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})