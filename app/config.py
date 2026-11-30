"""
Single source of truth for runtime configuration.

Everything is env-driven so the same image runs locally (mock mode) and
in Docker (real Ollama) with no code change.

NOTE: the MAX_* limits are not decoration — `app/models.py` reads them
inside its Pydantic validators. Deleting one breaks every request that
touches a CV, so treat this file as part of the validation layer, not
just deployment config.
"""

import os
import pathlib


def _load_dotenv() -> None:
    """
    Read .env into the environment, without adding a dependency.

    Real environment variables always win: `MOCK_MODE=false make dev` and
    docker-compose `environment:` must override the file, or the same
    .env that helps you locally silently breaks the container.
    """
    path = pathlib.Path(__file__).resolve().parents[1] / ".env"
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)   # setdefault, not assignment


_load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _path(name: str, default: pathlib.Path) -> str:
    """
    A filesystem path. Relative values resolve from the project root, the
    folder holding .env, so the same value works from any working
    directory and in Docker, where the root is WORKDIR /app.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return str(default)
    path = pathlib.Path(raw).expanduser()
    return str(path if path.is_absolute() else _ROOT / path)


class Settings:
    SERVICE_NAME: str = "ai-service"
    VERSION: str = "0.3.1"

    # ---------- rag ----------
    #
    # Documents arrive per request, so this cap is what stands between a
    # caller and an unbounded embedding job.
    MAX_RAG_DOCUMENTS: int = _int("MAX_RAG_DOCUMENTS", 400)
    MAX_RAG_QUESTION_CHARS: int = _int("MAX_RAG_QUESTION_CHARS", 500)
    RAG_CONTEXT_CHARS: int = _int("RAG_CONTEXT_CHARS", 6000)

    RAG_EMBED_MODEL: str = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
    RAG_EMBED_TIMEOUT: int = _int("RAG_EMBED_TIMEOUT", 60)
    # Default anchored to this file, like the fixture directory, so
    # Docker's COPY puts it where the code looks for it. In a container
    # that path is the image layer and is lost on restart: point this at
    # a mounted volume to keep the vectors.
    RAG_CACHE_PATH: str = _path(
        "RAG_CACHE_PATH", _ROOT / "app" / "mock_data" / ".rag_cache.json")

    # ---------- mode ----------

    # Mock mode returns canned JSON instead of calling Ollama, so a
    # fresh clone runs with zero setup.
    MOCK_MODE: bool = _bool("MOCK_MODE", True)
    # Sample CVs and internships for the dev benches (fixtures.py).
    MOCK_DATA_DIR: str = _path("MOCK_DATA_DIR", _ROOT / "app" / "mock_data")

    # ---------- ollama ----------

    # In Docker this must be the *container name*, not localhost:
    # http://ollama:11434
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")

    # Separate connect vs read timeouts: a dead container should fail in
    # seconds, while a slow model legitimately needs minutes.
    OLLAMA_CONNECT_TIMEOUT: int = _int("OLLAMA_CONNECT_TIMEOUT", 5)
    OLLAMA_READ_TIMEOUT: int = _int("OLLAMA_READ_TIMEOUT", 120)

    # ---------- input limits (read by app/models.py) ----------
    #
    # Every field here ends up inside a prompt. Unbounded input means an
    # unbounded prompt: a blown context window and a very slow request
    # any caller can trigger repeatedly. That's a denial-of-service
    # vector specific to LLM endpoints, which is why these are enforced
    # by Pydantic before a single token reaches the model.

    MAX_LIST_ITEMS: int = _int("MAX_LIST_ITEMS", 50)          # per CV list
    MAX_ITEM_CHARS: int = _int("MAX_ITEM_CHARS", 1000)        # per list entry
    MAX_CV_CHARS: int = _int("MAX_CV_CHARS", 20000)           # whole CV
    MAX_SECTION_CHARS: int = _int("MAX_SECTION_CHARS", 5000)  # /ai/cv/improve
    MAX_INTERNSHIPS: int = _int("MAX_INTERNSHIPS", 100)       # per /ai/recommend
    MAX_STUDENTS: int = _int("MAX_STUDENTS", 500)             # per /ai/rank/students

    # Moderated text ends up inside a prompt like everything else, so
    # an unbounded message is an unbounded prompt.
    MAX_MODERATION_CHARS: int = _int("MAX_MODERATION_CHARS", 5000)
    MAX_MODERATION_ITEMS: int = _int("MAX_MODERATION_ITEMS", 50)

    # ---------- http ----------

    CORS_ORIGINS: list[str] = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
        if o.strip()
    ]

    # Drop the worked example from prompts. Saves ~40% of prompt tokens,
    # which on CPU is most of the request time — prompt evaluation
    # dominates when there is no GPU. Costs some output quality, so it
    # is off by default and setup_env.py enables it on CPU-only machines.
    COMPACT_PROMPTS: bool = _bool("COMPACT_PROMPTS", False)

    # Development test bench at /ui. Turn off anywhere externally reachable.
    ENABLE_UI: bool = _bool("ENABLE_UI", True)

    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

    # ---------- rate limiting ----------
    #
    # Ollama serves one request at a time by default, so a caller
    # looping /ai/cv/analyze does not slow the service down, it stops
    # it. MODEL_RPM is the one that matters; RPM is ordinary abuse
    # protection.
    RATE_LIMIT_ENABLED: bool = _bool("RATE_LIMIT_ENABLED", True)
    RATE_LIMIT_RPM: int = _int("RATE_LIMIT_RPM", 60)
    RATE_LIMIT_MODEL_RPM: int = _int("RATE_LIMIT_MODEL_RPM", 10)

    # Only turn this on behind a proxy you control. Trusting
    # X-Forwarded-For on an internet-facing service hands every client a
    # free bucket per forged header value — worse than no limiting,
    # because it looks like it is working.
    TRUST_PROXY_HEADERS: bool = _bool("TRUST_PROXY_HEADERS", False)

    SLOW_REQUEST_SEC: int = _int("SLOW_REQUEST_SEC", 10)

settings = Settings()
