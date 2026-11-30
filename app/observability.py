"""
Logging and configuration hygiene.

Two problems this solves, both discovered the same way — trying to
answer "why was that request slow?" from the logs and failing.

  1. **Nothing correlates.** `CV scored 62` and `Ollama timeout` are two
     lines with no way to tell whether they belong to the same request.
     A request id fixes that, and it has to come from the caller when
     the caller supplies one, or a trace stops at this service's edge.

  2. **Nothing records cost.** Latency per endpoint exists in Prometheus,
     but a histogram cannot tell you WHICH request took 90 seconds. One
     completion line per request can.

What is deliberately NOT logged: CV content, message content, the
prompt, or the model's output. Those are the user's, and a log file is
the easiest place in the system to leak them from. Ids, sizes, statuses
and durations are enough to debug with.
"""

import logging
import time
import uuid
from contextvars import ContextVar
from typing import Callable, List

from .config import settings

logger = logging.getLogger("ai-service.request")

# ContextVar, not a global: concurrent requests in the same worker each
# get their own value, and an async task inherits the one it was created
# under. A module-level variable would interleave ids between requests.
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


def current_request_id() -> str:
    return request_id_var.get()


class RequestIdFilter(logging.Filter):
    """
    Puts the id on every record, so existing log calls pick it up
    without being rewritten.

    This is why `configure_logging()` sets a format string containing
    %(request_id)s and installs this filter on the handler: the fifty
    `logger.info(...)` calls already in the codebase gain correlation
    without a single one of them changing.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = current_request_id()
        return True


FORMAT = "%(asctime)s %(levelname)s [%(request_id)s] %(name)s %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """
    Replaces the `logging.basicConfig` call in main.py.

    Idempotent: reloads under `uvicorn --reload` must not stack
    duplicate handlers, which is how one log line becomes four.
    """
    root = logging.getLogger()
    root.setLevel(level)

    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(FORMAT))
    handler.addFilter(RequestIdFilter())
    root.addHandler(handler)

    # Uvicorn installs its own access log, which duplicates the
    # completion line below without the request id. One or the other.
    logging.getLogger("uvicorn.access").disabled = True


# ------------------------------------------------------------ middleware

async def request_context_middleware(request, call_next):
    """
    Assign an id, time the request, log one completion line.

    Honours an inbound X-Request-ID so a trace started by the gateway or
    the frontend survives this hop, and echoes it back on the response
    so the caller can quote it in a bug report.
    """
    incoming = request.headers.get("x-request-id", "")
    # Bounded and stripped: this value goes into every log line, and an
    # attacker-supplied newline in a log line is log injection.
    rid = "".join(c for c in incoming if c.isalnum() or c in "-_")[:64] \
        or uuid.uuid4().hex[:12]
    token = request_id_var.set(rid)
    started = time.perf_counter()

    try:
        response = await call_next(request)
        status = response.status_code
    except Exception:
        # Log before re-raising, or the timing of a crashed request is
        # the one case with no line at all.
        elapsed = time.perf_counter() - started
        logger.exception("%s %s failed after %.0f ms",
                         request.method, request.url.path, elapsed * 1000)
        request_id_var.reset(token)
        raise

    elapsed = time.perf_counter() - started
    response.headers["X-Request-ID"] = rid

    # Slow is not an error, but it is the thing you go looking for, so it
    # gets its own level rather than hiding among the INFO lines. Read per
    # request from settings: a module-level copy is how this setting once
    # ended up ignored.
    log = logger.warning if elapsed >= settings.SLOW_REQUEST_SEC else logger.info
    log("%s %s -> %s in %.0f ms",
        request.method, request.url.path, status, elapsed * 1000)

    request_id_var.reset(token)
    return response


# ---------------------------------------------------------- config audit

# Every environment variable the service reads. The audit below checks
# that config.py is still the only place reading them, which is the rule
# that keeps deployment debuggable: one file to look at.
KNOWN_ENV_VARS: List[str] = [
    "MOCK_MODE",
    "OLLAMA_HOST", "OLLAMA_MODEL", "OLLAMA_CONNECT_TIMEOUT", "OLLAMA_READ_TIMEOUT",
    "MAX_LIST_ITEMS", "MAX_ITEM_CHARS", "MAX_CV_CHARS", "MAX_SECTION_CHARS",
    "MAX_INTERNSHIPS", "MAX_STUDENTS",
    "MAX_MODERATION_CHARS", "MAX_MODERATION_ITEMS",
    "MAX_RAG_DOCUMENTS", "MAX_RAG_QUESTION_CHARS", "RAG_CONTEXT_CHARS",
    "RAG_EMBED_MODEL", "RAG_EMBED_TIMEOUT", "RAG_CACHE_PATH",
    "RATE_LIMIT_ENABLED", "RATE_LIMIT_RPM", "RATE_LIMIT_MODEL_RPM",
    "TRUST_PROXY_HEADERS",
    "CORS_ORIGINS", "COMPACT_PROMPTS", "ENABLE_UI", "LOG_LEVEL",
    "SLOW_REQUEST_SEC",
    "MOCK_DATA_DIR",
]

# Modules allowed to read the environment directly, with the reason.
# Every entry here is debt: the rule exists so that `.env` is the single
# place a setting comes from, and each exception is somewhere that stops
# being true. Add to it only to unblock, and with a reason.
ALLOWED_DIRECT_ENV: dict = {
    # This module IS the auditor. Its own pattern strings and the
    # KNOWN_ENV_VARS list match the check, which is noise rather than a
    # finding.
    "observability.py": "the auditor cannot audit itself",
}


def audit_config(app_dir) -> List[str]:
    """
    Return complaints about configuration. Empty list means clean.

    Used by `scripts/check_config.py` and by a test, because "all env
    reading lives in config.py" is a rule that decays silently — one
    `os.getenv` in a route handler, and the value in .env stops being
    the value in effect.

    Every check here is one a real bug slipped past:

      * env reads outside config.py, in any module including app/rag/
      * config.py must read each variable BY NAME. A settings attribute
        that happens to share the name is not a read; RAG_CACHE_PATH
        was hard-coded that way and passed a plain substring check.
      * each setting must be used outside config.py. SLOW_REQUEST_SEC
        was read into settings while the middleware used its own copy.
      * .env.example must list each variable once, and nothing else. The
        loader keeps the FIRST value, so a stale duplicate block
        silently overrode the current one.
    """
    import pathlib
    import re

    problems: List[str] = []
    app_dir = pathlib.Path(app_dir)
    sources = {
        path.relative_to(app_dir).as_posix(): path.read_text()
        for path in sorted(app_dir.rglob("*.py"))
    }

    getenv = re.compile(r"os\.(getenv|environ)")
    for name, text in sources.items():
        if name == "config.py" or name in ALLOWED_DIRECT_ENV:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if getenv.search(line) and not line.strip().startswith("#"):
                problems.append(
                    f"{name}:{number} reads the environment directly — "
                    f"move it into config.py"
                )

    config_text = sources.get("config.py", "")
    users = "\n".join(text for name, text in sources.items() if name != "config.py")
    for name in KNOWN_ENV_VARS:
        if not re.search(rf"[\"']{name}[\"']", config_text):
            problems.append(
                f"{name} is documented but config.py never reads it from the environment")
        elif not re.search(
                rf"settings\.{name}\b|getattr\(\s*settings\s*,\s*[\"']{name}[\"']", users):
            problems.append(
                f"{name} is read into settings but nothing uses settings.{name}, "
                f"so setting it has no effect")

    example = app_dir.parent / ".env.example"
    if example.exists():
        listed = example.read_text()
        for name in KNOWN_ENV_VARS:
            if name not in listed:
                problems.append(f"{name} is missing from .env.example")

        keys = [line.split("=", 1)[0].strip() for line in listed.splitlines()
                if "=" in line and not line.lstrip().startswith("#")]
        for name in sorted({k for k in keys if keys.count(k) > 1}):
            problems.append(
                f"{name} appears more than once in .env.example — the loader "
                f"keeps the first value, so the later line is ignored")
        for name in sorted(set(keys) - set(KNOWN_ENV_VARS)):
            problems.append(f"{name} is in .env.example but the service never reads it")
    else:
        problems.append(".env.example does not exist")

    return problems


def log_effective_config(settings, log: Callable[[str], None]) -> None:
    """
    One line at boot with what is actually in effect.

    Secrets are not printed. There are none today, and the moment there
    is one this function is where it must be masked — writing it now is
    cheaper than remembering later.
    """
    log(
        "config: mode=%s model=%s rate=%s/%s rpm ui=%s compact_prompts=%s log=%s"
        % (
            "mock" if settings.MOCK_MODE else "ollama",
            settings.OLLAMA_MODEL,
            settings.RATE_LIMIT_RPM,
            settings.RATE_LIMIT_MODEL_RPM,
            settings.ENABLE_UI,
            settings.COMPACT_PROMPTS,
            settings.LOG_LEVEL,
        )
    )