"""
Rate limiting.

The reason this endpoint set needs it more than an ordinary API does:
one POST to /ai/cv/analyze can occupy the model for a minute on CPU,
and Ollama serves one request at a time by default. A caller looping
that endpoint does not degrade the service, it stops it. The Pydantic
size limits already cap how expensive a SINGLE request can be; this
caps how many of them one caller gets.

Two buckets per client, because the two costs are unrelated:

  * a general bucket, for every request
  * a model bucket, for the endpoints that actually reach Ollama

/ai/recommend, /ai/jobs/search and /ai/rank/students touch the general
bucket only. They involve no model call, so throttling them at the same
rate as generation would punish the fast paths for the slow ones. The
one exception is /ai/rank/students with `explain_top > 0`, which does
call the model. The path cannot show that, so the handler charges the
model bucket itself through `take_model()`.

Token bucket rather than a fixed window: a fixed window lets a caller
send the whole minute's budget in the last second and the next minute's
in the first, which is the burst it was supposed to prevent. Bucket
refill is continuous.

In-memory and per-process ON PURPOSE, with the limitation stated in the
docs rather than hidden: with N uvicorn workers the effective limit is
N times the configured one. Redis is the fix, and it is not worth a
dependency for a service that runs one worker. What matters is that the
number is documented rather than discovered.
"""

import threading
import time
from typing import Callable, Dict, Optional, Tuple

# Never limited. A healthcheck that gets 429'd takes the container down
# on exactly the busy minute you needed it up, and a Prometheus scrape
# is not the traffic you are protecting against.
EXEMPT_PATHS: Tuple[str, ...] = ("/health", "/health/ready", "/metrics")

# Endpoints that reach Ollama. Matched by prefix, so /ai/cv/analyze also
# covers /ai/cv/analyze/stream and /ai/cv/analyze/for-job.
MODEL_PATHS: Tuple[str, ...] = (
    "/ai/cv/analyze",
    "/ai/cv/improve",
    "/ai/cv/skills",
    "/ai/moderate",
    # One embedding call and one generation per question.
    "/ai/rag/ask",
)


class Bucket:
    """One token bucket. Not thread-safe on its own — RateLimiter locks."""

    __slots__ = ("capacity", "refill_per_sec", "tokens", "updated")

    def __init__(self, capacity: float, refill_per_sec: float, now: float):
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self.tokens = capacity
        self.updated = now

    def take(self, now: float, cost: float = 1.0) -> Tuple[bool, float]:
        """(allowed, seconds until the next token) — never negative."""
        elapsed = max(0.0, now - self.updated)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.updated = now

        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0

        deficit = cost - self.tokens
        return False, deficit / self.refill_per_sec if self.refill_per_sec else 3600.0


class Decision:
    __slots__ = ("allowed", "retry_after", "bucket", "remaining", "limit")

    def __init__(self, allowed: bool, retry_after: float, bucket: str,
                 remaining: float, limit: int):
        self.allowed = allowed
        self.retry_after = retry_after
        self.bucket = bucket            # which limit was hit: general | model
        self.remaining = remaining
        self.limit = limit

    def headers(self) -> Dict[str, str]:
        h = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, int(self.remaining))),
            "X-RateLimit-Bucket": self.bucket,
        }
        if not self.allowed:
            # Ceil: telling a client to retry in 0 seconds guarantees a
            # second 429 and a retry storm.
            h["Retry-After"] = str(max(1, int(self.retry_after + 0.999)))
        return h


class RateLimiter:
    """
    Keyed token buckets with lazy eviction.

    `time_fn` is injectable so tests can advance the clock instead of
    sleeping. A rate-limit suite built on `time.sleep` is slow and
    flaky, and it is the first thing anyone deletes.
    """

    def __init__(self, rpm: int, model_rpm: int,
                 time_fn: Callable[[], float] = time.monotonic,
                 idle_eviction_sec: float = 900.0,
                 max_keys: int = 10_000):
        self.rpm = rpm
        self.model_rpm = model_rpm
        self._time = time_fn
        self._idle = idle_eviction_sec
        self._max_keys = max_keys
        self._general: Dict[str, Bucket] = {}
        self._model: Dict[str, Bucket] = {}
        self._lock = threading.Lock()

    # -- internals ---------------------------------------------------

    def _bucket(self, store: Dict[str, Bucket], key: str,
                rpm: int, now: float) -> Bucket:
        bucket = store.get(key)
        if bucket is None:
            bucket = Bucket(float(rpm), rpm / 60.0, now)
            store[key] = bucket
        return bucket

    def _evict(self, now: float) -> None:
        """
        Drop idle keys so a service under scan does not grow a dict per
        source address forever. An unbounded key store is a memory leak
        that only shows up in production.
        """
        for store in (self._general, self._model):
            if len(store) < self._max_keys:
                continue
            for key in [k for k, b in store.items() if now - b.updated > self._idle]:
                store.pop(key, None)

    @staticmethod
    def is_model_path(path: str) -> bool:
        return any(path.startswith(p) for p in MODEL_PATHS)

    @staticmethod
    def is_exempt(path: str) -> bool:
        return path in EXEMPT_PATHS or path.startswith("/ui")

    # -- api ---------------------------------------------------------

    def check(self, key: str, path: str) -> Decision:
        """
        Consume one token from the general bucket, and one from the
        model bucket if this path reaches Ollama.

        Order matters: the model bucket is checked FIRST, and nothing is
        consumed from the general bucket when it refuses. Charging a
        request that was rejected would make a client that respects
        Retry-After lose budget for requests it never got.
        """
        now = self._time()
        with self._lock:
            self._evict(now)

            if self.is_model_path(path):
                model_bucket = self._bucket(self._model, key, self.model_rpm, now)
                allowed, retry = model_bucket.take(now)
                if not allowed:
                    return Decision(False, retry, "model",
                                    model_bucket.tokens, self.model_rpm)

            general = self._bucket(self._general, key, self.rpm, now)
            allowed, retry = general.take(now)
            return Decision(allowed, retry, "general", general.tokens, self.rpm)

    def take_model(self, key: str) -> Decision:
        """
        Charge one token to the model bucket alone.

        For a handler that only knows inside the request whether it will
        call the model: /ai/rank/students does only when `explain_top` is
        set. The middleware has already charged the general bucket, so
        only the model bucket is touched here.
        """
        now = self._time()
        with self._lock:
            bucket = self._bucket(self._model, key, self.model_rpm, now)
            allowed, retry = bucket.take(now)
            return Decision(allowed, retry, "model", bucket.tokens, self.model_rpm)

    def reset(self) -> None:
        """Test helper. Never called by the app."""
        with self._lock:
            self._general.clear()
            self._model.clear()


# ------------------------------------------------------------- client key

def client_key(request) -> str:
    """
    Who is this request from?

    An API key when one is supplied, otherwise the address. Prefixed so
    an attacker cannot send `X-API-Key: 1.2.3.4` and share a bucket with
    someone else's address.

    X-Forwarded-For is honoured only when TRUST_PROXY_HEADERS is on.
    Trusting it unconditionally hands every client a free bucket per
    forged header value, which is worse than no limiting at all,
    because it looks like it is working.
    """
    from .config import settings

    api_key = request.headers.get("x-api-key")
    if api_key:
        return f"key:{api_key[:64]}"

    if getattr(settings, "TRUST_PROXY_HEADERS", False):
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return f"ip:{forwarded.split(',')[0].strip()[:64]}"

    client = getattr(request, "client", None)
    return f"ip:{getattr(client, 'host', None) or 'unknown'}"


_limiter: Optional[RateLimiter] = None


def get_limiter() -> RateLimiter:
    """Process-wide limiter, built from config on first use."""
    global _limiter
    if _limiter is None:
        from .config import settings
        _limiter = RateLimiter(settings.RATE_LIMIT_RPM, settings.RATE_LIMIT_MODEL_RPM)
    return _limiter


def set_limiter(limiter: Optional[RateLimiter]) -> None:
    """Test seam: install a limiter with a fake clock, or None to rebuild."""
    global _limiter
    _limiter = limiter