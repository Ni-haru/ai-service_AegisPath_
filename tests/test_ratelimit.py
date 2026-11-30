"""
Rate limiting tests.

All of them use a fake clock. A rate-limit suite built on time.sleep is
slow and flaky, and a flaky suite gets deleted.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ratelimit import RateLimiter, Bucket, client_key, set_limiter, get_limiter
from app.config import settings

client = TestClient(app)

@pytest.fixture(autouse=True)
def rate_limiting_on(monkeypatch):
    """Re-enable it for this file only. Module autouse runs after conftest's."""
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    yield
    set_limiter(None)

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


# @pytest.fixture(autouse=True)
# def clean_limiter():
#     """Never leak a limiter between tests — order-dependent 429s are the worst flake."""
#     yield
#     set_limiter(None)


# ---------------- the bucket ----------------

def test_bucket_allows_up_to_capacity_then_refuses(clock):
    b = Bucket(capacity=3, refill_per_sec=3 / 60, now=clock())
    assert [b.take(clock())[0] for _ in range(3)] == [True, True, True]
    allowed, retry = b.take(clock())
    assert allowed is False
    assert retry > 0


def test_bucket_refills_continuously_not_in_windows(clock):
    """
    A fixed window lets a caller spend the whole budget at 59s and the
    next at 61s. Continuous refill is the point of using a bucket.
    """
    b = Bucket(capacity=60, refill_per_sec=1.0, now=clock())
    for _ in range(60):
        b.take(clock())
    assert b.take(clock())[0] is False

    clock.advance(1.0)                 # one token, not sixty
    assert b.take(clock())[0] is True
    assert b.take(clock())[0] is False


def test_bucket_never_exceeds_capacity_after_a_long_idle(clock):
    b = Bucket(capacity=5, refill_per_sec=1.0, now=clock())
    clock.advance(10_000)
    assert sum(b.take(clock())[0] for _ in range(50)) == 5


def test_retry_after_is_never_zero_or_negative(clock):
    b = Bucket(capacity=1, refill_per_sec=1 / 60, now=clock())
    b.take(clock())
    _, retry = b.take(clock())
    assert retry > 0


# ---------------- the limiter ----------------

def test_keys_do_not_share_a_budget(clock):
    limiter = RateLimiter(rpm=2, model_rpm=10, time_fn=clock)
    assert limiter.check("ip:1.1.1.1", "/ai/recommend").allowed
    assert limiter.check("ip:1.1.1.1", "/ai/recommend").allowed
    assert limiter.check("ip:1.1.1.1", "/ai/recommend").allowed is False
    assert limiter.check("ip:2.2.2.2", "/ai/recommend").allowed is True


def test_model_endpoints_have_their_own_tighter_budget(clock):
    limiter = RateLimiter(rpm=100, model_rpm=2, time_fn=clock)
    assert limiter.check("k", "/ai/cv/analyze").allowed
    assert limiter.check("k", "/ai/cv/analyze").allowed
    d = limiter.check("k", "/ai/cv/analyze")
    assert d.allowed is False
    assert d.bucket == "model"


def test_deterministic_endpoints_are_not_charged_the_model_budget(clock):
    """
    /ai/recommend never touches Ollama. Throttling it at generation
    rates would punish the fast path for the slow one.
    """
    limiter = RateLimiter(rpm=100, model_rpm=1, time_fn=clock)
    limiter.check("k", "/ai/cv/analyze")                      # spends the model token
    for _ in range(20):
        assert limiter.check("k", "/ai/recommend").allowed


def test_a_rejected_request_does_not_spend_the_general_budget(clock):
    """
    A client that respects Retry-After must not lose budget for
    requests it never got to make.
    """
    limiter = RateLimiter(rpm=10, model_rpm=1, time_fn=clock)
    limiter.check("k", "/ai/cv/analyze")
    for _ in range(5):
        assert limiter.check("k", "/ai/cv/analyze").allowed is False
    # 10 general tokens, 1 spent by the successful model call.
    allowed = sum(limiter.check("k", "/ai/recommend").allowed for _ in range(9))
    assert allowed == 9


def test_streaming_and_for_job_share_the_analyze_model_budget(clock):
    limiter = RateLimiter(rpm=100, model_rpm=2, time_fn=clock)
    assert limiter.check("k", "/ai/cv/analyze").allowed
    assert limiter.check("k", "/ai/cv/analyze/stream").allowed
    assert limiter.check("k", "/ai/cv/analyze/for-job").allowed is False


def test_health_and_metrics_are_never_limited():
    for path in ("/health", "/health/ready", "/metrics"):
        assert RateLimiter.is_exempt(path)
    assert RateLimiter.is_exempt("/ui/company")
    assert not RateLimiter.is_exempt("/ai/recommend")


def test_idle_keys_are_evicted(clock):
    limiter = RateLimiter(rpm=10, model_rpm=5, time_fn=clock,
                          idle_eviction_sec=60, max_keys=3)
    for i in range(5):
        limiter.check(f"k{i}", "/ai/recommend")
    clock.advance(600)
    limiter.check("fresh", "/ai/recommend")
    assert len(limiter._general) <= 3


# ---------------- client identity ----------------

class _Req:
    def __init__(self, headers=None, host="9.9.9.9"):
        self.headers = headers or {}
        self.client = type("C", (), {"host": host})()


def test_api_key_beats_address():
    assert client_key(_Req({"x-api-key": "abc"})) == "key:abc"


def test_api_key_cannot_impersonate_an_address():
    """Without the prefix, `X-API-Key: 1.2.3.4` shares a bucket with that IP."""
    assert client_key(_Req({"x-api-key": "1.2.3.4"})) != client_key(_Req(host="1.2.3.4"))


def test_forwarded_header_is_ignored_unless_proxies_are_trusted(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "TRUST_PROXY_HEADERS", False, raising=False)
    assert client_key(_Req({"x-forwarded-for": "1.2.3.4"})) == "ip:9.9.9.9"

    monkeypatch.setattr(settings, "TRUST_PROXY_HEADERS", True, raising=False)
    assert client_key(_Req({"x-forwarded-for": "1.2.3.4, 5.6.7.8"})) == "ip:1.2.3.4"


def test_missing_client_does_not_crash():
    req = _Req()
    req.client = None
    assert client_key(req) == "ip:unknown"


# ---------------- end to end ----------------

def test_429_carries_retry_after_and_limit_headers(clock):
    set_limiter(RateLimiter(rpm=2, model_rpm=2, time_fn=clock))
    payload = {"student": {"skills": ["Python"]}, "internships": []}

    client.post("/ai/recommend", json=payload)
    client.post("/ai/recommend", json=payload)
    resp = client.post("/ai/recommend", json=payload)

    assert resp.status_code == 429
    assert int(resp.headers["Retry-After"]) >= 1
    assert resp.headers["X-RateLimit-Limit"] == "2"
    assert resp.headers["X-RateLimit-Remaining"] == "0"


def test_successful_responses_also_carry_the_headers(clock):
    set_limiter(RateLimiter(rpm=5, model_rpm=5, time_fn=clock))
    resp = client.post("/ai/recommend",
                       json={"student": {"skills": []}, "internships": []})
    assert resp.status_code == 200
    assert resp.headers["X-RateLimit-Remaining"] == "4"


def test_the_budget_comes_back_after_waiting(clock):
    set_limiter(RateLimiter(rpm=60, model_rpm=60, time_fn=clock))
    payload = {"student": {"skills": ["Python"]}, "internships": []}
    for _ in range(60):
        client.post("/ai/recommend", json=payload)
    assert client.post("/ai/recommend", json=payload).status_code == 429

    clock.advance(2.0)
    assert client.post("/ai/recommend", json=payload).status_code == 200


def test_health_is_reachable_while_the_limit_is_exhausted(clock):
    """
    The failure this prevents: the healthcheck gets 429'd, Docker
    restarts the container, on exactly the busy minute you needed it up.
    """
    set_limiter(RateLimiter(rpm=1, model_rpm=1, time_fn=clock))
    client.post("/ai/recommend", json={"student": {"skills": []}, "internships": []})
    for _ in range(10):
        assert client.get("/health").status_code == 200


def test_limiting_can_be_switched_off(monkeypatch, clock):
    from app.config import settings

    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    set_limiter(RateLimiter(rpm=1, model_rpm=1, time_fn=clock))
    payload = {"student": {"skills": []}, "internships": []}
    for _ in range(5):
        assert client.post("/ai/recommend", json=payload).status_code == 200


def test_limiter_is_built_from_settings_by_default():
    from app.config import settings

    set_limiter(None)
    limiter = get_limiter()
    assert limiter.rpm == settings.RATE_LIMIT_RPM
    assert limiter.model_rpm == settings.RATE_LIMIT_MODEL_RPM


# ---------------- model calls the path list used to miss ----------------
#
# /ai/rag/ask (embedding + generation) and /ai/rank/students with
# explain_top (one generation) both reach Ollama, but were charged to the
# general bucket only — 60/min of model calls instead of 10.

RAG = {"question": "Which internships need Docker?",
       "documents": [{"id": 1, "title": "Backend", "required_skills": ["Docker"]}]}

RANK = {"internship": {"id": 1, "title": "t", "required_skills": ["python"]},
        "students": [{"id": 1, "skills": ["python"]}]}

SKILLS = {"cv": {"skills": ["python"]}}


def test_rag_is_charged_the_model_budget(clock):
    limiter = RateLimiter(rpm=100, model_rpm=2, time_fn=clock)
    assert limiter.check("k", "/ai/rag/ask").allowed
    assert limiter.check("k", "/ai/rag/ask").allowed
    d = limiter.check("k", "/ai/rag/ask")
    assert d.allowed is False
    assert d.bucket == "model"


def test_rag_endpoint_returns_429_on_the_model_bucket(clock):
    set_limiter(RateLimiter(rpm=100, model_rpm=1, time_fn=clock))
    assert client.post("/ai/rag/ask", json=RAG).status_code == 200
    r = client.post("/ai/rag/ask", json=RAG)
    assert r.status_code == 429
    assert r.headers["X-RateLimit-Bucket"] == "model"


def test_take_model_charges_only_the_model_bucket(clock):
    limiter = RateLimiter(rpm=1, model_rpm=2, time_fn=clock)
    assert limiter.take_model("k").allowed
    assert limiter.take_model("k").allowed
    d = limiter.take_model("k")
    assert d.allowed is False and d.bucket == "model"
    # The single general token is still there.
    assert limiter.check("k", "/ai/recommend").allowed


def test_ranking_without_explanations_never_spends_the_model_budget(clock):
    set_limiter(RateLimiter(rpm=100, model_rpm=1, time_fn=clock))
    assert client.post("/ai/cv/skills", json=SKILLS).status_code == 200   # spends it
    for _ in range(5):
        r = client.post("/ai/rank/students", json=RANK)
        assert r.status_code == 200
        assert r.json()["explanations_unavailable"] is False


def test_ranking_explanations_are_charged_the_model_budget(clock):
    set_limiter(RateLimiter(rpm=100, model_rpm=1, time_fn=clock))
    body = client.post("/ai/rank/students", json={**RANK, "explain_top": 1}).json()
    assert body["ranked"][0]["reason"]                      # the mock reason
    # The explanation spent the only model token.
    assert client.post("/ai/cv/skills", json=SKILLS).status_code == 429


def _origin():
    if not settings.CORS_ORIGINS:
        pytest.skip("no CORS origins configured")
    return settings.CORS_ORIGINS[0]


# ---------------- CORS wraps the limiter ----------------
#
# The limiter used to run outside CORS. A 429 then had no
# Access-Control-Allow-Origin, so a browser hid it behind a CORS error,
# and every preflight OPTIONS spent a token from the model bucket.

def _preflight(path):
    return client.options(path, headers={
        "Origin": _origin(),
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})


def test_preflights_do_not_spend_the_model_budget(clock):
    set_limiter(RateLimiter(rpm=100, model_rpm=1, time_fn=clock))
    for _ in range(3):
        assert _preflight("/ai/cv/skills").status_code == 200
    # The single model token is still there for the real request.
    r = client.post("/ai/cv/skills", json=SKILLS, headers={"Origin": _origin()})
    assert r.status_code == 200


def test_a_429_is_readable_by_the_browser(clock):
    set_limiter(RateLimiter(rpm=1, model_rpm=1, time_fn=clock))
    payload = {"student": {"skills": []}, "internships": []}
    headers = {"Origin": _origin()}
    client.post("/ai/recommend", json=payload, headers=headers)
    r = client.post("/ai/recommend", json=payload, headers=headers)

    assert r.status_code == 429
    assert r.headers.get("access-control-allow-origin") in (_origin(), "*")
    exposed = r.headers.get("access-control-expose-headers", "").lower()
    assert "retry-after" in exposed
    assert "x-request-id" in r.headers           # request id still outermost


def test_successful_responses_expose_the_rate_limit_and_request_id_headers(clock):
    set_limiter(RateLimiter(rpm=5, model_rpm=5, time_fn=clock))
    r = client.post("/ai/recommend", json={"student": {"skills": []}, "internships": []},
                    headers={"Origin": _origin()})
    assert r.status_code == 200
    exposed = r.headers.get("access-control-expose-headers", "").lower()
    for name in ("x-request-id", "x-ratelimit-remaining", "x-ratelimit-bucket"):
        assert name in exposed


def test_an_origin_that_is_not_allowed_still_gets_no_cors_headers(clock):
    if "*" in settings.CORS_ORIGINS:
        pytest.skip("every origin is allowed in this environment")
    set_limiter(RateLimiter(rpm=5, model_rpm=5, time_fn=clock))
    r = client.post("/ai/recommend", json={"student": {"skills": []}, "internships": []},
                    headers={"Origin": "http://not-allowed.example"})
    assert r.status_code == 200
    assert "access-control-allow-origin" not in r.headers


def test_spent_model_budget_costs_the_explanations_not_the_ranking(clock):
    """A 429 here would throw away a correct ranking to refuse an optional extra."""
    set_limiter(RateLimiter(rpm=100, model_rpm=1, time_fn=clock))
    client.post("/ai/cv/skills", json=SKILLS)                 # spends it
    r = client.post("/ai/rank/students", json={**RANK, "explain_top": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["returned"] == 1
    assert body["explanations_unavailable"] is True
    assert body["ranked"][0]["reason"] is None