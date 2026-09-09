import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def reset_settings():
    """
    Every test starts from a known config. Tests that flip MOCK_MODE
    off don't leak that into the next test.
    """
    original = settings.MOCK_MODE
    settings.MOCK_MODE = True
    yield
    settings.MOCK_MODE = original


@pytest.fixture
def real_mode():
    """Opt into MOCK_MODE=false for tests that exercise failure paths."""
    settings.MOCK_MODE = False
    yield
    settings.MOCK_MODE = True
from app.ratelimit import set_limiter


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    """
    Rate limiting off for every test except the ones testing it.

    The limiter is process-global, so without this the suite shares one
    budget: whichever tests run first spend it and everything after gets
    a 429. That failure looks like a broken endpoint and is not.
    """
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    set_limiter(None)
    yield
    set_limiter(None)