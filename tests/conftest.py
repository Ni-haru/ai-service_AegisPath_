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
