"""
Configuration: every variable does what .env.example says, once.

Three bugs lived here, and `make check-config` passed through all of them:

  * .env.example carried an old block above the current one, with
    different values. The loader keeps the FIRST value, so copying it to
    .env gave a laptop the Docker-only OLLAMA_HOST.
  * RAG_CACHE_PATH was listed but hard-coded, and SLOW_REQUEST_SEC was
    read while the middleware used its own constant: two settings that
    did nothing.
  * the "config in effect" line was logged at shutdown, not at boot.

The audit-rule tests build small fake trees, so each rule is shown to
fail on the exact mistake it exists to catch.
"""

import json
import logging
import os
import pathlib
import subprocess
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app import config, observability
from app.config import settings
from app.main import app
from app.observability import KNOWN_ENV_VARS, audit_config

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _run(code: str, cwd: pathlib.Path, **env) -> str:
    """Run Python in a fresh process, with none of the service's variables inherited."""
    clean = {k: v for k, v in os.environ.items() if k not in KNOWN_ENV_VARS}
    clean.update(env)
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=clean,
                          capture_output=True, text=True, check=True).stdout.strip()


# ------------------------------------------------ bug 5: .env.example

def test_copying_env_example_gives_exactly_the_defaults(tmp_path):
    """
    `cp .env.example .env` must change nothing. The old file failed this:
    its first block set the Docker OLLAMA_HOST, MAX_ITEM_CHARS=2000 and
    MAX_INTERNSHIPS=200, and the first value is the one that wins.
    """
    dump = ("import json; from app.config import settings as s; "
            f"print(json.dumps({{n: getattr(s, n) for n in {KNOWN_ENV_VARS!r}}}))")

    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("")
    (tmp_path / "app" / "config.py").write_text((ROOT / "app" / "config.py").read_text())

    defaults = json.loads(_run(dump, tmp_path))
    (tmp_path / ".env").write_text((ROOT / ".env.example").read_text())
    from_example = json.loads(_run(dump, tmp_path))

    differing = {k: (defaults[k], from_example[k])
                 for k in defaults if defaults[k] != from_example[k]}
    assert not differing, f"default vs .env.example: {differing}"


# ------------------------------------- bug 6: settings that do nothing

def test_slow_request_threshold_comes_from_settings(monkeypatch, caplog):
    client = TestClient(app)

    def level_of_health_line():
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="ai-service.request"):
            client.get("/health")
        lines = [r for r in caplog.records
                 if r.name == "ai-service.request" and "GET /health" in r.getMessage()]
        assert lines, "no completion line logged"
        return lines[-1].levelno

    monkeypatch.setattr(settings, "SLOW_REQUEST_SEC", 0)       # everything is slow
    assert level_of_health_line() == logging.WARNING
    monkeypatch.setattr(settings, "SLOW_REQUEST_SEC", 10)
    assert level_of_health_line() == logging.INFO


def test_rag_cache_path_is_read_from_the_environment(tmp_path):
    target = tmp_path / "volume" / "vectors.json"
    out = _run("from app.rag.embed import EmbeddingCache; print(EmbeddingCache().path)",
               ROOT, RAG_CACHE_PATH=str(target))
    assert out == str(target)


def test_mock_data_dir_is_read_through_config(tmp_path):
    out = _run("import app.fixtures as f; print(f.MOCK_DATA_DIR)",
               ROOT, MOCK_DATA_DIR=str(tmp_path))
    assert out == str(tmp_path.resolve())


@pytest.mark.parametrize("raw,expected", [
    ("", ROOT / "default.json"),                        # unset → default
    ("data/cache.json", ROOT / "data" / "cache.json"),  # relative → project root
    ("/srv/cache.json", pathlib.Path("/srv/cache.json")),
])
def test_relative_paths_resolve_from_the_project_root(monkeypatch, raw, expected):
    """Same value from any working directory, and in Docker (WORKDIR /app)."""
    monkeypatch.setenv("AI_SERVICE_TEST_PATH", raw)
    assert config._path("AI_SERVICE_TEST_PATH", ROOT / "default.json") == str(expected)


def test_defaults_are_unchanged():
    """Making the paths configurable must not move them."""
    if "RAG_CACHE_PATH" in os.environ or "MOCK_DATA_DIR" in os.environ:
        pytest.skip("overridden in this environment")
    assert settings.RAG_CACHE_PATH == str(ROOT / "app" / "mock_data" / ".rag_cache.json")
    assert settings.MOCK_DATA_DIR == str(ROOT / "app" / "mock_data")


# ---------------------------------------- bug 7: logged at boot

def test_effective_config_is_logged_at_boot_not_at_shutdown():
    calls = []
    with patch("app.main.log_effective_config", lambda s, log: calls.append(s)):
        with TestClient(app):
            assert len(calls) == 1          # logged during startup
        assert len(calls) == 1              # and not again at shutdown


# ------------------------- the audit catches each mistake it exists for

@pytest.fixture
def only_foo(monkeypatch):
    monkeypatch.setattr(observability, "KNOWN_ENV_VARS", ["FOO"])


READS_FOO = 'import os\nclass Settings:\n    FOO = os.getenv("FOO", "1")\n'
USES_FOO = {"user.py": "from .config import settings\nx = settings.FOO\n"}


def _tree(tmp_path, config_py=READS_FOO, users=None, example="FOO=1\n"):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "config.py").write_text(config_py)
    for name, text in (USES_FOO if users is None else users).items():
        path = app_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (tmp_path / ".env.example").write_text(example)
    return app_dir


def test_audit_passes_a_clean_tree(tmp_path, only_foo):
    assert audit_config(_tree(tmp_path)) == []


def test_audit_accepts_a_commented_example(tmp_path, only_foo):
    """A commented line documents a variable without setting it."""
    assert audit_config(_tree(tmp_path, example="# FOO=/some/path\n")) == []


def test_audit_catches_a_duplicate_in_env_example(tmp_path, only_foo):
    problems = audit_config(_tree(tmp_path, example="FOO=old\nFOO=new\n"))
    assert any("FOO appears more than once" in p for p in problems)


def test_audit_catches_a_variable_nothing_reads(tmp_path, only_foo):
    problems = audit_config(_tree(tmp_path, example="FOO=1\nOLLAMA_TIMEOUT=60\n"))
    assert any("OLLAMA_TIMEOUT is in .env.example but the service never reads it" in p
               for p in problems)


def test_audit_catches_a_hard_coded_setting(tmp_path, only_foo):
    """The RAG_CACHE_PATH mistake: an attribute with the name, but no env read."""
    problems = audit_config(_tree(tmp_path, config_py='class Settings:\n    FOO = "/x"\n'))
    assert any("config.py never reads it from the environment" in p for p in problems)


def test_audit_catches_a_setting_nothing_uses(tmp_path, only_foo):
    """The SLOW_REQUEST_SEC mistake: read into settings, then ignored."""
    problems = audit_config(_tree(tmp_path, users={"user.py": "LIMIT = 10.0\n"}))
    assert any("nothing uses settings.FOO" in p for p in problems)


def test_audit_scans_subpackages_for_direct_env_reads(tmp_path, only_foo):
    users = {**USES_FOO, "rag/embed.py": 'import os\nx = os.getenv("FOO")\n'}
    problems = audit_config(_tree(tmp_path, users=users))
    assert any(p.startswith("rag/embed.py:2 reads the environment directly") for p in problems)
