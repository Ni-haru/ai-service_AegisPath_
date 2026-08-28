"""
Central configuration.

Everything is read from environment variables (injected by
docker-compose, or from .env in local dev). Settings live on a single
mutable object rather than as module-level constants so tests can
override them cleanly without re-importing modules.
"""

import os


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


class Settings:
    def __init__(self) -> None:
        # --- Ollama ---
        self.OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")
        self.OLLAMA_TIMEOUT: float = float(_env_int("OLLAMA_TIMEOUT", 60))

        # Low temperature: we want structured, repeatable JSON, not
        # creative writing. Raise it only if output feels too rigid.
        self.OLLAMA_TEMPERATURE: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
        # Hard cap on generated tokens — stops a runaway model from
        # hanging the request.
        self.OLLAMA_NUM_PREDICT: int = _env_int("OLLAMA_NUM_PREDICT", 800)

        # --- Mode ---
        # MOCK_MODE=true  -> return canned fixtures, never call Ollama.
        # MOCK_MODE=false -> call Ollama for real; if it fails, return
        #                    503 rather than silently faking a result.
        self.MOCK_MODE: bool = _env_bool("MOCK_MODE", True)

        # --- CORS (the frontend runs on a different origin) ---
        self.CORS_ORIGINS: list[str] = [
            o.strip()
            for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
            if o.strip()
        ]

        # --- Input limits (DoS + context-window protection) ---
        self.MAX_LIST_ITEMS: int = _env_int("MAX_LIST_ITEMS", 50)
        self.MAX_ITEM_CHARS: int = _env_int("MAX_ITEM_CHARS", 2000)
        self.MAX_CV_CHARS: int = _env_int("MAX_CV_CHARS", 20000)
        self.MAX_SECTION_CHARS: int = _env_int("MAX_SECTION_CHARS", 5000)
        self.MAX_INTERNSHIPS: int = _env_int("MAX_INTERNSHIPS", 200)


settings = Settings()
