#!/usr/bin/env python3
"""
Detect what this machine can actually run, and write a matching .env.

    python scripts/setup_env.py            # detect + write .env
    python scripts/setup_env.py --dry-run  # show the decision, write nothing
    python scripts/setup_env.py --force    # overwrite an existing .env
    python scripts/setup_env.py --pull     # also pull the chosen model

The point is that the same repo runs on a laptop with no GPU, a laptop
with one, and a Colab tunnel, with no code edits — only .env changes.
`config.py` reads it, so nothing in app/ ever knows where it is.

Runs on stdlib only. A setup script that needs its own dependencies
installed first is not a setup script.
"""

import argparse
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"

# VRAM thresholds are conservative: a model needs headroom beyond its
# file size for the KV cache, and a model that swaps is slower than CPU.
GPU_LARGE = ("qwen2.5:7b", 11)   # needs ~5 GB weights + context
GPU_SMALL = ("llama3.2:3b", 5)
CPU_MODEL = "llama3.2:3b"


def sh(cmd: list) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return out.stdout.strip() if out.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def detect_os() -> str:
    if sys.platform == "darwin":
        return "macOS"
    if sys.platform.startswith("linux"):
        try:
            # WSL identifies itself in the kernel string.
            if "microsoft" in pathlib.Path("/proc/version").read_text().lower():
                return "WSL"
        except OSError:
            pass
        return "Linux"
    return platform.system() or "unknown"


def detect_gpu() -> tuple[bool, int, str]:
    """(has_gpu, vram_mb, name). Works in WSL2 when the NVIDIA driver is installed."""
    out = sh(["nvidia-smi", "--query-gpu=name,memory.total",
              "--format=csv,noheader,nounits"])
    if not out:
        return False, 0, ""
    first = out.splitlines()[0]
    try:
        name, mem = [p.strip() for p in first.split(",")]
        return True, int(mem), name
    except ValueError:
        return False, 0, ""


def ollama_installed() -> bool:
    return shutil.which("ollama") is not None


def ollama_running(host: str = "http://localhost:11434") -> bool:
    try:
        urllib.request.urlopen(f"{host}/api/tags", timeout=3)
        return True
    except Exception:
        return False


def pulled_models(host: str = "http://localhost:11434") -> list:
    try:
        raw = urllib.request.urlopen(f"{host}/api/tags", timeout=5).read()
        return [m.get("name", "") for m in json.loads(raw).get("models", [])]
    except Exception:
        return []


def choose(has_gpu: bool, vram_mb: int, has_ollama: bool) -> tuple[bool, str, str]:
    """Returns (mock_mode, model, why)."""
    if not has_ollama:
        return True, CPU_MODEL, (
            "Ollama is not installed, so mock mode is the only thing that "
            "runs. Everything except real model output works — the API, the "
            "tests, and the frontend all behave normally."
        )

    if has_gpu:
        gb = vram_mb / 1024
        model, need = GPU_LARGE
        if gb >= need:
            return False, model, f"{gb:.1f} GB of VRAM comfortably fits a 7B model."
        model, need = GPU_SMALL
        if gb >= need:
            return False, model, (
                f"{gb:.1f} GB of VRAM is enough for a 3B model but not a 7B one. "
                "Use the Colab notebook when you want 7B quality."
            )
        return False, CPU_MODEL, f"Only {gb:.1f} GB of VRAM — treating this as CPU."

    return False, CPU_MODEL, (
        "No GPU detected, so this runs on CPU. Expect roughly 5-15 s per "
        "request. Fine for correctness testing; use the Colab notebook for "
        "anything you are demoing."
    )


def render_env(mock: bool, model: str, host: str, compact: bool = False) -> str:
    return f"""# Written by scripts/setup_env.py — safe to edit by hand.
# Not committed: this describes THIS machine, not the project.

MOCK_MODE={str(mock).lower()}
OLLAMA_HOST={host}
OLLAMA_MODEL={model}

# No GPU detected: shorter prompts, because prompt evaluation is
# most of the request time on CPU. Set to false for better output
# once you are on a GPU.
COMPACT_PROMPTS={str(compact).lower()}

CORS_ORIGINS=http://localhost:3000
LOG_LEVEL=INFO
ENABLE_UI=true

# Pointing at a Colab/Kaggle tunnel instead? Change these two:
#   MOCK_MODE=false
#   OLLAMA_HOST=https://your-tunnel.trycloudflare.com
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="detect only, write nothing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing .env")
    ap.add_argument("--pull", action="store_true", help="also pull the chosen model")
    ap.add_argument("--host", default=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    args = ap.parse_args()

    os_name = detect_os()
    has_gpu, vram, gpu_name = detect_gpu()
    has_ollama = ollama_installed()
    running = ollama_running(args.host) if has_ollama else False
    has_docker = shutil.which("docker") is not None

    py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"\n  python       {py}")
    if sys.version_info >= (3, 14):
        print("               3.14+ needs pydantic>=2.12 and fastapi>=0.119.1.")
        print("               If pip tries to COMPILE pydantic-core, your pins are too old.")
        print("               Easiest fix: use Docker (make run) — host Python is irrelevant.")
    elif sys.version_info < (3, 10):
        print("               Too old — this project needs 3.10+. Use Docker instead.")
    print(f"  os           {os_name}")
    print(f"  gpu          {gpu_name + f' ({vram/1024:.1f} GB)' if has_gpu else 'none detected'}")
    print(f"  ollama       {'installed' if has_ollama else 'not installed'}"
          f"{' and running' if running else (' (not running)' if has_ollama else '')}")
    print(f"  docker       {'available' if has_docker else 'not available'}")

    mock, model, why = choose(has_gpu, vram, has_ollama)

    print(f"\n  -> MOCK_MODE={str(mock).lower()}  OLLAMA_MODEL={model}")
    print(f"     {why}\n")

    if running:
        have = pulled_models(args.host)
        base = model.split(":")[0]
        if not any(m.split(":")[0] == base for m in have):
            print(f"  Note: {model} is not pulled yet. Run:  ollama pull {model}")
            print(f"        (currently pulled: {', '.join(have) or 'nothing'})\n")

    if args.dry_run:
        print("  --dry-run: nothing written.\n")
        return 0

    if ENV_PATH.exists() and not args.force:
        print(f"  {ENV_PATH.name} already exists. Re-run with --force to overwrite.\n")
        return 0

    ENV_PATH.write_text(render_env(mock, model, args.host, compact=not has_gpu))
    print(f"  Wrote {ENV_PATH.relative_to(ROOT)}\n")

    if args.pull and has_ollama:
        print(f"  Pulling {model} — this can take several minutes...\n")
        subprocess.run(["ollama", "pull", model])

    print("  Next:")
    print("    make dev        run the service")
    print("    make test       run the tests")
    if mock:
        print("\n  To get real model output later, either install Ollama")
        print("  (curl -fsSL https://ollama.com/install.sh | sh) and re-run")
        print("  this script, or use notebooks/ollama_gpu_server.ipynb and")
        print("  'make remote URL=...'.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())