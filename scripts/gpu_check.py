#!/usr/bin/env python3
"""
GPU diagnostic — finds which layer is dropping the GPU.

    python3 scripts/gpu_check.py

A GPU has to survive four handoffs before Ollama uses it, and a failure
at any one looks identical from the outside: everything works, just
slowly. Checking them separately turns "why is it slow" into a single
named layer.

    1. host driver          nvidia-smi works on the machine
    2. docker runtime       the daemon can pass --gpus through
    3. inside container     nvidia-smi works in the ollama container
    4. ollama itself        `ollama ps` reports GPU, not CPU

Layer 4 is the one that matters and the one people skip: Ollama falls
back to CPU silently if it started before the GPU was available, so
layers 1-3 can all pass while inference still runs on CPU.

On WSL2 the driver is installed on the WINDOWS side, never inside the
distro. nvidia-smi working in PowerShell but not in WSL means the WSL
CUDA driver is missing.
"""

import pathlib
import shutil
import subprocess
import sys

OK, BAD, SKIP = "  ok  ", " FAIL ", " skip "


def sh(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return 1, ""


def say(state, name, detail=""):
    print(f"[{state}] {name}" + (f" — {detail}" if detail else ""))


def is_wsl() -> bool:
    try:
        return "microsoft" in pathlib.Path("/proc/version").read_text().lower()
    except OSError:
        return False


def main() -> int:
    print("\nGPU diagnostic\n")
    if is_wsl():
        print("  (WSL detected — the NVIDIA driver belongs on the Windows side)\n")

    problems = []

    # --- layer 1: host driver
    code, out = sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    host_gpu = code == 0 and out
    if host_gpu:
        say(OK, "1. host driver", out.splitlines()[0])
    else:
        say(BAD, "1. host driver", "nvidia-smi not available")
        problems.append(
            "No GPU on the host. On WSL2 install the NVIDIA CUDA driver for WSL "
            "on Windows (not inside the distro). No NVIDIA card at all? Use the "
            "Colab notebook and `make remote`."
        )

    # --- layer 2: docker can pass the GPU through
    if not shutil.which("docker"):
        say(SKIP, "2. docker runtime", "docker not installed")
    else:
        code, out = sh(["docker", "info"])
        if code != 0:
            say(BAD, "2. docker runtime", "docker daemon not responding")
            problems.append("Docker is installed but the daemon isn't running.")
        elif "nvidia" in out.lower():
            say(OK, "2. docker runtime", "nvidia runtime visible to the daemon")
        elif host_gpu:
            say(BAD, "2. docker runtime", "nvidia runtime NOT visible")
            problems.append(
                "Docker can't pass the GPU through — install the NVIDIA Container "
                "Toolkit, then restart the daemon. Without it `--gpus all` is refused."
            )
        else:
            say(SKIP, "2. docker runtime", "no host GPU to pass through")

    # --- layer 3: GPU visible inside the running ollama container
    container_running = False
    if shutil.which("docker"):
        code, out = sh(["docker", "ps", "--filter", "name=ollama", "--format", "{{.Names}}"])
        container_running = code == 0 and "ollama" in out

    if not container_running:
        say(SKIP, "3. inside container", "ollama container not running")
    else:
        code, out = sh(["docker", "exec", "ollama", "nvidia-smi", "-L"])
        if code == 0 and out:
            say(OK, "3. inside container", out.splitlines()[0][:60])
        else:
            say(BAD, "3. inside container", "no GPU inside the ollama container")
            problems.append(
                "The container was started without GPU access. Recreate it with "
                "`make run-gpu` (which passes --gpus all) — adding the flag later "
                "is not possible, the container must be recreated."
            )

    # --- layer 4: what Ollama is ACTUALLY using
    ps_out = None
    if container_running:
        code, ps_out = sh(["docker", "exec", "ollama", "ollama", "ps"])
        if code != 0:
            ps_out = None
    elif shutil.which("ollama"):
        code, ps_out = sh(["ollama", "ps"])
        if code != 0:
            ps_out = None

    if ps_out is None:
        say(SKIP, "4. ollama processor", "ollama not reachable")
        print("\n  Note: layer 4 only reports while a model is loaded. Send one")
        print("  request first, then re-run this within ~30 minutes.\n")
    elif "GPU" in ps_out.upper() and "CPU" not in ps_out.upper():
        say(OK, "4. ollama processor", "running on GPU")
    elif "CPU" in ps_out.upper():
        say(BAD, "4. ollama processor", "running on CPU — this is the slowness")
        problems.append(
            "Ollama is using CPU even though a GPU may exist. It falls back "
            "silently if it started before the GPU was available — restart the "
            "ollama container/process and send one request, then re-check."
        )
    else:
        say(SKIP, "4. ollama processor", "no model currently loaded")
        print("\n  Send one request first, then re-run — `ollama ps` is empty when")
        print("  no model is resident.\n")

    print()
    if problems:
        print("Problems found:\n")
        for i, p in enumerate(problems, 1):
            print(f"  {i}. {p}\n")
        print("If none of this is fixable on this machine, the fallback is the")
        print("Colab notebook: notebooks/ollama_gpu_server.ipynb, then")
        print("`make remote URL=... MODEL=qwen2.5:7b`.\n")
        return 1

    print("No GPU problems detected at the layers that could be checked.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())