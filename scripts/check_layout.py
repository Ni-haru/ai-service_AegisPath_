#!/usr/bin/env python3
"""
Verify every file is where it belongs.

    python3 scripts/check_layout.py

Catches the mistakes that produce confusing stack traces:

  * a module saved under the wrong name (config.py holding prompts.py)
  * a test file saved into app/ instead of tests/
  * a module referenced by an import but never saved at all

Each of those surfaces as an ImportError several layers deep, naming a
symptom rather than the cause. This names the cause in one line.

Runs in under a second with no dependencies, so it is worth making a
reflex after saving any downloaded file — before pytest, before docker.
"""

import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = ROOT / "app"
TESTS = ROOT / "tests"

# A distinctive symbol each module must define. Presence of the file is
# not enough — this is what catches two files swapped under each other's
# names, which a simple existence check would happily pass.
EXPECTED_APP_MODULES = {
    "config.py":        "Settings",
    "models.py":        "CVData",
    "prompts.py":       "SAFETY_PREFIX",
    "ollama_client.py": "generate_json",
    "main.py":          "app",
    "matching.py":      "rank_internships",
    "ranking.py":       "rank_students",
    "rank_models.py":   "StudentRankItem",
    "targeted.py":      "compute_coverage",
    "jobsearch.py":     "search_jobs",
    "postcheck.py":     "sanitize_analysis",
    "runtime.py":       "active_model",
    "fixtures.py":      "load_candidates",
    "scoring.py":       "score_cv",
    "injection.py":     "scan_cv",
    "evidence.py":      "evidence_breakdown",
        "ratelimit.py":     "RateLimiter",
    "entities.py":      "InternshipDetail",
    "fit.py":           "fit_breakdown",
    "observability.py": "configure_logging",
}

EXPECTED_RAG_MODULES = {
    "bm25.py": "BM25",
    "corpus.py": "Document",
    "embed.py": "EmbeddingCache",
    "ground.py": "Grounded",
    "retrieve.py": "Retrieved",
}


def top_level_names(path: pathlib.Path) -> set:
    """Module-level defs, classes and assignments. Never imports the file."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError) as exc:
        return {f"__unparseable__: {exc}"}

    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def find_elsewhere(symbol: str, skip: pathlib.Path) -> pathlib.Path | None:
    """
    Hunt the repo for a file defining `symbol`.

    A file saved to the wrong folder is far more common than one that was
    never downloaded, and 'it is MISSING' sends you to re-download when
    the file is already on disk one directory away.
    """
    for path in ROOT.rglob("*.py"):
        if path == skip or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if any(part in {"venv", ".venv", "node_modules"} for part in path.parts):
            continue
        if symbol in top_level_names(path):
            return path
    return None


def main() -> int:
    problems = []

    if not APP.is_dir():
        print(f"FAIL: no app/ directory at {ROOT}")
        return 1

    rag = APP / "rag"
    if not rag.is_dir():
        problems.append("app/rag/ directory is missing")
    else:
        for filename, symbol in EXPECTED_RAG_MODULES.items():
            path = rag / filename
            if not path.exists():
                problems.append(f"app/rag/{filename} is missing")
                continue
            names = top_level_names(path)
            bad = [n for n in names if n.startswith("__unparseable__")]
            if bad:
                problems.append(f"app/rag/{filename} does not parse — {bad[0]}")
            elif symbol not in names:
                problems.append(
                    f"app/rag/{filename} does not define '{symbol}'")

    # 1. every expected module exists and holds what its name promises
    for filename, symbol in EXPECTED_APP_MODULES.items():
        path = APP / filename
        if not path.exists():
            found = find_elsewhere(symbol, path)
            if found:
                rel = found.relative_to(ROOT)
                problems.append(
                    f"app/{filename} is missing, but '{symbol}' is defined in {rel} "
                    f"— move it: mv {rel} app/{filename}")
            else:
                problems.append(
                    f"app/{filename} is MISSING and not found anywhere in the repo "
                    f"— it needs downloading. Imports of it fail with "
                    f"'No module named app.{filename[:-3]}'")
            continue

        names = top_level_names(path)
        bad = [n for n in names if n.startswith("__unparseable__")]
        if bad:
            problems.append(f"app/{filename} does not parse — {bad[0]}")
        elif symbol not in names:
            # Work out what it actually looks like, to name the swap.
            actual = next((f"app/{other}" for other, sym in EXPECTED_APP_MODULES.items()
                           if other != filename and sym in names), None)
            hint = f" — its contents look like {actual}" if actual else ""
            problems.append(
                f"app/{filename} does not define '{symbol}'{hint}. "
                f"Wrong content saved under this name?")

    # 2. no test files hiding in app/
    for stray in APP.glob("test_*.py"):
        problems.append(
            f"app/{stray.name} is a test file in the wrong folder — "
            f"move it: mv app/{stray.name} tests/{stray.name}")

    # 3. no app modules hiding in tests/
    if TESTS.is_dir():
        for path in TESTS.glob("*.py"):
            if path.name.startswith("test_") or path.name == "conftest.py" \
                    or path.name == "__init__.py":
                continue
            if path.name in EXPECTED_APP_MODULES:
                problems.append(
                    f"tests/{path.name} belongs in app/ — "
                    f"move it: mv tests/{path.name} app/{path.name}")

    # 4. every relative import in app/ resolves to a real file
    for path in sorted(APP.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                rel = (node.module or "").replace(".", "/")
                target = base / f"{rel}.py"
                if not target.exists():
                    target = base / rel / "__init__.py"
                if not target.exists():
                    problems.append(
                        f"{path.relative_to(ROOT)} imports "
                        f"'{'.' * node.level}{node.module or ''}' but "
                        f"{target.relative_to(ROOT)} does not exist")

    if problems:
        print(f"\n{len(problems)} layout problem(s):\n")
        for p in dict.fromkeys(problems):      # dedupe, keep order
            print(f"  - {p}")
        print()
        return 1

    total_modules = len(EXPECTED_APP_MODULES) + len(EXPECTED_RAG_MODULES)
    print(f"Layout OK — {total_modules} modules, all imports resolve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())