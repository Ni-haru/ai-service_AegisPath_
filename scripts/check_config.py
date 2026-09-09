#!/usr/bin/env python3
"""
Check configuration hygiene.

    python3 scripts/check_config.py

Three rules, all of which decay silently:

  1. `config.py` is the ONLY module that reads the environment. One
     stray os.getenv in a route handler and the value in .env stops
     being the value in effect — with no error, just a setting that
     does not apply.
  2. Every variable the service reads appears in `config.py`.
  3. Every variable appears in `.env.example`, so a new teammate can
     see what exists without grepping the source.

Sibling of check_layout.py: fast, dependency-free, and worth making a
reflex before docker.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.observability import KNOWN_ENV_VARS, audit_config  # noqa: E402


def main() -> int:
    problems = audit_config(ROOT / "app")

    if not problems:
        print(f"Config OK — {len(KNOWN_ENV_VARS)} variables, "
              f"all read in config.py and listed in .env.example.")
        return 0

    print(f"\n{len(problems)} configuration problem(s):\n")
    for problem in problems:
        print(f"  - {problem}")
    print("\nFix by adding the variable to config.py and .env.example, or by "
          "removing it from KNOWN_ENV_VARS in app/observability.py if it is "
          "genuinely gone.\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())