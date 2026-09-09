#!/usr/bin/env python3
"""
Run the moderation evaluation set and report where it fails.

    python3 scripts/eval_moderation.py
    python3 scripts/eval_moderation.py --live          # against a running service
    python3 scripts/eval_moderation.py --verbose

Offline by default: it calls `decide()` directly with the model
categories recorded in each case, so it measures the RULE LAYER AND THE
DECISION TABLE, deterministically, with no model and no network. That
is the part that must never regress silently.

`--live` posts each case to /ai/moderate instead, which measures the
whole endpoint including whatever the model actually says. Expect it to
disagree with the recorded verdicts occasionally — that is information,
not a bug. A small model is not deterministic.

Why this exists: "we called Ollama and it gave us an answer" is not a
defensible claim. A named case set with expected verdicts is.
"""

import argparse
import json
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "app" / "mock_data" / "moderation" / "moderation_cases.json"

sys.path.insert(0, str(ROOT))


def load_cases() -> list:
    if not CASES.exists():
        print(f"No case file at {CASES}")
        raise SystemExit(1)
    return json.loads(CASES.read_text())


def offline(case: dict) -> dict:
    from app.moderation import decide

    v = decide(case["content"], case.get("model_categories", []))
    return {"action": v.action, "rule_hits": v.rule_hits,
            "categories": v.categories, "confidence": v.confidence,
            "review_required": v.review_required}


def live(case: dict, base: str) -> dict:
    payload = json.dumps({"content": case["content"],
                          "surface": case.get("surface", "other")}).encode()
    req = urllib.request.Request(f"{base}/ai/moderate", data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return {"action": f"HTTP {exc.code}", "rule_hits": [],
                "categories": [], "confidence": 0.0, "review_required": False}
    except OSError as exc:
        print(f"Cannot reach {base}: {exc}")
        raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--base", default="http://localhost:8001")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cases = load_cases()
    failures = []

    print(f"\n{len(cases)} cases — {'live ' + args.base if args.live else 'offline'}\n")

    for case in cases:
        got = live(case, args.base) if args.live else offline(case)
        want = case["expected_action"]
        missing = [r for r in case.get("expected_rules", [])
                   if r not in got.get("rule_hits", [])]
        ok = got["action"] == want and not missing

        mark = "pass" if ok else "FAIL"
        print(f"  {mark}  {case['id']:<28} {got['action']:<6} "
              f"(want {want})  rules={','.join(got.get('rule_hits', [])) or '-'}")
        if args.verbose:
            print(f"        categories={got.get('categories')} "
                  f"confidence={got.get('confidence')} "
                  f"review={got.get('review_required')}")
            if case.get("note"):
                print(f"        note: {case['note']}")
        if not ok:
            detail = f"got {got['action']}, want {want}"
            if missing:
                detail += f"; rules that did not fire: {missing}"
            failures.append((case["id"], detail))

    # Blocking clean content is the failure that loses users, so it is
    # reported separately from missing a scam.
    false_positives = [c["id"] for c in cases
                       if c["expected_action"] == "allow"
                       and (live(c, args.base) if args.live else offline(c))["action"] != "allow"]

    print(f"\n{len(cases) - len(failures)}/{len(cases)} passed, "
          f"{len(false_positives)} false positives on clean content\n")

    if failures:
        for name, detail in failures:
            print(f"  - {name}: {detail}")
        print()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())