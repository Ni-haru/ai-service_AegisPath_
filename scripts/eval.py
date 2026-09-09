#!/usr/bin/env python3
"""
One evaluation harness for every AI feature in the service.

    python3 scripts/eval.py                 # all suites
    python3 scripts/eval.py --suite cv
    python3 scripts/eval.py --verbose

Replaces scripts/eval_moderation.py, which only covered one feature.
Same case files, one runner.

The claim this exists to support: "the AI works" is not defensible, and
"73 of 74 named cases pass, here is the one that does not and why" is.

Everything here is OFFLINE and DETERMINISTIC. Each suite tests a part
of the service that computes rather than generates — CV scoring, fit
ranking, the moderation rule layer and decision table. That is not a
gap in the harness, it is the architecture: those are the parts that
have a correct answer to test against. The generated prose has no
ground truth, and inventing one would be dressing up an opinion as a
metric.

Case files live in app/mock_data/eval/ and app/mock_data/moderation/.
"""

import argparse
import json
import pathlib
import sys
from typing import Callable, Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EVAL_DIR = ROOT / "app" / "mock_data" / "eval"
MODERATION_CASES = ROOT / "app" / "mock_data" / "moderation" / "moderation_cases.json"

PASS, FAIL = "pass", "FAIL"


class Result:
    def __init__(self, suite: str):
        self.suite = suite
        self.rows: List[Tuple[str, str, str]] = []      # status, id, detail
        self.metrics: Dict[str, float] = {}

    def add(self, ok: bool, case_id: str, detail: str = "") -> None:
        self.rows.append((PASS if ok else FAIL, case_id, detail))

    @property
    def failures(self) -> List[Tuple[str, str, str]]:
        return [r for r in self.rows if r[0] == FAIL]

    @property
    def passed(self) -> int:
        return len(self.rows) - len(self.failures)


def _load(path: pathlib.Path):
    if not path.exists():
        print(f"  (no case file at {path.relative_to(ROOT)} — suite skipped)")
        return None
    return json.loads(path.read_text())


# ------------------------------------------------------------------- cv

def suite_cv() -> Result:
    """
    CV scoring, tested by ORDERING rather than by absolute numbers.

    "This CV should score 62" bakes today's rubric into the case file,
    so every deliberate tuning change looks like a regression. "A CV
    with quantified outcomes must outscore the same CV without them" is
    the property the rubric actually promises, and it survives
    re-weighting.

    Absolute bands are used only where the rubric makes an absolute
    claim, e.g. an empty CV scoring near zero.
    """
    from app.models import CVData
    from app.scoring import score_cv

    result = Result("cv")
    cases = _load(EVAL_DIR / "cv_cases.json")
    if cases is None:
        return result

    for case in cases.get("ordering", []):
        better, _ = score_cv(CVData(**case["better"]))
        worse, _ = score_cv(CVData(**case["worse"]))
        ok = better > worse
        result.add(ok, case["id"], f"{better} vs {worse} — {case['why']}")

    for case in cases.get("bands", []):
        score, _ = score_cv(CVData(**case["cv"]))
        low, high = case.get("min", 0), case.get("max", 100)
        result.add(low <= score <= high, case["id"],
                   f"scored {score}, expected {low}-{high}")

    if result.rows:
        result.metrics["ordering properties held"] = round(
            result.passed / len(result.rows), 3)
    return result


# -------------------------------------------------------- recommendation

def suite_recommendation() -> Result:
    """
    Ranking quality: does the offer that should be first come first?

    Reported as top-1 accuracy and top-3 recall. Top-3 matters more than
    it looks — a student sees a list, not a single answer, and a
    ranker that puts the right job second is not broken.
    """
    from app.entities import InternshipDetail, StudentDetail
    from app.fit import fit_breakdown

    result = Result("recommendation")
    cases = _load(EVAL_DIR / "recommendation_cases.json")
    if cases is None:
        return result

    top1 = top3 = 0
    for case in cases:
        student = StudentDetail(**case["student"])
        scored = []
        for raw in case["internships"]:
            job = InternshipDetail(**raw)
            scored.append((fit_breakdown(student, job).score, job.id))
        # Same tie-break as the service: id ascending, so the harness
        # measures the ranking users get, not a different one.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        order = [job_id for _, job_id in scored]

        expected = case["expected_top"]
        hit1 = order[:1] == [expected]
        hit3 = expected in order[:3]
        top1 += hit1
        top3 += hit3
        result.add(hit1, case["id"],
                   f"ranked {order[:3]}, expected {expected} first")

    if cases:
        result.metrics["top-1 accuracy"] = round(top1 / len(cases), 3)
        result.metrics["top-3 recall"] = round(top3 / len(cases), 3)
    return result


# ------------------------------------------------------------ moderation

def suite_moderation() -> Result:
    """
    Moderation, with precision and recall reported separately.

    They trade against each other and the trade is the design decision:
    this service is tuned for precision, because a moderator that cries
    wolf gets switched off. A single accuracy number would hide that.
    """
    from app.moderation import decide

    result = Result("moderation")
    cases = _load(MODERATION_CASES)
    if cases is None:
        return result

    true_pos = false_pos = false_neg = 0
    for case in cases:
        verdict = decide(case["content"], case.get("model_categories", []))
        want, got = case["expected_action"], verdict.action

        missing = [r for r in case.get("expected_rules", [])
                   if r not in verdict.rule_hits]
        result.add(got == want and not missing, case["id"],
                   f"{got} (want {want})"
                   + (f", rules missing: {missing}" if missing else ""))

        flagged_want, flagged_got = want != "allow", got != "allow"
        true_pos += flagged_want and flagged_got
        false_pos += (not flagged_want) and flagged_got
        false_neg += flagged_want and (not flagged_got)

    if true_pos + false_pos:
        result.metrics["precision"] = round(true_pos / (true_pos + false_pos), 3)
    if true_pos + false_neg:
        result.metrics["recall"] = round(true_pos / (true_pos + false_neg), 3)
    result.metrics["false positives on clean content"] = false_pos
    return result


SUITES: Dict[str, Callable[[], Result]] = {
    "cv": suite_cv,
    "recommendation": suite_recommendation,
    "moderation": suite_moderation,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=sorted(SUITES), action="append",
                    help="run one suite; repeatable. Default: all")
    ap.add_argument("--verbose", action="store_true",
                    help="show passing cases too")
    args = ap.parse_args()

    chosen = args.suite or sorted(SUITES)
    results = []

    for name in chosen:
        print(f"\n── {name} " + "─" * (56 - len(name)))
        try:
            result = SUITES[name]()
        except ImportError as exc:
            # A suite whose module is not present yet should report and
            # move on, not take the whole run down.
            print(f"  (skipped — {exc})")
            continue
        results.append(result)

        for status, case_id, detail in result.rows:
            if status == FAIL or args.verbose:
                print(f"  {status:<4}  {case_id:<34} {detail}")

        if not result.rows:
            continue
        print(f"  {result.passed}/{len(result.rows)} cases")
        for metric, value in result.metrics.items():
            print(f"    {metric}: {value}")

    total = sum(len(r.rows) for r in results)
    failed = sum(len(r.failures) for r in results)
    print(f"\n{'=' * 62}\n{total - failed}/{total} cases passed across "
          f"{len([r for r in results if r.rows])} suites\n")

    if failed:
        for r in results:
            for _, case_id, detail in r.failures:
                print(f"  - [{r.suite}] {case_id}: {detail}")
        print()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())