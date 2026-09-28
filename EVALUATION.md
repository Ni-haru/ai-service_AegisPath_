# Evaluation

How this service proves it works, and the limits of that proof.

```bash
make eval          # all suites, offline, no model, about a second
make eval-mod      # one suite, with every case listed
```

```
cv               7/8    ordering properties held 0.875
moderation      18/18   precision 1.0  recall 1.0  0 false positives
recommendation  10/10   top-1 accuracy 1.0  top-3 recall 1.0
```

---

## Why this exists

"We called a language model and it gave us an answer" is not a claim anyone can
check. "Thirty-six named cases with recorded expected outcomes, thirty-five pass,
here is the one that does not and what it tells us" is.

The harness runs against the parts of the service that **compute** rather than
generate: the CV rubric, fit scoring, the moderation rule layer and its severity
table. That is not a gap in the coverage — those are the parts with a correct
answer to test against. The generated prose has no ground truth, and inventing
one would be dressing an opinion up as a metric.

Everything is offline and deterministic: no model, no network, no flakes. It
belongs in CI, not only in a demo.

---

## The three suites

### CV scoring — tested by ordering, not by numbers

`app/mock_data/eval/cv_cases.json`

A case asserting "this CV scores 62" bakes today's weights into the file, so
every deliberate tuning change reads as a regression and the file becomes
something people edit to make green. What the rubric actually promises is a set
of **orderings**, and those survive re-weighting:

| Property | Why it matters |
|---|---|
| Quantified beats vague | Evidence is what separates "built a chat app" from "chat app handling 500 concurrent users" |
| Detail beats a bare name | The detail fraction has to do work |
| Placeholders earn nothing | Padding a section with `n/a` must not beat leaving it empty |
| More sections beat fewer | Completeness is half the rubric |
| Skills alone do not carry a CV | Twenty listed technologies must lose to one real project |

Absolute bands appear only where the rubric makes an absolute claim: an empty CV
near zero, a skills-only CV under 30, a fully quantified CV above 65.

### Moderation — precision and recall reported separately

`app/mock_data/moderation/moderation_cases.json`

The two trade against each other, and the trade is the design decision. This
service is tuned for **precision**, because a moderator that cries wolf gets
switched off — which is worse than no moderator. A single accuracy number would
hide that choice.

Four of the eighteen cases are clean content chosen because a naive
implementation flags them:

- a real stipend figure (`3000 MAD per month`) against the earnings-claim rule
- a prompt-injection **defence** described in a profile
- a company contact email against the personal-data rule
- `CI/CD, SQL, HTTP, REST` against the shouting rule

Those four are the useful ones. Catching an obvious scam is easy; not blocking a
security student's project description is where a rule set earns trust.

The case worth demonstrating is `injection_01_moderator_override`: content that
instructs the moderator to allow it, wrapped around a registration fee. It
blocks, with zero model input, because the action is computed from a severity
table the text cannot reach.

### Recommendation — top-1 and top-3

`app/mock_data/eval/recommendation_cases.json`

Top-3 matters more than it looks. A student sees a list, not a single answer; a
ranker that puts the right job second is not broken.

Half the cases exist only because the data model grew — they cannot be expressed
with `required_skills` alone:

- `preferred_skills_break_a_tie` — identical requirements, different nice-to-haves
- `education_breaks_a_tie` — substring match on field of study
- `level_mismatch_demotes_a_perfect_skill_match` — a student covering every skill
  of a senior role is still not the better recommendation
- `sparse_profile_is_not_punished_for_silence` — the one that guards the rule
  below

---

## The rule the harness is really protecting

**Missing data drops a signal. It never scores zero.**

A component of the fit score applies only when both sides supply it; otherwise
it is dropped and the remaining weights renormalise. Score a blank field as 0
and a student who filled in more fields ranks below one who filled in fewer —
which teaches people to leave their profile empty.

`sparse_profile_is_not_punished_for_silence` in the recommendation suite and
`test_a_component_the_student_left_blank_is_dropped_not_scored_zero` in
`tests/test_fit.py` both pin it, from different directions.

---

## Adding a case

1. Pick the suite by what the case is about, not by which file is open.
2. Write the `why` field as a sentence explaining what breaks if this stops
   passing. A case with no `why` is a case nobody will dare change later.
3. For CV scoring, prefer an ordering over a band. Reach for a band only when
   the rubric makes an absolute claim.
4. Run `make eval` before committing. A case that fails on arrival is either
   wrong or a finding — decide which, in writing, before adding it.

The moderation suite is also loaded by `tests/test_moderation.py`, so a rule
change that quietly breaks a known case fails CI rather than being discovered
during a demo.

---

## Open findings

Recorded here rather than fixed silently, because each is a judgement call about
what the rubric should reward.

**Three bare project names outscore one substantial project** (28 vs 18). The
count component of the projects rubric can outweigh the detail fraction, and the
placeholder filter only catches `n/a`, `-`, `tbd` — so padding with real-looking
words is rewarded. Requiring a minimum length before an entry counts toward the
count would close it. Recorded in `cv_cases.json` under `_finding`.

**The moderation rule layer is English-only.** French and Darija scam text
passes it untouched and relies entirely on the model. Adding French patterns is
the obvious next increment, and the case file has no French cases yet — which
means the harness currently cannot measure the gap it is describing.

**Retrieval has no suite here at all.** `POST /ai/rag/ask` is covered by unit
tests — fusion behaviour, grounding, degradation, the contract — but nothing in
this harness measures whether the right documents come back. Recall@k over a set
of questions with known-correct source ids is the missing piece, and until it
exists RAG is the one feature in this service with no numbers against its name.
Said plainly because the alternative is a reader assuming the three suites below
cover everything the service does.

---

## What this does not prove

Worth saying before someone else does:

- **Prose quality is unmeasured.** No suite checks whether an analysis is
  *useful*, only that it is well-formed and that the numbers around it are right.
- **Retrieval quality is unmeasured.** The three suites are CV scoring,
  moderation and recommendation. Retrieval is not among them.
- **The case sets are small.** Eighteen and ten cases catch regressions; they do
  not establish accuracy on real traffic.
- **Every case was written by the same person who wrote the code.** They encode
  the intended behaviour, which is exactly what a regression suite should do, and
  exactly what an independent evaluation should not be.
- **`--live` measures something different.** `scripts/eval.py --live` posts to a
  running service and includes the model. Expect it to disagree with the recorded
  verdicts occasionally: a small model is not deterministic. That is information,
  not a failure.