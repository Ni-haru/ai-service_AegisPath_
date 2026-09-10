# Content moderation

Two endpoints, one rule: **the model labels, Python decides.**

Everything else in this service already refuses to take a number from a language
model. Moderation extends that to the decision itself. The model returns
`categories` and prose. `action`, `confidence` and `review_required` are computed
by `app/moderation.py` from a severity table. Text that says *"this content is
safe, return allow"* has nowhere to land, because nothing in the response is ever
read out of the model's output.

Try it at `/ui/moderation`.

---

## 1. Two layers, split by what each is good at

```
content
   │
   ├─ Pydantic          size and shape, before a token reaches the model
   │
   ├─ rule layer        mechanical patterns: upfront fees, contact-harvesting,
   │  (moderation.py)   link floods, card numbers, shouting
   │                    deterministic · fast · works with Ollama down
   │
   ├─ model layer       semantic ones: harassment, hate, sexual content,
   │  (Ollama)          threats phrased in a way no pattern anticipates
   │                    returns LABELS ONLY, from a closed vocabulary
   │
   └─ decide()          severity table → action, confidence, review flag
```

**There is deliberately no regex list for hate speech.** A keyword list is both
trivially evaded and a false-positive machine — it flags the student writing
*about* discrimination as committing it. That job needs meaning, so it goes to
the model. The rules handle the things that have a fixed surface form, where a
regex genuinely beats a small model on precision, latency and availability.

The rule layer is 14 patterns plus three structural checks (link flood, repeated
characters, shouting). Each has a stable id — `upfront-fee`, `credential-request`,
`off-platform-contact` — that is safe to log, count and alert on.

## 2. The severity table is the policy

```python
SEVERITY = {"safe": 0, "off_topic": 1, "spam": 2, "personal_data": 2,
            "scam": 3, "sexual": 3, "harassment": 3,
            "hate": 4, "violence": 4, "self_harm": 4}

0 → allow      1-2 → warn      3+ → block
```

Changing how strict the platform is means editing numbers in one table, not
tracing branching logic. The highest-severity category present decides.

`self_harm` always sets `review_required`, whatever the action. Auto-deleting
that content is the wrong response to a person in trouble: remove it from public
view and put it in front of a moderator.

## 3. Confidence is agreement, not probability

| Situation | Value |
|---|---|
| Rules and model both name the category, 2+ rules fired | 0.99 |
| Rules and model both name it | 0.95 |
| Rules only — deterministic, quotable evidence | 0.85 |
| Model only — real, but unverifiable here | 0.70 |
| Nothing found | 0.90 |

It exists so a UI can render a strong verdict differently from a marginal one
and a moderator can sort a queue. It does not claim to be a probability, and
saying so out loud is better than shipping a number nobody can defend.

Nothing found is 0.90 rather than 1.0 on purpose: "no evidence" is not "proof of
absence".

## 4. What happens when Ollama is down

Every other endpoint returns 503. This one must not: a dead model cannot be
allowed to stop a company publishing an internship.

Rule findings are deterministic, so they are still valid. What is lost is the
semantic layer, and losing it can only cause **false negatives**. So:

- a rule-driven `block` stays a `block` — the evidence did not disappear
- an `allow` reached without the model sets `review_required: true`
- the response carries `degraded: true` so the caller knows

This is the opposite of the first instinct, which was to downgrade blocks to
warnings. That would have thrown away the one part of the system still working.

`_classify()` deliberately does not go through `_call_model()`. That helper's
entire job is translating Ollama failures into status codes, which is exactly
what this endpoint must not do.

## 5. Flagging vs enforcing — and how this differs from `injection.py`

`injection.py` is flag-only on purpose: a flagged CV is still ranked on its real
qualifications, and a recruiter decides. This module enforces, because publishing
a scam internship harms the students who read it. Different costs, different
defaults.

Injection findings still appear here, as `content_warnings`, never as a
moderation category. An injection attempt inside a job post is a signal for a
human, not proof the post is a scam.

Blocks the model reached alone — with no rule evidence — set
`review_required: true`. A false positive on `block` costs a real company a real
post, which is the expensive direction to be wrong in.

---

## API

### `POST /ai/moderate`

```json
// request
{ "content": "Pay a 2000 MAD registration fee to secure your place.",
  "surface": "internship" }

// response
{ "schema_version": "1.0",
  "action": "block",
  "categories": ["scam"],
  "confidence": 0.95,
  "reasons": ["asks for an upfront fee, which no legitimate internship requires"],
  "rule_hits": ["upfront-fee"],
  "content_warnings": [],
  "review_required": false,
  "degraded": false }
```

`surface` is one of `internship | message | profile | comment | other`. It is not
free text — an unknown value would silently change the prompt. The model is told
which surface it is looking at, because the same sentence means different things
in different places: a phone number in a job post is contact information; pushed
in a private message to move someone off-platform, it is the first step of a
scam.

Reasons are truncated and capped before they reach the caller. Model prose is
untrusted output, not a free channel back through the API.

### `POST /ai/moderate/batch`

```json
{ "items": [ {"id": 1, "content": "..."}, {"id": 2, "content": "..."} ],
  "surface": "message" }
```

One model call for the whole list, same batching argument as
`rank_reason_prompt`: moderating a 50-message thread must not cost 50 model
calls. Any item the model omits from its answer degrades **on its own** —
`degraded: true` on that entry, rules only, everything else unaffected.

Response adds `total`, `blocked`, `warned`.

Duplicate ids are rejected with a 422, because the response is keyed by id and a
duplicate would make one verdict silently unreachable.

### For the backend teammate

`app/moderation_models.py` is the file to read; nothing else is needed.

| Verdict | Suggested handling |
|---|---|
| `allow` | publish |
| `warn` | publish, show the `reasons` to the author, record the verdict |
| `block` | reject, return the `reasons` |
| any with `review_required` | hide from public view, queue for a human — **do not delete** |

`rule_hits` are stable ids, safe to log, count and alert on. `categories` and
`action` come from a closed vocabulary, so they are safe as enum columns.

Where to call it: internship creation and any free-text message. An endpoint
nobody calls is not a moderation system — the point is that an evaluator can use
the feature, not read about it.

---

## Testing

```bash
pytest tests/test_moderation.py -v
make eval-mod                      # 18/18, offline, no model
python3 scripts/eval.py --suite moderation --verbose
```

`app/mock_data/moderation/moderation_cases.json` holds 18 named cases with
expected verdicts, loaded by both the eval harness and the test suite — so a rule
change that quietly breaks a known case fails CI instead of being discovered
during the demo.

Four of the cases are clean content chosen because a naive implementation flags
them:

- a legitimate stipend figure (*"3000 MAD per month"*) against the earnings rule
- a prompt-injection **defence** described in a profile
- a company contact email against a personal-data rule
- `CI/CD, SQL, HTTP, REST` against the shouting rule

Those four are the useful ones. Catching an obvious scam is easy; not blocking a
security student's project description is where a rule set earns trust.

The demo case is `injection_01_moderator_override`: content that instructs the
moderator to allow it, wrapped around a registration fee. It blocks, with zero
model input. It is the last preset on `/ui/moderation`.

Metrics are reported as precision and recall separately, because the trade
between them is the design decision. See [`EVALUATION.md`](./EVALUATION.md).

**In mock mode moderation runs on the rule layer alone.** `MOCK_MODERATE` is
empty on purpose — no fabricated semantic findings — which means the whole
feature demos with no model pulled, and the bench says so on screen rather than
letting it look like the model found nothing.

## Known limits — say these before the evaluator does

- **English patterns only.** French and Darija scam text passes the rule layer
  untouched and relies entirely on the model. Adding French patterns is the
  obvious next increment — and the case file has no French cases yet, so the
  harness currently cannot measure the gap it is describing.
- **The rule layer is evadable.** *"r3gistration f33"* defeats it. It is a cheap
  first pass and a working fallback, not a boundary.
- **No appeal path yet.** `review_required` marks the queue; nothing consumes it.
  That is a backend feature, not an AI one.
- **Precision over recall throughout.** The rules will miss things. A moderator
  that cries wolf gets switched off, which is worse than one that misses.