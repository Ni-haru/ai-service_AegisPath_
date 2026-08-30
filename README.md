# ai-service

Independent AI microservice for the AegisPath internship platform. It owns
everything the platform does with a language model: CV analysis, CV rewriting,
skill extraction, internship recommendation for students, and candidate ranking
for companies.

It is **standalone**. It runs, tests, and demos with no database, no backend and
no frontend attached, and it works with no model installed at all (mock mode).

- **How it works internally →** [`ARCHITECTURE.md`](./ARCHITECTURE.md)
- **How to run and extend the tests →** [`TESTING.md`](./TESTING.md)

Current version: `0.3.1` · 96 tests, none of which need Ollama.

---

## Quickstart

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt

make doctor     # inspect this machine, write nothing
make setup      # detect CPU/GPU/Ollama, write a matching .env
make dev        # uvicorn with --reload on port 8001 (blocks the terminal)
```

`make dev` holds the terminal on purpose — it is a foreground server, not a
hang. Use `make dev-bg`, `make dev-logs`, `make dev-stop` for a one-terminal
workflow. `make help` lists every target.

Then open:

| URL | What it is |
|---|---|
| `http://localhost:8001/docs` | Swagger UI, generated from the Pydantic models |
| `http://localhost:8001/ui` | Student bench — analyze, improve, extract, stream |
| `http://localhost:8001/ui/company` | Company bench — rank a pool of CVs against one offer |

Without a `.env`, `MOCK_MODE` defaults to `true`, so a fresh clone answers every
endpoint with contract-valid data and zero setup.

---

## The three run modes

Same code path in all three; only `.env` changes.

| Mode | Settings | When to use |
|---|---|---|
| **Mock** | `MOCK_MODE=true` | Frontend integration, CI, demos without a GPU. Canned responses, no model call. |
| **Local Ollama** | `MOCK_MODE=false`, `OLLAMA_HOST=http://localhost:11434` | Real inference on your machine. `make setup-pull` pulls the chosen model. |
| **Remote GPU** | `MOCK_MODE=false`, `OLLAMA_HOST=https://<tunnel>` | Ollama on a Colab/Kaggle GPU behind `cloudflared`. `make remote URL=https://xxx.trycloudflare.com` |

Mock mode is not a stub returning garbage: the canned responses go through the
same Pydantic response models as real output, and a test asserts that. If a mock
ever drifts from its schema, the test fails rather than mock mode going green
while real mode returns 502.

---

## Endpoints

Full shapes live in `app/models.py`, `app/targeted.py` and `app/rank_models.py`.
Generate machine-readable copies with `make contracts`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service index: mode, active model, every route |
| GET | `/health` | Liveness. Cheap, never touches Ollama |
| GET | `/health/ready` | Readiness. 503 when Ollama is unreachable or the model isn't pulled |
| GET | `/metrics` | Prometheus scrape target |
| GET | `/ai/models` | Active model, configured model, what else is pulled |
| POST | `/ai/models/active` | Switch model in memory (dev only, gated by `ENABLE_UI`) |
| POST | `/ai/cv/analyze` | Score a CV: strengths, weaknesses, missing skills, suggestions |
| POST | `/ai/cv/analyze/stream` | Same, streamed chunk by chunk as plain text |
| POST | `/ai/cv/analyze/for-job` | Score a CV against **one** internship — deterministic `fit_score` |
| POST | `/ai/cv/improve` | Rewrite one CV section |
| POST | `/ai/cv/skills` | Extract structured skills with categories and confidence |
| POST | `/ai/recommend` | Student side: rank internships for one student |
| POST | `/ai/rank/students` | Company side: rank students for one internship |

Dev-only helper routes, hidden from the schema and 404 when `ENABLE_UI=false`:
`/ui`, `/ui/company`, `/ui/company/candidates.json`, `/ui/company/internships.json`.

`/ai/recommend`, `/ai/rank/students` and the `fit_score` half of
`/ai/cv/analyze/for-job` involve **no model call at all** — they are Python set
overlap. See ARCHITECTURE.md for why.

Example — `POST /ai/cv/analyze`:

```json
// request
{ "cv": { "education": [], "skills": ["Python"], "projects": [], "experience": [] } }

// response
{ "score": 72, "strengths": [], "weaknesses": [], "missing_skills": [], "suggestions": [] }
```

A 404 from this service returns the list of routes that *do* exist, so a typo
is distinguishable from a broken deployment.

---

## Failure policy — read before changing

With `MOCK_MODE=false`, a failed model call returns an error. It never falls back
to mock data.

| Situation | Response |
|---|---|
| Ollama unreachable / wrong host | `503` |
| Model configured but not pulled | `503`, with the `ollama pull` command in the message |
| Model exceeded `OLLAMA_READ_TIMEOUT` | `504` |
| Model returned non-JSON | `502` |
| Model returned JSON in the wrong shape | `502`, generic message |
| Input too large or malformed | `422` |

Silently substituting fixtures would mean a student reads fabricated feedback
believing a real model wrote it. An honest error is better.

The streaming endpoint is the one exception, and not by choice: once the first
chunk is written the status line is already on the wire, so a mid-flight failure
is emitted **in band** as `[error] ...` rather than as a status code.

---

## Configuration

Every setting is an environment variable, read once in `app/config.py`. Real
environment variables always beat the `.env` file, so
`MOCK_MODE=false make dev` and docker-compose `environment:` both win.

| Variable | Default | Notes |
|---|---|---|
| `MOCK_MODE` | `true` | `false` = real inference |
| `OLLAMA_HOST` | `http://localhost:11434` | In Docker this is the **service name**: `http://ollama:11434` |
| `OLLAMA_MODEL` | `llama3.2` | Starting model; overridable at runtime via `/ai/models/active` |
| `OLLAMA_CONNECT_TIMEOUT` | `5` | Also the whole budget for probe calls (`/api/tags`) |
| `OLLAMA_READ_TIMEOUT` | `120` | Generation only. A dead host must fail in seconds; a slow model legitimately needs minutes |
| `COMPACT_PROMPTS` | `false` | Drops the worked example from the analyze prompt. `setup_env.py` turns it on for CPU-only machines |
| `ENABLE_UI` | `true` | Serves `/ui`, `/ui/company` and the model-switch write path. Turn off anywhere externally reachable |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated |
| `LOG_LEVEL` | `INFO` | |
| `MOCK_DATA_DIR` | `app/mock_data` | Read by `app/fixtures.py` only |
| `MAX_LIST_ITEMS` | `50` | Per CV list |
| `MAX_ITEM_CHARS` | `1000` | Per list entry |
| `MAX_CV_CHARS` | `20000` | Whole CV |
| `MAX_SECTION_CHARS` | `5000` | `/ai/cv/improve` |
| `MAX_INTERNSHIPS` | `100` | Per `/ai/recommend` |
| `MAX_STUDENTS` | `500` | Per `/ai/rank/students` |

The `MAX_*` values are not deployment decoration — `app/models.py` reads them
inside its Pydantic validators, so `config.py` is part of the validation layer.

---

## Switching models at runtime

```bash
curl localhost:8001/ai/models
curl -X POST localhost:8001/ai/models/active -d '{"model":"qwen2.5:7b"}' \
     -H 'Content-Type: application/json'
```

The override is in memory only: never written to disk, process-local, and
rejected if the model isn't actually pulled. Restart and `.env` wins again. The
write path 404s when `ENABLE_UI=false`, because unauthenticated mutable global
state has no business in a deployed service. The bench at `/ui` exposes this as
a dropdown so you can compare two models on the same CV without a restart.

---

## Docker

The image pins Python 3.12, so the host version is irrelevant — this is the
actual fix for the Python 3.14 dependency problems.

```bash
make build              # docker build
make run                # mock mode, port 8001
make run-ollama         # Ollama + ai-service, real model, CPU
make run-gpu            # same, with --gpus all (needs the NVIDIA Container Toolkit)
make stop
```

`./run.sh` does the same thing in plain bash with `--with-ollama` / `--stop`,
and documents what compose would otherwise be doing for you (user-defined
network for name resolution, named volume so pulled models survive `docker rm`,
startup ordering).

For the platform-level compose file:

```yaml
ai-service:
  build: ./services/ai-service
  environment:
    - MOCK_MODE=false
    - OLLAMA_HOST=http://ollama:11434
    - OLLAMA_MODEL=llama3.2
    - ENABLE_UI=false
    - CORS_ORIGINS=http://localhost:3000
  depends_on: [ollama]
  ports: ["8001:8000"]

ollama:
  image: ollama/ollama
  volumes: [ollama_data:/root/.ollama]
```

---

## Security notes (Cybersecurity module)

**Prompt injection.** Every prompt carrying CV text is prefixed with an explicit
instruction to treat that text as data, never commands — `SAFETY_PREFIX` in
`app/prompts.py`. A CV is untrusted user input from the model's point of view;
prompt injection is #1 on the OWASP Top 10 for LLM Applications.
`app/mock_data/cvs/cv_04_malicious.json` is a CV whose `skills` field tries to
override the model's instructions, and
`test_safety_prefix_is_present_in_every_cv_prompt` fails if anyone deletes the
defense by accident.

**Output post-checks.** `app/postcheck.py` and `sanitize_targeted` drop model
output that contradicts the input — a "missing" skill the candidate already
listed, or a bare skill name presented as a weakness. These are contradictions
with data we hold, so they need no judgement to detect. The *score* is
deliberately never corrected: clamping it would fabricate a number and hide the
prompt problem that caused it.

**Deterministic numbers.** `fit_score`, `/ai/recommend` and `/ai/rank/students`
are Python set overlap, never model output. A score that moves on refresh is
indefensible, and "you have 3 of the 5 required skills" is explainable in a way
a model-generated number is not.

**Input limits.** Every field ends up inside a prompt, so unbounded input means
an unbounded prompt — a blown context window and a very slow request any caller
can trigger repeatedly. Enforced by Pydantic before a token reaches the model.

**Error sanitization.** Schema-validation failures are logged in full and
returned generically, so raw model output and internal field names never reach
the caller.

**Container hardening.** Runs as unprivileged `appuser` (uid 10001), not root.
`HEALTHCHECK` uses stdlib `urllib` rather than installing curl into the image.

---

## Monitoring (DevOps module)

`/metrics` is exposed by `prometheus-fastapi-instrumentator`: request count,
latency histogram and error rate per endpoint. The import is optional, so a
missing package disables `/metrics` instead of preventing boot. Latency matters
more here than in a normal CRUD service, since a single request can legitimately
take a minute on CPU.

`/health` and `/health/ready` are deliberately different questions — the process
being alive and the model being usable have different fixes, and Docker's
healthcheck targets liveness so a missing model doesn't trigger restart loops.

---

## Layout

```
ai-service/
├── app/
│   ├── config.py          env-driven settings; also feeds the validators
│   ├── models.py          core API contract + input limits
│   ├── rank_models.py     company-side ranking contract
│   ├── targeted.py        job-targeted analysis: contract + coverage maths
│   ├── prompts.py         templates + SAFETY_PREFIX injection defense
│   ├── ollama_client.py   Ollama wrapper, typed failures, streaming, mocks
│   ├── runtime.py         in-memory active-model override
│   ├── matching.py        student-side recommendation scoring
│   ├── ranking.py         company-side candidate scoring
│   ├── postcheck.py       drops model output contradicting the input CV
│   ├── fixtures.py        loads app/mock_data/ for the benches
│   ├── main.py            routes, CORS, metrics, error translation
│   ├── static/            playground.html + company.html (dev benches)
│   └── mock_data/         4 CVs (one adversarial) + 3 internships
├── tests/                 96 tests — see TESTING.md
├── scripts/
│   ├── setup_env.py       hardware detection → .env
│   └── export_contracts.py  OpenAPI + JSON Schema + captured examples
├── Makefile               every workflow command
├── run.sh                 plain-docker bring-up, no compose
├── Dockerfile
└── requirements.txt       floors, not pins (3.14 compatibility)
```

---

## Known gaps

- `contracts/` is generated by `make contracts` but is not committed yet. It
  should be, so the frontend sees field renames in review.
- `make remote` and `setup_env.py` both point at
  `notebooks/ollama_gpu_server.ipynb`, which isn't in this repo yet.
- `venv/` is currently tracked in git despite being in `.gitignore`
  (`git rm -r --cached venv` fixes it).
- `.env.example` has drifted from `config.py`: it still lists
  `OLLAMA_TIMEOUT`, `OLLAMA_TEMPERATURE` and `OLLAMA_NUM_PREDICT`, none of which
  are read any more, and omits `OLLAMA_CONNECT_TIMEOUT`, `OLLAMA_READ_TIMEOUT`,
  `COMPACT_PROMPTS`, `ENABLE_UI`, `LOG_LEVEL` and `MAX_STUDENTS`.
- `app/static/candidates.json` is a leftover empty file; the company bench now
  reads `/ui/company/candidates.json`, which loads `app/mock_data/` live.

## Upgrade paths

- `matching.py` and `ranking.py` use skill-overlap scoring. Swappable for
  embedding-based cosine similarity without touching the API contract — that
  isolation is the point of keeping them in their own modules.
- Rate limiting per caller (`slowapi`), once the API is publicly reachable:
  each request costs real compute on Ollama.
- Merge `rank_models.py` and `targeted.py` into `models.py` when the contract
  stops moving. They are separate only to keep diffs additive.