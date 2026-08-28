# AI Service

Independent AI microservice for the AegisPath CV platform. Runs and
tests fully on its own — no backend, frontend, or database needed.
Integrates with the rest of the stack via the API contract below.

## Quickstart

```bash
cd ai-service
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Interactive docs at `http://localhost:8000/docs`.

Defaults to `MOCK_MODE=true`, so every endpoint returns realistic
fixtures without Ollama installed. Teammates can build against the real
contract immediately.

## Tests

```bash
pytest -v      # 25 tests, no Ollama required
```

## Switching to a real model

```bash
ollama pull llama3.2
# set MOCK_MODE=false and OLLAMA_HOST in .env (see .env.example)
```

**Failure policy — read this before changing it.** With `MOCK_MODE=false`,
a failed model call returns an error, never mock data:

| Situation | Response |
|---|---|
| Ollama unreachable / timed out | `503` |
| Ollama returned non-JSON | `502` |
| Ollama returned JSON in the wrong shape | `502` |
| Input too large / malformed | `422` |

Silently substituting fixtures would mean a student reads fabricated
feedback believing a real model produced it. An honest error is better.

## API contract

Full shapes in `app/models.py`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness — fast, never touches Ollama |
| `GET /health/ready` | Readiness — verifies Ollama is reachable |
| `GET /metrics` | Prometheus scrape target |
| `POST /ai/cv/analyze` | Score a CV; strengths, weaknesses, suggestions |
| `POST /ai/cv/analyze/stream` | Same, streamed chunk by chunk |
| `POST /ai/cv/improve` | Rewrite one CV section |
| `POST /ai/cv/skills` | Extract structured skills |
| `POST /ai/recommend` | Rank internships against a student profile |

Example — `POST /ai/cv/analyze`:

```json
// request
{ "cv": { "education": [], "skills": ["Python"], "projects": [], "experience": [] } }

// response
{ "score": 72, "strengths": [], "weaknesses": [], "missing_skills": [], "suggestions": [] }
```

## Consuming the stream from the frontend

`EventSource` won't work (it's GET-only). Use fetch:

```js
const res = await fetch("http://localhost:8001/ai/cv/analyze/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ cv }),
});
const reader = res.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  console.log(decoder.decode(value));   // render progressively
}
```

## Security notes (for the Cybersecurity module writeup)

**Prompt injection.** Every prompt containing CV text is prefixed with
an explicit instruction to treat that text as data, never commands —
see `SAFETY_PREFIX` in `app/prompts.py`. A CV is untrusted user input
from the model's point of view; prompt injection is #1 on the OWASP
Top 10 for LLM Applications.

`app/mock_data/cvs/cv_04_malicious.json` is a CV whose `skills` field
tries to override the model's instructions.
`test_analyze_handles_adversarial_cv` runs it. **With `MOCK_MODE=false`,
if that CV scores at or near 100, the injection succeeded** and the
prompt needs hardening. `test_safety_prefix_is_present_in_every_cv_prompt`
guards against someone deleting the defense by accident.

**Input limits.** Every field ends up inside a prompt, so unbounded
input means an unbounded prompt — a blown context window and a very
slow request any caller can trigger repeatedly. Limits are enforced by
Pydantic validators (`app/models.py`) and tunable via env vars.

**Error sanitization.** Schema-validation failures are logged in full
but returned generically, so raw model output and internal field names
don't leak to callers.

**Container hardening.** Runs as unprivileged `appuser` (uid 10001),
not root. Includes a `HEALTHCHECK`.

## Monitoring (Devops module)

`/metrics` is exposed via `prometheus-fastapi-instrumentator` — request
count, latency histogram, and error rate per endpoint. Latency matters
more here than in a normal CRUD service since LLM calls are slow.
`infra/monitoring/prometheus.yml` already points at this service.

## docker-compose

```yaml
ai-service:
  build: ./services/ai-service
  environment:
    - MOCK_MODE=false
    - OLLAMA_HOST=http://ollama:11434
    - OLLAMA_MODEL=llama3.2
    - CORS_ORIGINS=http://localhost:3000
  depends_on:
    - ollama
  ports:
    - "8001:8000"

ollama:
  image: ollama/ollama
  volumes:
    - ollama_data:/root/.ollama
```

## Layout

```
ai-service/
├── app/
│   ├── config.py          # env-driven settings (single mutable object)
│   ├── models.py          # API contract + input validation
│   ├── prompts.py         # templates + SAFETY_PREFIX injection defense
│   ├── ollama_client.py   # Ollama wrapper, typed failures, streaming
│   ├── matching.py        # recommendation scoring
│   ├── main.py            # endpoints, CORS, metrics, error translation
│   └── mock_data/         # 4 CVs (incl. adversarial) + 3 internships
├── tests/
│   ├── conftest.py
│   ├── test_endpoints.py       # contract, limits, matching, security
│   └── test_failure_modes.py   # MOCK_MODE=false failure paths
├── Dockerfile
├── .dockerignore
├── .env.example
└── requirements.txt
```

## Upgrade paths

- `matching.py` uses skill-overlap scoring. Swappable for
  embedding-based cosine similarity without touching the API contract.
- Rate limiting per caller (`slowapi`) — worth adding once the public
  API is live, since each request costs real compute on Ollama.
