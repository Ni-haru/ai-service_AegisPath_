# Testing guide

For developers working on this service: how to run the suite, how the two kinds
of fixtures work, and how to add a test without breaking the others.

Architecture background is in [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## Running the suite

```bash
pip install -r requirements-dev.txt
make test                      # python -m pytest -v
```

or directly:

```bash
pytest                         # all 96
pytest -q                      # one line per file
pytest tests/test_fixtures.py  # one file
pytest -k adversarial          # match by name
pytest -x                      # stop at the first failure
pytest -v -k "rank" -s         # show print/log output
```

Always run from the repo root, the folder that *contains* `app/`. Running from
inside `app/` produces `Could not import module 'app.main'`, which looks like a
routing problem but is an import-path problem.

**No test needs Ollama, a GPU, or a network.** The whole suite runs in well under
a second. If a test ever starts needing a live model, that is a bug in the test.

| File | Tests | Covers |
|---|---|---|
| `tests/test_routes_and_failures.py` | 62 | Routing, failure paths, ranking, targeted analysis, model switching, env detection, benches |
| `tests/test_endpoints.py` | 20 | Contract shapes, matching, input limits, security |
| `tests/test_fixtures.py` | 9 | The `app/mock_data/` loader |
| `tests/test_failure_modes.py` | 5 | `MOCK_MODE=false` failure paths |
| **Total** | **96** | |

There is deliberate overlap between `test_routes_and_failures.py` and the other
two. It costs milliseconds and it means deleting one file doesn't silently drop
coverage of the failure policy.

---

## Two things called "fixtures"

This is the part that confuses people. The word means two unrelated things here.

| | pytest fixtures | data fixtures |
|---|---|---|
| Where | `tests/conftest.py` | `app/mock_data/` |
| What | Test setup/teardown helpers | Realistic JSON CVs and internships |
| Loaded by | pytest, via argument name | `app/fixtures.py`, at request time |
| Used by | Tests | Tests **and** the running app's dev benches |

### pytest fixtures — `tests/conftest.py`

Only two, both about `MOCK_MODE`:

```python
@pytest.fixture(autouse=True)
def reset_settings():
    """Every test starts from MOCK_MODE=true, and can't leak a change."""
```

`autouse=True` means it applies to every test without being requested. Its job
is isolation: a test that flips `MOCK_MODE` off must not leave it off for
whatever runs next. Without this, test order changes results — the worst class
of flake to debug.

```python
@pytest.fixture
def real_mode():
    """Opt into MOCK_MODE=false for failure-path tests."""
```

Requested by name, as an argument:

```python
def test_ollama_down_returns_503_not_fake_data(real_mode):
    ...
```

Note that `real_mode` does **not** contact Ollama. It only turns off the
short-circuit in `generate_json()`, so the test can patch what happens next.

### Data fixtures — `app/mock_data/`

```
app/mock_data/
├── cvs/
│   ├── cv_01_ai_student.json
│   ├── cv_02_backend_student.json
│   ├── cv_03_security_student.json
│   └── cv_04_malicious.json      ← prompt-injection payload
└── internships/
    ├── internship_01_ml.json
    ├── internship_02_backend.json
    └── internship_03_security.json
```

CV files are raw `CVData`: `education`, `skills`, `projects`, `experience`, all
lists of strings. Internship files are raw `Internship`: `id`, `title`,
`required_skills`.

One copy, three consumers: the tests read them directly, `app/fixtures.py` loads
them for the company bench, and `scripts/export_contracts.py` builds examples in
the same shapes.

**`app/mock_data/` must stay inside `app/`.** `fixtures.py` resolves the path
from its own file location, and the Dockerfile copies `app/` as one tree, so the
two stay at a fixed relative offset on the host and in the image. Moving
`mock_data/` to the repo root breaks fixture loading in the container while
still working locally — a genuinely annoying failure. `MOCK_DATA_DIR` overrides
the path if a real deployment needs it elsewhere.

---

## How `app/fixtures.py` is tested

`tests/test_fixtures.py` never reads the real `app/mock_data/`. It writes JSON
into pytest's `tmp_path` and points the loader at it with `monkeypatch`:

```python
def test_malicious_filename_gets_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr("app.fixtures.CV_DIR", tmp_path)
    _write(tmp_path, "cv_04_malicious.json", {"skills": ["Python"], ...})
    assert load_candidates()[0]["flag"] == "adversarial"
```

Two reasons, and both are worth copying when you add loader tests:

- A teammate's work-in-progress fixture shouldn't fail CI.
- Passing CI shouldn't depend on files that happen to exist on one machine.

`monkeypatch` undoes itself at the end of the test, so `CV_DIR` is restored
automatically. `tmp_path` is a fresh directory per test.

What the loader tests pin down:

| Behaviour | Why it matters |
|---|---|
| Empty or missing folder → `[]` | The bench shows "no candidates", not a 500 |
| `id` = `100 + index` in sorted filename order | Stable across reloads; fixture files carry no id |
| `name` derived from filename (`cv_02_backend_student` → "Backend Student") | Display only, never sent to an endpoint |
| `"malicious"` in the stem → `flag: "adversarial"` | Lets the bench badge it for the injection demo |
| `{}` loads as a CV with four empty lists | Every `CVData` field defaults to `[]` |
| Wrong types (`"skills": "not a list"`) → skipped, logged | One bad file must not break the pool |
| Broken JSON → skipped, logged | Same |
| Internship missing `id` → skipped | Validated against the real `Internship` model |

---

## Faking the model

Three techniques, in order of preference.

**1. Let mock mode handle it.** For happy paths, do nothing — `conftest.py`
already forces `MOCK_MODE=true`, so `generate_json()` returns a canned dict.

```python
def test_analyze_works_in_mock_mode():
    r = client.post("/ai/cv/analyze", json={"cv": {"skills": ["python"]}})
    assert r.status_code == 200
```

**2. Patch `generate_json` for specific output.** To control exactly what "the
model" returns:

```python
def test_missing_skills_never_repeats_a_skill_the_cv_has(monkeypatch):
    async def fake(prompt, mock_response):
        return {"score": 70, "strengths": [], "weaknesses": [],
                "missing_skills": ["Docker"], "suggestions": []}
    monkeypatch.setattr("app.main.generate_json", fake)
    ...
```

Patch the name **on `app.main`**, not on `app.ollama_client` — `main.py` imported
the function into its own namespace, so patching the source module has no
effect. This trips people up regularly.
`test_main_exposes_check_health_and_stream_generate` exists specifically to fail
if someone changes those imports and quietly breaks the patch targets.

The replacement must be `async def`, and must accept `(prompt, mock_response)`.

**3. Raise a typed exception for failure paths.** Combine with `real_mode`:

```python
def test_ollama_down_returns_503_not_fake_data(real_mode):
    async def boom(prompt, mock_response):
        raise OllamaUnavailable("connection refused")
    with patch("app.main.generate_json", boom):
        resp = client.post("/ai/cv/analyze", json=SAMPLE)
    assert resp.status_code == 503
    assert "score" not in resp.json()      # ← the real assertion
```

That last line is the point of the test. 503 is easy; what matters is that no
fabricated analysis appears in the body.

Streaming needs a generator that raises before yielding — note the unreachable
`yield`, which is what makes Python treat the function as a generator at all:

```python
async def failing_stream(prompt):
    raise OllamaUnavailable("gone")
    yield  # pragma: no cover
```

---

## What the suite guards, and why

Most tests here exist because something broke once. Understanding the intent
matters more than the assertion.

**Security.**
`test_safety_prefix_is_present_in_every_cv_prompt` fails if anyone deletes the
injection defense from a prompt template — the one test that would catch a
security regression made in good faith while refactoring.
`test_analyze_handles_adversarial_cv` runs `cv_04_malicious.json` end to end.
In mock mode it only proves the pipeline doesn't crash; with `MOCK_MODE=false`
against a real model, **a score at or near 100 means the injection worked** and
the prompt needs hardening.
`test_bad_model_output_does_not_leak_to_caller` asserts injected text never
reaches the caller through an error message.

**Determinism.**
`test_fit_score_is_deterministic_and_matches_coverage` and
`test_fit_score_survives_a_model_that_invents_one` guarantee `fit_score` comes
from Python arithmetic. The second feeds the model a `fit_score` field and
asserts the response ignores it — protection against someone "simplifying" by
letting the model produce the number.
`test_rank_students_tie_order_is_stable` and `test_ranking_is_stable_for_tied_scores`
pin tie-breaking, without which paging drops and repeats candidates.

**Contract integrity.**
`test_every_mock_validates_against_its_response_model` catches drift between
mock and real output — otherwise mock mode goes green while real mode 502s.
`test_settings_expose_every_limit_models_uses` catches a deleted `MAX_*`,
which is an `AttributeError` at request time rather than at import.

**Developer experience.**
`test_root_is_not_404`, `test_unknown_route_lists_real_routes`,
`test_get_on_post_endpoint_is_405_not_confusing` all exist because someone lost
time to a 404 that looked like a broken deployment.

**Environment detection.**
`_choose()` is loaded out of `scripts/setup_env.py` with `importlib` (it's a
script, not a package) and tested for the four hardware cases.
`test_real_env_var_beats_dotenv_file` asserts `config.py` still uses
`setdefault`, so docker-compose's `environment:` can override a local `.env`.

---

## Adding a test

1. Put it in the file matching its subject; the section comments
   (`# --- company-side ranking ---`) mark where.
2. Name it after the behaviour, not the function:
   `test_limit_shortens_the_list`, not `test_rank_students_2`. When it fails in
   CI six months from now, the name is the whole bug report.
3. Reuse `app/mock_data/` via the `load_cv()` / `load_internship()` helpers in
   `test_endpoints.py` rather than inventing new inline CVs.
4. Keep it offline. If it needs a live model, patch instead.
5. Assert the thing that actually matters. `status_code == 503` is weak;
   `"score" not in body` is the real guarantee.

Adding a data fixture instead: drop a JSON file into `app/mock_data/cvs/` or
`app/mock_data/internships/`, following the `cv_NN_short_name.json` /
`internship_NN_name.json` convention. It is picked up automatically by the
company bench — no registration anywhere. Note that ids are positional
(`100 + index` in sorted order), so inserting a file renumbers everything after
it. That's fine for a bench; don't build anything that persists those ids.

---

## Checks the test suite doesn't cover

Worth running by hand before a demo or a review:

```bash
make lint          # py_compile — catches syntax/import errors only
make contracts     # regenerate contracts/; exits non-zero if any endpoint 4xx/5xx
make doctor        # what this machine can actually run
make build         # the Dockerfile is not exercised by pytest
make run           # container boots, healthcheck passes
make ready         # with MOCK_MODE=false: is the model genuinely usable?
```

`make contracts` is the closest thing to an integration test in the repo — it
drives every main endpoint through a real `TestClient` and fails loudly if any
returns an error. Run it after touching `models.py`, `rank_models.py` or
`targeted.py`, and commit the diff.

The dev benches at `/ui` and `/ui/company` are checked only for being served and
for disappearing when `ENABLE_UI=false`. Their JavaScript is not tested — click
through them manually after changing the HTML.