#!/usr/bin/env python3
"""
Export the API contract as JSON files.

Writes to contracts/:
    openapi.json          the whole API — import into Postman/Insomnia,
                          or generate a typed frontend client from it
    schemas/*.json        JSON Schema per request/response model, for
                          validating payloads on either side
    examples/*.json       real responses captured from the running app

Why files and not a wiki page: these are generated from the code, so
they cannot drift. If someone renames a field, `make contracts` shows
the diff in git and the frontend sees it in review instead of at 2am.

Commit the contracts/ folder. Run `make contracts` after any change to
models.py or rank_models.py.
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import os
os.environ["MOCK_MODE"] = "true"  # examples must not need a live Ollama

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app import models, rank_models  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "contracts"

MODELS = [
    models.AnalyzeRequest, models.AnalyzeResponse,
    models.ImproveRequest, models.ImproveResponse,
    models.SkillsExtractRequest, models.SkillsExtractResponse,
    models.RecommendRequest, models.RecommendResponse,
    rank_models.RankStudentsRequest, rank_models.RankStudentsResponse,
]

# Requests chosen to be realistic, not minimal — a frontend developer
# should be able to paste these straight into a fetch() and see the
# shape they'll actually get back.
CALLS = [
    ("analyze", "POST", "/ai/cv/analyze", {
        "cv": {
            "education": ["1337 Coding School — Common Core"],
            "skills": ["Python", "Docker", "FastAPI", "C"],
            "projects": ["ft_transcendence — microservices platform with self-hosted LLM"],
            "experience": [],
        }
    }),
    ("improve", "POST", "/ai/cv/improve", {
        "section": "projects",
        "content": "I made a website with docker and some AI stuff.",
    }),
    ("skills", "POST", "/ai/cv/skills", {
        "cv": {"skills": ["Python", "Docker", "Prometheus"], "projects": ["WAF configuration"]}
    }),
    ("recommend", "POST", "/ai/recommend", {
        "student": {
            "skills": ["Python", "Docker", "FastAPI"],
            "education": ["1337 Coding School"],
            "projects": ["ft_transcendence"],
        },
        "internships": [
            {"id": 1, "title": "AI Engineering Intern", "required_skills": ["Python", "PyTorch", "Docker"]},
            {"id": 2, "title": "Security Analyst Intern", "required_skills": ["Networking", "Linux"]},
            {"id": 3, "title": "Backend Intern", "required_skills": ["Python", "FastAPI"]},
        ],
    }),
    ("rank_students", "POST", "/ai/rank/students", {
        "internship": {"id": 1, "title": "AI Engineering Intern",
                       "required_skills": ["Python", "PyTorch", "Docker"]},
        "students": [
            {"id": 101, "skills": ["Python", "Docker", "PyTorch"]},
            {"id": 102, "skills": ["Python", "Docker"]},
            {"id": 103, "skills": ["Java"]},
        ],
        "min_score": 0.0,
    }),
    ("health_ready", "GET", "/health/ready", None),
]


def write(path: pathlib.Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys so regenerating produces a stable diff instead of noise
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"  {path.relative_to(ROOT)}")


def main() -> int:
    print("OpenAPI:")
    write(OUT / "openapi.json", app.openapi())

    print("Schemas:")
    for m in MODELS:
        write(OUT / "schemas" / f"{m.__name__}.json", m.model_json_schema())

    print("Examples:")
    client = TestClient(app)
    failures = []
    for name, method, path, payload in CALLS:
        resp = client.request(method, path, json=payload)
        write(OUT / "examples" / f"{name}.json", {
            "request": {"method": method, "path": path, "body": payload},
            "response": {"status": resp.status_code, "body": resp.json()},
        })
        if resp.status_code >= 400:
            failures.append(f"{method} {path} -> {resp.status_code}")

    if failures:
        # Loud failure: a contract exported from broken endpoints is
        # worse than no contract, because people trust it.
        print("\nFAILED — these endpoints did not return 2xx:")
        for f in failures:
            print(f"  {f}")
        return 1

    print(f"\nWrote contract to {OUT.relative_to(ROOT)}/ — commit it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())