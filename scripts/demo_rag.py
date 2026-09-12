#!/usr/bin/env python3
"""
Demo RAG against the real fixture pool — no UI needed.

    python3 scripts/demo_rag.py
    python3 scripts/demo_rag.py "your own question"

Loads every internship in app/mock_data/internships/, the same files the
company bench reads, and asks /ai/rag/ask a few questions your recommendation
endpoint has no field for. Run `make dev` in another terminal first.
"""

import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "http://localhost:8001"

QUESTIONS = [
    "Which internships involve Docker or Kubernetes?",
    "What companies offer remote AI internships?",
    "What skills come up most often across these internships?",
    "Are there any internships that don't require any programming?",
]


def load_internships() -> list:
    docs = []
    for path in sorted((ROOT / "app" / "mock_data" / "internships").glob("*.json")):
        try:
            docs.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return docs


def ask(question: str, documents: list) -> dict:
    payload = json.dumps({
        "question": question,
        "documents": documents,
        "document_type": "internship",
        "top_k": 5,
    }).encode()
    req = urllib.request.Request(f"{BASE}/ai/rag/ask", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def show(question: str, body: dict) -> None:
    print(f"\nQ: {question}")
    print(f"A: {body['answer']}")
    print(f"   mode={body['retrieval_mode']}  grounded={body['grounded']}  "
         f"retrieved={body['documents_retrieved']}/{body['documents_searched']}")
    for s in body["sources"]:
        mark = "*" if s["cited"] else " "
        print(f"   [{mark}] {s['id']:<20} {s['title']:<35} "
             f"via={s['matched_by']:<9} score={s['score']}")
    if body["invented_citations"]:
        print(f"   !! model cited but never retrieved: {body['invented_citations']}")


def main() -> int:
    docs = load_internships()
    if not docs:
        print(f"No internship fixtures found under "
             f"{ROOT / 'app' / 'mock_data' / 'internships'}")
        return 1

    print(f"Loaded {len(docs)} internships from disk.")

    questions = sys.argv[1:] or QUESTIONS
    for q in questions:
        try:
            show(q, ask(q, docs))
        except urllib.error.URLError as exc:
            print(f"\nCould not reach {BASE} — is `make dev` running? ({exc})")
            return 1
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())