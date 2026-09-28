"""
RAG tests.

The load-bearing ones are under "the model cannot invent a source" and
"an empty context never reaches the model". Everything else is coverage;
those two are the architecture.

No test needs the embedding model. Vector ranking is exercised by
patching `embed_texts`, so the suite stays offline like the rest.
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag.bm25 import BM25, keyword_overlap, tokenize
from app.rag.corpus import Document, build_corpus, from_internship, to_document
from app.rag.embed import EmbeddingCache, cosine, normalise, set_cache
from app.rag.ground import extract_citations, ground, is_refusal, no_context_answer
from app.rag.retrieve import build_context, retrieval_mode

client = TestClient(app)

@pytest.fixture(autouse=True)
def isolated_embedding_cache(tmp_path):
    """
    A fresh cache per test.

    The cache is process-global, so without this one test's vectors
    reach the next — and a leaked vector of the wrong dimensionality
    scores 0.0 against every query, which reads as "retrieval broke"
    rather than "the previous test left something behind". Teardown in
    the test body only runs when the test passes, which is precisely
    when it isn't needed.
    """
    set_cache(EmbeddingCache(tmp_path / "rag_cache.json"))
    yield
    set_cache(None)
    
INTERNSHIPS = [
    {"id": 1, "title": "AI Engineering Intern",
     "required_skills": ["Python", "PyTorch", "Docker"],
     "description": "Work with the ML team on model serving.",
     "location": "Rabat", "remote": True},
    {"id": 2, "title": "Backend Intern",
     "required_skills": ["Python", "FastAPI", "PostgreSQL"]},
    {"id": 3, "title": "DevOps Intern",
     "required_skills": ["Docker", "Kubernetes", "Terraform"]},
    {"id": 4, "title": "Graphic Design Intern",
     "required_skills": ["Photoshop", "Illustrator"]},
]


def _ask(question: str, docs=None, **kw):
    return client.post("/ai/rag/ask", json={
        "question": question,
        "documents": docs if docs is not None else INTERNSHIPS,
        **kw,
    })


# ---------------- the model cannot invent a source ----------------

def test_invented_citation_is_stripped_from_the_answer():
    """
    The RAG equivalent of the score never coming from the model. A
    fabricated source is worse than no source: it survives a skim and
    fails an audit.
    """
    g = ground("Try [internship:1] and [internship:99].",
               ["internship:1", "internship:2"])
    assert "internship:99" not in g.answer
    assert g.cited_ids == ["internship:1"]
    assert g.invented_ids == ["internship:99"]


def test_stripping_a_citation_leaves_readable_prose():
    g = ground("Look at [internship:1] and [internship:99].", ["internship:1"])
    assert " ." not in g.answer
    assert "  " not in g.answer


def test_an_answer_citing_only_invented_sources_is_not_grounded():
    g = ground("Definitely [internship:404].", ["internship:1"])
    assert g.grounded is False
    assert g.cited_ids == []


def test_citations_are_deduplicated_in_order():
    assert extract_citations("[a:1] then [b:2] then [a:1]") == ["a:1", "b:2"]


def test_a_refusal_is_recognised_rather_than_reported_as_ungrounded():
    assert is_refusal("There is no relevant information in these documents.")
    assert not is_refusal("The AI internship requires Python.")


# ---------------- empty context never reaches the model ----------------

def test_no_matching_documents_returns_a_refusal_without_calling_the_model():
    """
    A model given an empty context answers confidently from training
    data while the UI says "based on your documents". That is the single
    most damaging thing a RAG feature can do.
    """
    calls = []

    async def counting(prompt, mock_response):
        calls.append(prompt)
        return {"answer": "Sure, here are three great internships!"}

    with patch("app.main.generate_json", counting):
        body = _ask("Which internships require Rust and Erlang?").json()

    assert calls == []
    assert body["grounded"] is False
    assert body["documents_retrieved"] == 0
    assert body["retrieval_mode"] == "none"
    assert "could not find" in body["answer"].lower()


def test_the_refusal_text_is_ours_not_the_models():
    assert "grounded answer" in no_context_answer("anything")


# ---------------- BM25 ----------------

def test_language_names_survive_tokenisation():
    """
    Splitting on all punctuation turns C++ into "c", which then matches
    every document containing the letter c as a word — in a corpus full
    of programming languages.
    """
    assert tokenize("C++ and C# with Node.js and scikit-learn") == [
        "c++", "c#", "node.js", "scikit-learn"]


def test_exact_skill_lookup_ranks_the_right_document_first():
    index = BM25([d["title"] + " " + " ".join(d["required_skills"])
                  for d in INTERNSHIPS])
    top = index.search("Which internships need Kubernetes?", top_k=1)
    assert top and top[0][0] == 2          # DevOps


def test_a_term_in_no_document_returns_nothing_rather_than_padding():
    """
    Returning K results regardless of relevance is how a RAG system ends
    up citing an unrelated document with confidence.
    """
    index = BM25([d["title"] for d in INTERNSHIPS])
    assert index.search("Rust systems programming", top_k=5) == []


def test_scores_are_never_negative_for_a_common_term():
    """
    Without the +1 in the idf formula, a term in more than half the
    corpus scores negative and a document containing the query word ranks
    below one that does not.
    """
    index = BM25(["python docker", "python fastapi", "python django"])
    assert all(s >= 0 for s in index.score_all("python"))


def test_length_normalisation_stops_long_documents_winning_on_size():
    short = "Docker internship"
    padded = "Docker internship " + ("filler text about many other things " * 40)
    index = BM25([short, padded])
    scores = index.score_all("docker")
    assert scores[0] > scores[1]


def test_ties_break_on_index_so_ordering_is_stable():
    index = BM25(["python", "python", "python"])
    assert [i for i, _ in index.search("python", top_k=3)] == [0, 1, 2]


def test_empty_corpus_does_not_divide_by_zero():
    assert BM25([]).search("anything") == []


def test_keyword_overlap_measures_query_coverage():
    assert keyword_overlap("docker kubernetes", "Docker and Kubernetes") == 1.0
    assert keyword_overlap("rust", "Docker and Kubernetes") == 0.0
    assert keyword_overlap("", "anything") == 0.0


# ---------------- documents ----------------

def test_a_sparse_internship_produces_a_short_document_not_empty_labels():
    doc = from_internship({"id": 2, "title": "Backend Intern",
                           "required_skills": ["Python"]})
    assert "Description:" not in doc.text
    assert "Title: Backend Intern" in doc.text


def test_document_id_is_stable_and_quotable():
    assert from_internship({"id": 17, "title": "X"}).id == "internship:17"


def test_content_hash_tracks_the_text_not_the_record():
    """That property is the whole cache-invalidation story."""
    a = from_internship({"id": 1, "title": "AI Intern", "required_skills": ["Python"]})
    b = from_internship({"id": 2, "title": "AI Intern", "required_skills": ["Python"]})
    c = from_internship({"id": 1, "title": "AI Intern", "required_skills": ["Go"]})
    assert a.content_hash == b.content_hash     # same text, one embedding
    assert a.content_hash != c.content_hash     # edited, re-embedded


def test_a_record_with_no_usable_text_is_dropped_not_raised():
    assert to_document({}, "internship") is None
    assert to_document({"id": 1}, "internship") is None


def test_unknown_document_type_returns_none():
    assert to_document({"id": 1, "title": "X"}, "nonsense") is None


def test_duplicate_records_do_not_take_two_context_slots():
    docs = build_corpus(INTERNSHIPS + INTERNSHIPS, "internship")
    assert len(docs) == len(INTERNSHIPS)


def test_list_fields_are_flattened_with_labels():
    text = from_internship(INTERNSHIPS[0]).text
    assert "Required skills: Python, PyTorch, Docker" in text


# ---------------- embeddings ----------------

def test_normalised_vectors_make_cosine_a_dot_product():
    a = normalise([3.0, 4.0])
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9
    assert abs(cosine(a, a) - 1.0) < 1e-9


def test_zero_vector_does_not_divide_by_zero():
    assert normalise([0.0, 0.0]) == [0.0, 0.0]


def test_mismatched_dimensions_score_zero_rather_than_raising():
    assert cosine([1.0, 0.0], [1.0, 0.0, 0.0]) == 0.0


def test_cache_ignores_vectors_built_with_a_different_model(tmp_path):
    """
    Vectors from two embedding models are not comparable, and mixing them
    silently produces nonsense rankings.
    """
    import json
    from app.config import settings

    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"model": "some-other-model",
                                "vectors": {"abc": [1.0, 0.0]}}))
    cache = EmbeddingCache(path)
    assert len(cache) == 0


def test_a_corrupt_cache_is_a_performance_problem_not_an_outage(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("{ not json")
    assert len(EmbeddingCache(path)) == 0


def test_documents_are_embedded_once_across_requests(tmp_path):
    """Without this a 200-document request pays 200 model calls every time."""
    import asyncio

    from app.rag.embed import embed_documents

    set_cache(EmbeddingCache(tmp_path / "c.json"))
    docs = build_corpus(INTERNSHIPS, "internship")
    calls = []

    async def fake(texts):
        calls.append(list(texts))
        return [normalise([1.0] + [0.0] * 7) for _ in texts]

    with patch("app.rag.embed.embed_texts", fake):
        asyncio.run(embed_documents(docs))
        asyncio.run(embed_documents(docs))       # same corpus again

    assert len(calls) == 1
    assert len(calls[0]) == len(docs)
    set_cache(None)


# ---------------- retrieval ----------------

def test_retrieval_runs_lexically_when_embeddings_are_unavailable():
    import asyncio

    from app.rag.retrieve import retrieve

    docs = build_corpus(INTERNSHIPS, "internship")

    async def unavailable(texts):
        return None

    with patch("app.rag.embed.embed_texts", unavailable):
        results = asyncio.run(retrieve("Docker internships", docs, top_k=3))

    assert results
    assert retrieval_mode(results) == "lexical"
    assert all(r.vector_rank is None for r in results)


def test_matched_by_reports_which_retriever_found_each_document():
    import asyncio

    from app.rag.retrieve import retrieve

    docs = build_corpus(INTERNSHIPS, "internship")

    async def fake(texts):
        # Everything near-identical, so the vector side ranks everything
        # and the lexical side ranks only what shares a term.
        return [normalise([1.0, 0.01 * i]) for i, _ in enumerate(texts)]

    with patch("app.rag.embed.embed_texts", fake):
        results = asyncio.run(retrieve("Docker", docs, top_k=4))

    assert {r.matched_by for r in results} <= {"lexical", "semantic", "both"}
    assert retrieval_mode(results) == "hybrid"


def test_context_labels_every_document_with_the_id_to_cite():
    """The label is not decoration — it is how grounding works."""
    import asyncio

    from app.rag.retrieve import retrieve

    docs = build_corpus(INTERNSHIPS, "internship")

    async def unavailable(texts):
        return None

    with patch("app.rag.embed.embed_texts", unavailable):
        results = asyncio.run(retrieve("Docker", docs, top_k=2))

    context = build_context(results, max_chars=10_000)
    for r in results:
        assert f"[{r.document.id}]" in context


def test_context_truncates_by_whole_documents():
    """Half an internship reads as a complete one requiring nothing."""
    import asyncio

    from app.rag.retrieve import retrieve

    docs = build_corpus(INTERNSHIPS, "internship")

    async def unavailable(texts):
        return None

    with patch("app.rag.embed.embed_texts", unavailable):
        results = asyncio.run(retrieve("Python Docker", docs, top_k=4))

    context = build_context(results, max_chars=120)
    assert context.count("---") <= 1
    assert context.endswith(results[0].document.text) or "---" in context


def test_empty_question_or_corpus_retrieves_nothing():
    import asyncio

    from app.rag.retrieve import retrieve

    assert asyncio.run(retrieve("", build_corpus(INTERNSHIPS, "internship"))) == []
    assert asyncio.run(retrieve("Docker", [])) == []


# ---------------- endpoint ----------------

def test_ask_returns_an_answer_with_sources():
    body = _ask("Which internships require Docker?").json()
    assert body["schema_version"] == "1.0"
    assert body["sources"]
    assert body["documents_searched"] == len(INTERNSHIPS)
    assert all(s["rank"] >= 1 for s in body["sources"])


def test_sources_report_whether_the_answer_actually_cited_them():
    """
    'What was retrieved' and 'what was used' are different questions, and
    the gap between them is the interesting one.
    """
    body = _ask("Which internships require Docker?").json()
    assert all("cited" in s for s in body["sources"])


def test_invented_citations_are_reported_not_swallowed():
    async def liar(prompt, mock_response):
        return {"answer": "See [internship:1] and [internship:9999]."}

    with patch("app.main.generate_json", liar):
        body = _ask("Which internships require Docker?").json()

    assert "internship:9999" in body["invented_citations"]
    assert "internship:9999" not in body["answer"]


def test_empty_document_list_is_rejected():
    resp = client.post("/ai/rag/ask", json={"question": "anything", "documents": []})
    assert resp.status_code == 422


def test_too_many_documents_is_rejected():
    many = [{"id": i, "title": f"Role {i}"} for i in range(5000)]
    assert _ask("x" * 10, docs=many).status_code == 422


def test_a_one_character_question_is_rejected():
    assert _ask("a").status_code == 422


def test_top_k_is_bounded():
    assert _ask("Docker", top_k=0).status_code == 422
    assert _ask("Docker", top_k=999).status_code == 422


def test_model_failure_degrades_to_sources_without_a_500():
    """
    Retrieval is deterministic and already correct, so a dead model must
    cost the prose, not the answer. Same rule as explanations on
    /ai/rank/students.
    """
    from app.ollama_client import OllamaUnavailable

    async def down(prompt, mock_response):
        raise OllamaUnavailable("connection refused")

    with patch("app.main.generate_json", down):
        resp = _ask("Which internships require Docker?")

    assert resp.status_code == 200
    body = resp.json()
    assert body["sources"]
    assert body["grounded"] is False

# --------------------------------------------------------------- invariants

def test_every_declared_document_type_has_a_converter():
    """
    A type listed in DOCUMENT_TYPES but missing from _CONVERTERS passes
    validation, converts nothing, and returns a polite "found nothing" —
    indistinguishable from an empty corpus. This drifted once already
    ("skill" and "note" were declared for months with no converter), so
    the invariant is pinned rather than trusted.
    """
    from app.rag.corpus import DOCUMENT_TYPES, _CONVERTERS

    assert set(DOCUMENT_TYPES) == set(_CONVERTERS), (
        "DOCUMENT_TYPES and _CONVERTERS disagree: "
        f"{set(DOCUMENT_TYPES) ^ set(_CONVERTERS)}"
    )


def test_request_model_accepts_exactly_the_convertible_types():
    """The public contract must not advertise a type retrieval cannot serve."""
    import typing
    from app.rag.corpus import DOCUMENT_TYPES
    from app.rag_models import DocumentType

    assert set(typing.get_args(DocumentType)) == set(DOCUMENT_TYPES)


def test_embedding_cache_path_is_not_committed():
    """
    The cache holds model-specific vectors and reaches megabytes on a
    real corpus. It is written inside the app tree, so .gitignore is the
    only thing standing between it and the repo.
    """
    import pathlib
    from app.config import settings

    gitignore = (pathlib.Path(__file__).parent.parent / ".gitignore").read_text()
    cache_name = pathlib.Path(settings.RAG_CACHE_PATH).name
    assert cache_name in gitignore, f"{cache_name} must be gitignored"
