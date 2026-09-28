"""
Retrieval: two backends, fused.

The `Retriever` protocol exists so a pgvector-backed retriever can be
dropped in later without touching the endpoint. Everything above this
module sees `retrieve(question, documents, top_k) -> [Retrieved]` and
nothing else.

Fusion is **reciprocal rank**, not a weighted sum of scores. BM25 scores
are unbounded and depend on corpus statistics; cosine similarities live in
[-1, 1] and cluster tightly around 0.6-0.8 for a small embedding model.
Adding those two numbers together, with or without weights, means the
weight that works on one corpus is wrong on the next. RRF only reads
*positions*, so it needs no calibration and cannot be broken by a corpus
whose BM25 scores happen to run large.

    score(d) = Σ  1 / (k + rank_in_that_list(d))

k=60 is the value from the original paper; it damps the top of each list
so a single retriever cannot dominate on rank alone.
"""

import logging
from typing import Dict, List, NamedTuple, Optional, Sequence

from .bm25 import BM25
from .corpus import Document
from .embed import cosine, embed_documents, embed_query

logger = logging.getLogger("ai-service.rag.retrieve")

RRF_K = 60

# A document with no meaningful similarity is not a weak match, it is a
# non-match. Returning it fills a context slot with something the answer
# cannot use. There is no lexical equivalent of this threshold because
# BM25 already drops zero-scoring documents before they reach fusion.
MIN_VECTOR_SIMILARITY = 0.35


class Retrieved(NamedTuple):
    document: Document
    score: float               # fused, comparable only within one result set
    rank: int                  # 1-based, what the answer cites
    lexical_rank: Optional[int]
    vector_rank: Optional[int]

    def as_source(self) -> dict:
        """The shape `/ai/rag/ask` returns in `sources`."""
        return {
            "id": self.document.id,
            "type": self.document.type,
            "title": self.document.title,
            "rank": self.rank,
            "score": round(self.score, 4),
            "matched_by": self.matched_by,
        }

    @property
    def matched_by(self) -> str:
        """
        Which retriever found this, shown in the bench.

        Worth surfacing: "both" is a strong signal, and a document found
        only by the vector side is exactly the case to look at when an
        answer goes wrong.
        """
        if self.lexical_rank is not None and self.vector_rank is not None:
            return "both"
        if self.lexical_rank is not None:
            return "lexical"
        return "semantic"


def _rrf(rankings: Sequence[Dict[str, int]]) -> Dict[str, float]:
    """Fuse rank lists. Absent from a list simply contributes nothing."""
    fused: Dict[str, float] = {}
    for ranking in rankings:
        for doc_id, rank in ranking.items():
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return fused


def lexical_ranking(question: str, documents: Sequence[Document],
                    depth: int) -> Dict[str, int]:
    """doc id -> 1-based rank, for documents BM25 considers relevant at all."""
    if not documents:
        return {}
    index = BM25([d.text for d in documents])
    hits = index.search(question, top_k=depth)
    return {documents[i].id: rank for rank, (i, _) in enumerate(hits, start=1)}


async def vector_ranking(question: str, documents: Sequence[Document],
                         depth: int) -> Dict[str, int]:
    """
    Same, from embeddings. Empty dict when the model is unavailable —
    the caller then runs on BM25 alone rather than failing.
    """
    if not documents:
        return {}

    query_vector = await embed_query(question)
    if query_vector is None:
        return {}

    vectors = await embed_documents(documents)
    if not vectors:
        return {}

    scored = []
    for doc in documents:
        vector = vectors.get(doc.content_hash)
        if vector is None:
            continue
        similarity = cosine(query_vector, vector)
        if similarity >= MIN_VECTOR_SIMILARITY:
            scored.append((similarity, doc.id))

    # Tie-break on id so identical corpora rank identically, matching the
    # rule the rest of the service follows.
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return {doc_id: rank for rank, (_, doc_id) in enumerate(scored[:depth], start=1)}


async def retrieve(question: str, documents: Sequence[Document],
                   top_k: int = 5) -> List[Retrieved]:
    """
    The one function above this module needs.

    Each backend is asked for more than `top_k` (`depth`) before fusion,
    because a document ranked 8th by one retriever and 2nd by the other
    is often the right answer — and it can only be found if both lists
    run deeper than the final cut.
    """
    if not question.strip() or not documents:
        return []

    depth = max(top_k * 3, 10)
    by_id = {d.id: d for d in documents}

    lexical = lexical_ranking(question, documents, depth)
    vector = await vector_ranking(question, documents, depth)

    if not vector:
        logger.info("Retrieval is lexical only (embeddings unavailable)")

    fused = _rrf([lexical, vector])
    ordered = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))

    results = []
    for rank, (doc_id, score) in enumerate(ordered[:top_k], start=1):
        results.append(Retrieved(
            document=by_id[doc_id],
            score=score,
            rank=rank,
            lexical_rank=lexical.get(doc_id),
            vector_rank=vector.get(doc_id),
        ))
    return results


def retrieval_mode(results: Sequence[Retrieved]) -> str:
    """`hybrid`, `lexical` or `none` — reported in the response."""
    if not results:
        return "none"
    if any(r.vector_rank is not None for r in results):
        return "hybrid"
    return "lexical"


def build_context(results: Sequence[Retrieved], max_chars: int) -> str:
    """
    The context block handed to the model.

    Each document is labelled with the exact id the model must cite. Ids
    are quoted back in the answer and verified in `ground.py`, so the
    label is not decoration — it is the mechanism.

    Truncation is per document and by whole documents, never mid-way
    through the last one: half an internship reads as a complete one that
    happens to require nothing, which is worse than its absence.
    """
    blocks: List[str] = []
    used = 0
    for r in results:
        block = f"[{r.document.id}] {r.document.title}\n{r.document.text}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(blocks)