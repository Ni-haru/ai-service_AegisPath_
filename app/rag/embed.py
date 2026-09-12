"""
Embeddings from Ollama, cached by content hash.

Two rules, both learned from the same failure mode as the rest of this
service:

  1. **Embedding failure is never fatal.** Every function here returns
     None or an empty result rather than raising. The caller falls back
     to BM25, and `/ai/rag/ask` answers with one retriever instead of
     two. A dead embedding model must degrade retrieval quality, not
     take the endpoint down.

  2. **Nothing is embedded twice.** The cache is keyed by
     `Document.content_hash`, so the same internship arriving in a
     hundred requests is embedded once, and an edited one is re-embedded
     because its hash changed. Without this, a 200-document request pays
     200 model calls every single time and the endpoint is unusable.

The cache persists to disk as JSON. Not a database, not a vector store —
at a few thousand vectors a dict is faster than anything with an index,
and a file that can be deleted to force a rebuild is easier to reason
about than a service.
"""

import json
import logging
import pathlib
from typing import Dict, List, Optional, Sequence

import httpx

from ..config import settings
from .corpus import Document

logger = logging.getLogger("ai-service.rag.embed")

# Cosine similarity on normalised vectors is a dot product, so vectors
# are normalised once at store time rather than on every comparison.
_EPSILON = 1e-9


class EmbeddingCache:
    """
    content_hash -> normalised vector.

    In memory for the process, backed by a JSON file so a restart does
    not re-embed a corpus that has not changed.
    """

    def __init__(self, path: Optional[pathlib.Path] = None):
        self.path = path or pathlib.Path(settings.RAG_CACHE_PATH)
        self.vectors: Dict[str, List[float]] = {}
        self.dirty = False
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            # The model is part of the key space: vectors from
            # nomic-embed-text and mxbai-embed-large are not comparable,
            # and mixing them silently produces nonsense rankings.
            if data.get("model") != settings.RAG_EMBED_MODEL:
                logger.info("Embedding cache was built with a different model — ignoring")
                return
            self.vectors = data.get("vectors", {})
            logger.info("Loaded %d cached embeddings", len(self.vectors))
        except (OSError, ValueError) as exc:
            # A corrupt cache is a performance problem, not an outage.
            logger.warning("Could not read embedding cache: %s", exc)

    def save(self) -> None:
        if not self.dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({
                "model": settings.RAG_EMBED_MODEL,
                "vectors": self.vectors,
            }), encoding="utf-8")
            self.dirty = False
        except OSError as exc:
            logger.warning("Could not write embedding cache: %s", exc)

    def get(self, content_hash: str) -> Optional[List[float]]:
        return self.vectors.get(content_hash)

    def put(self, content_hash: str, vector: List[float]) -> None:
        self.vectors[content_hash] = vector
        self.dirty = True

    def __len__(self) -> int:
        return len(self.vectors)


_cache: Optional[EmbeddingCache] = None


def get_cache() -> EmbeddingCache:
    global _cache
    if _cache is None:
        _cache = EmbeddingCache()
    return _cache


def set_cache(cache: Optional[EmbeddingCache]) -> None:
    """Test seam. Never called by the app."""
    global _cache
    _cache = cache


# ------------------------------------------------------------------ math

def normalise(vector: Sequence[float]) -> List[float]:
    magnitude = sum(v * v for v in vector) ** 0.5
    if magnitude < _EPSILON:
        return list(vector)
    return [v / magnitude for v in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """
    Dot product — both sides are already normalised.

    Pure Python on purpose. At a few hundred documents of 768 dimensions
    this is a fraction of a millisecond, and it keeps the service free of
    numpy, which is a large dependency to add for one loop.
    """
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


# ------------------------------------------------------------- the model

async def embed_texts(texts: Sequence[str]) -> Optional[List[List[float]]]:
    """
    Embed a batch. Returns None on any failure — caller falls back.

    Ollama's embedding API changed shape between versions, so both are
    handled: `/api/embed` takes a list and returns `embeddings`, the older
    `/api/embeddings` takes one string and returns `embedding`. Trying the
    batch endpoint first and falling back is cheaper than pinning a
    version in the README and hoping.
    """
    if not texts:
        return []
    if settings.MOCK_MODE:
        # No fabricated vectors. Mock mode returns nothing, retrieval
        # falls back to BM25, and the bench says so — the same honesty
        # rule as MOCK_MODERATE being empty.
        return None

    url = settings.OLLAMA_HOST.rstrip("/")
    timeout = httpx.Timeout(settings.OLLAMA_CONNECT_TIMEOUT,
                            read=settings.RAG_EMBED_TIMEOUT)

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{url}/api/embed", json={
                "model": settings.RAG_EMBED_MODEL,
                "input": list(texts),
            })
            if resp.status_code == 200:
                vectors = resp.json().get("embeddings")
                if isinstance(vectors, list) and len(vectors) == len(texts):
                    return [normalise(v) for v in vectors]

            # Older Ollama: one call per text.
            out: List[List[float]] = []
            for text in texts:
                r = await client.post(f"{url}/api/embeddings", json={
                    "model": settings.RAG_EMBED_MODEL,
                    "prompt": text,
                })
                r.raise_for_status()
                vector = r.json().get("embedding")
                if not isinstance(vector, list) or not vector:
                    return None
                out.append(normalise(vector))
            return out

    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            logger.warning(
                "Embedding model '%s' is not pulled — retrieval is lexical only. "
                "Fix: ollama pull %s",
                settings.RAG_EMBED_MODEL, settings.RAG_EMBED_MODEL)
        else:
            logger.warning("Embedding call failed: %s", exc)
        return None
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("Embedding unavailable, falling back to lexical: %s", exc)
        return None


async def embed_documents(docs: Sequence[Document]) -> Dict[str, List[float]]:
    """
    content_hash -> vector, for as many documents as could be embedded.

    Only uncached documents reach the model, and identical text is
    embedded once even when it appears under several ids. A partial
    result is returned rather than nothing: retrieval works on what it
    has, and the missing documents simply score zero on the vector side
    while still being reachable through BM25.
    """
    cache = get_cache()
    wanted: Dict[str, str] = {}          # hash -> text
    for doc in docs:
        h = doc.content_hash
        if cache.get(h) is None:
            wanted.setdefault(h, doc.text)

    if wanted:
        hashes = list(wanted)
        vectors = await embed_texts([wanted[h] for h in hashes])
        if vectors is None:
            logger.info("Embedding unavailable for %d documents", len(hashes))
        else:
            for h, vector in zip(hashes, vectors):
                cache.put(h, vector)
            cache.save()

    return {doc.content_hash: cache.get(doc.content_hash)
            for doc in docs if cache.get(doc.content_hash) is not None}


async def embed_query(question: str) -> Optional[List[float]]:
    """
    Embed one question. Not cached — questions repeat far less than
    documents do, and caching user text is a privacy decision nobody
    asked for.
    """
    vectors = await embed_texts([question])
    return vectors[0] if vectors else None