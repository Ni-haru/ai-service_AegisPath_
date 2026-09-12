"""
BM25 lexical retrieval. Pure stdlib, no model, no network.

Why this exists alongside embeddings rather than instead of them: on this
corpus the queries are half natural language and half exact tokens.
"Which internships need Docker?" is answered by finding the literal
string `Docker`, and an embedding model will happily rank a Kubernetes
posting above a Docker one because they are semantically adjacent.
Lexical retrieval does not have opinions about adjacency.

It also means retrieval keeps working with Ollama down, which is the
same argument that shapes `/ai/moderate`: the deterministic layer is the
one that must never need the model.

BM25 over TF-IDF because of length normalisation. A 40-line internship
with a full description otherwise beats a 4-line one on every query
simply by containing more words, and our corpus has both.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

# Standard defaults. k1 controls how fast term frequency saturates
# (mentioning Docker five times is not five times as relevant); b controls
# how hard length normalisation bites.
K1 = 1.2
B = 0.75

# Tokens keep +, #, . and - INSIDE them, so "C++", "C#", "Node.js" and
# "scikit-learn" survive tokenisation. Splitting on all punctuation turns
# C++ into "c" — which then matches every document containing the letter
# c as a word, in a corpus full of programming languages.
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#._-]*")

# Deliberately small. An aggressive stopword list removes "not", "no" and
# "without", which are exactly the words that flip a query's meaning.
_STOPWORDS = frozenset("""
a an and are as at be by for from has have how i in is it its of on or
that the this to was were what when where which who will with you your
""".split())


def tokenize(text: str) -> List[str]:
    tokens = []
    for match in _TOKEN.findall(text.lower()):
        token = match.strip(".-_")
        if token and token not in _STOPWORDS:
            tokens.append(token)
    return tokens


class BM25:
    """
    Built once per corpus, queried many times.

    Construction is O(total tokens) and querying is O(query terms ×
    documents containing them), so at a few hundred documents both are
    sub-millisecond and no index needs persisting.
    """

    def __init__(self, texts: Sequence[str], k1: float = K1, b: float = B):
        self.k1 = k1
        self.b = b
        self.docs: List[Counter] = [Counter(tokenize(t)) for t in texts]
        self.lengths: List[int] = [sum(d.values()) for d in self.docs]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.docs else 0.0

        # term -> {doc index: term frequency}
        self.postings: Dict[str, Dict[int, int]] = {}
        for i, counts in enumerate(self.docs):
            for term, tf in counts.items():
                self.postings.setdefault(term, {})[i] = tf

        self.n = len(self.docs)
        self.idf: Dict[str, float] = {}
        for term, posting in self.postings.items():
            df = len(posting)
            # The +1 inside the log keeps idf positive. Without it a term
            # appearing in more than half the documents scores NEGATIVE,
            # so a document containing the query word ranks below one that
            # does not — which looks like the ranker being broken.
            self.idf[term] = math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def score_all(self, query: str) -> List[float]:
        """One score per document, in corpus order. Zero means no overlap."""
        scores = [0.0] * self.n
        if not self.n or not self.avg_length:
            return scores

        for term in tokenize(query):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf[term]
            for i, tf in posting.items():
                norm = 1 - self.b + self.b * (self.lengths[i] / self.avg_length)
                scores[i] += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * norm)
        return scores

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        (index, score) for the best documents, best first.

        Documents scoring exactly zero share no query term with the
        question and are dropped rather than padded in. Returning K
        results regardless of relevance is how a RAG system ends up citing
        an unrelated document with confidence.

        Ties break on index, so identical corpora return identical
        ordering — the same rule the ranking modules follow.
        """
        scored = [(i, s) for i, s in enumerate(self.score_all(query)) if s > 0]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]


def keyword_overlap(query: str, text: str) -> float:
    """
    Fraction of query terms present in the text.

    Not used for ranking — `ground.py` uses it to sanity-check that a
    retrieved document has any lexical connection to the question at all,
    which catches the case where the embedding backend returns its usual
    K documents for a query about something the corpus does not contain.
    """
    terms = set(tokenize(query))
    if not terms:
        return 0.0
    present = set(tokenize(text))
    return len(terms & present) / len(terms)