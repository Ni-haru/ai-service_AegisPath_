"""
Grounding: the deterministic guard on a generated answer.

This is the RAG equivalent of `scoring.py` overwriting the model's score
and `decide()` ignoring the model's action. The model writes prose and
names its sources. **Python checks the sources.**

Three checks, all pure functions of (answer, retrieved set):

  1. Every cited id was actually retrieved. A model that invents
     `[internship:99]` gets the citation stripped, because a fabricated
     source is worse than no source — it survives a skim and fails an
     audit.
  2. The answer is not empty of support. If nothing valid remains, the
     answer is marked `grounded: false` and the caller can refuse to show
     it.
  3. Retrieval found something at all. When it did not, the model is
     never called: an empty context reliably produces a confident answer
     assembled from training data, which is the single most damaging
     failure mode a RAG system has.

What this does NOT do is check whether the answer is *true*. Verifying a
claim against its source needs judgement, and a system that pretends to
do it would be worse than one that admits it does not — the same reason
`postcheck.py` refuses to rewrite opinions.
"""

import re
from typing import List, NamedTuple, Sequence, Set

# Matches [internship:17] and [company:4] — the label format build_context
# hands to the model.
_CITATION = re.compile(r"\[([a-z_]+:[A-Za-z0-9_.-]+)\]")

MAX_ANSWER_CHARS = 2000


class Grounded(NamedTuple):
    answer: str
    cited_ids: List[str]          # verified, in order of first appearance
    invented_ids: List[str]       # stripped — logged, never returned as sources
    grounded: bool


def extract_citations(text: str) -> List[str]:
    """Cited ids, deduplicated, in order of first appearance."""
    seen: List[str] = []
    for match in _CITATION.findall(text or ""):
        if match not in seen:
            seen.append(match)
    return seen


def ground(answer: str, retrieved_ids: Sequence[str]) -> Grounded:
    """
    Verify an answer against what was actually retrieved.

    Invented citations are removed from the prose rather than left in
    with a warning attached. A warning nobody reads still leaves a
    plausible-looking `[internship:99]` in text a student may screenshot.
    """
    answer = " ".join((answer or "").split())[:MAX_ANSWER_CHARS]
    valid: Set[str] = set(retrieved_ids)

    cited = extract_citations(answer)
    good = [c for c in cited if c in valid]
    invented = [c for c in cited if c not in valid]

    if invented:
        # Removing a bracket mid-sentence strands whatever joined it to
        # the rest — "See and [x]", "[a],, [b]". Marking the hole with a
        # sentinel first means the joining word or comma can be matched
        # on whichever side it actually sits, which a plain replace
        # cannot see.
        sentinel = "\x00"
        for bad in invented:
            answer = answer.replace(f"[{bad}]", sentinel)

        answer = re.sub(rf"\s*(?:,\s*)?(?:and|or)\s*{sentinel}", "", answer)
        answer = re.sub(rf"{sentinel}\s*(?:,\s*)?(?:and|or)\s*", "", answer)
        answer = re.sub(rf"\s*,\s*{sentinel}", "", answer)
        answer = re.sub(rf"{sentinel}\s*,\s*", "", answer)
        answer = answer.replace(sentinel, "")

        answer = re.sub(r"\s+([.,;:!?])", r"\1", answer)
        answer = re.sub(r"\s{2,}", " ", answer)

    answer = answer.strip()
    return Grounded(
        answer=answer,
        cited_ids=good,
        invented_ids=invented,
        # An answer citing nothing is not necessarily wrong — "none of
        # these internships mention Rust" is a correct, useful answer with
        # no citation. So grounding requires either a valid citation or an
        # explicit refusal, and the refusal is produced by us, not the
        # model. See `no_context_answer`.
        grounded=bool(good),
    )


def no_context_answer(question: str) -> str:
    """
    What we say when retrieval found nothing.

    Written here, in Python, and the model is never invoked. Asking a
    model to answer from an empty context is asking it to answer from
    memory while the surrounding UI says "based on your data" — the
    failure that makes people stop trusting a RAG feature entirely.
    """
    return ("I could not find anything relevant in the provided documents, "
            "so I have no grounded answer to give. Try rephrasing, or widen "
            "the set of documents being searched.")


def is_refusal(answer: str) -> bool:
    """
    Did the model decline for lack of support?

    Checked so an honest refusal is not reported as ungrounded. Prompted
    for explicitly, so the phrasing is ours rather than guessed at.
    """
    lowered = (answer or "").lower()
    return any(phrase in lowered for phrase in (
        "not in the provided documents",
        "no relevant information",
        "cannot answer from the provided",
        "could not find anything relevant",
    ))