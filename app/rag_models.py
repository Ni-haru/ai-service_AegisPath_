"""
Contract for POST /ai/rag/ask.

The service holds no corpus: documents arrive in the request, exactly as
internships arrive at `/ai/recommend`. That keeps `/ai/rag/ask` stateless
and consistent with every other endpoint here, and it means there is no
copy of the platform's data for us to keep in sync.

The cost is a cap on how much can be searched per call. `MAX_RAG_DOCUMENTS`
is that cap, and it is the number to revisit when a pgvector-backed
retriever lands — at which point the backend sends a filter instead of a
payload and this model grows an optional `filter` field.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .config import settings
from .rag.corpus import DOCUMENT_TYPES

SCHEMA_VERSION = "1.0"

DocumentType = Literal["internship", "company", "student"]


class RagAskRequest(BaseModel):
    question: str = Field(min_length=3)

    # Raw records — the same JSON the backend already has. Converting them
    # into documents is our job, not the caller's, so the frontend never
    # has to know what a chunk is.
    documents: List[Dict[str, Any]] = Field(default_factory=list)
    document_type: DocumentType = "internship"

    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _question_length(cls, v: str) -> str:
        if len(v) > settings.MAX_RAG_QUESTION_CHARS:
            raise ValueError(
                f"question too long (max {settings.MAX_RAG_QUESTION_CHARS} chars)")
        return v

    @field_validator("documents")
    @classmethod
    def _document_count(cls, v: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not v:
            raise ValueError("documents must not be empty — "
                             "there is nothing to retrieve from")
        if len(v) > settings.MAX_RAG_DOCUMENTS:
            raise ValueError(
                f"too many documents (max {settings.MAX_RAG_DOCUMENTS}). "
                f"Filter before sending, or paginate.")
        return v


class RagSource(BaseModel):
    """
    One retrieved document. Returned whether or not the answer cited it,
    because "what was retrieved" and "what was used" are different
    questions and the gap between them is the interesting one.
    """
    id: str
    type: str
    title: str
    rank: int = Field(ge=1)
    score: float
    matched_by: Literal["lexical", "semantic", "both"]
    cited: bool = False

    @field_validator("type")
    @classmethod
    def _known_type(cls, v: str) -> str:
        if v not in DOCUMENT_TYPES:
            raise ValueError(f"unknown document type: {v!r}")
        return v


class RagAskResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    answer: str
    sources: List[RagSource] = Field(default_factory=list)

    grounded: bool = Field(
        description="Every claim traces to a retrieved document. False means "
                    "show the sources and let the reader judge, or show nothing."
    )
    retrieval_mode: Literal["hybrid", "lexical", "none"] = Field(
        description="Which retrievers ran. 'lexical' means embeddings were "
                    "unavailable and BM25 answered alone."
    )
    documents_searched: int
    documents_retrieved: int

    # Ids the model cited that were never retrieved. Stripped from the
    # answer before it is returned; surfaced here because a model that
    # invents sources is a fact worth logging and alerting on, not a
    # detail to swallow.
    invented_citations: List[str] = Field(default_factory=list)