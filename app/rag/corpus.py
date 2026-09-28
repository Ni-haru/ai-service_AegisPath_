"""
The retrieval unit.

One document per entity, never one giant blob. Embedding a 200-internship
JSON file produces a single vector that means nothing: retrieval can only
return "the whole corpus" or "nothing". Chunking is not an optimisation
here, it is what makes retrieval possible at all.

A Document is deliberately thin — an id, a type, text, and metadata. It
carries no vector. Vectors live in the cache keyed by `content_hash`, so
the same internship arriving in ten requests is embedded once, and an
internship whose description changed gets a new hash and is re-embedded
automatically. That is the whole cache-invalidation story.

`text` is what gets searched. It is built by flattening the entity into
labelled lines, because both retrievers read it: BM25 tokenises it, and
the embedding model reads it as prose. Labels ("Required skills: …")
help the second one and cost the first one nothing.
"""

import hashlib
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

# Types a document can be. Closed, because retrieval filters on it and a
# typo'd type would silently match nothing.
#
# This tuple must stay in step with `_CONVERTERS` below: a type listed
# here but missing a converter passes validation, produces no documents,
# and returns a polite "nothing found" — a silent no-op that looks like
# an empty corpus rather than the misconfiguration it is. "skill" and
# "note" were listed here before they had converters; they are out until
# they have them.
DOCUMENT_TYPES = ("internship", "company", "student")

MAX_DOC_CHARS = 4000       # per document, before hashing
MAX_FIELD_ITEMS = 40       # per list field when flattening


class Document(NamedTuple):
    id: str                # "internship:17" — stable, quotable in an answer
    type: str
    title: str             # shown in `sources`, never searched alone
    text: str              # what retrieval actually reads
    metadata: Dict[str, Any]

    @property
    def content_hash(self) -> str:
        """
        Identity of the CONTENT, not of the record.

        Two internships with identical text share a vector, and an edited
        internship gets a new hash. The embedding cache needs nothing
        else to stay correct.
        """
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


def _clean(value: Any) -> str:
    return " ".join(str(value).split())


def _line(label: str, value: Any) -> str:
    """One labelled line, or nothing at all for an absent value."""
    if value is None or value == "" or value == [] or value is False:
        return ""
    if isinstance(value, (list, tuple)):
        items = [_clean(v) for v in value[:MAX_FIELD_ITEMS] if str(v).strip()]
        if not items:
            return ""
        return f"{label}: {', '.join(items)}"
    return f"{label}: {_clean(value)}"


def _build(lines: Sequence[str]) -> str:
    return "\n".join(l for l in lines if l)[:MAX_DOC_CHARS]


# ------------------------------------------------------------ converters

def from_internship(raw: Dict[str, Any]) -> Document:
    """
    Accepts a plain `Internship` or a full `InternshipDetail`. Absent
    fields simply produce no line, so a three-field internship yields a
    short document rather than one padded with empty labels.
    """
    company = raw.get("company_name") or raw.get("company") or ""
    text = _build([
        _line("Title", raw.get("title")),
        _line("Company", company),
        _line("Description", raw.get("description")),
        _line("Required skills", raw.get("required_skills")),
        _line("Preferred skills", raw.get("preferred_skills")),
        _line("Responsibilities", raw.get("responsibilities")),
        _line("Field of study", raw.get("education")),
        _line("Experience level", raw.get("experience_level")),
        _line("Location", raw.get("location")),
        _line("Remote", "yes" if raw.get("remote") else ""),
        _line("Duration", f"{raw['duration_months']} months"
              if raw.get("duration_months") else ""),
        _line("Languages", raw.get("languages")),
    ])
    return Document(
        id=f"internship:{raw.get('id')}",
        type="internship",
        title=_clean(raw.get("title") or f"Internship {raw.get('id')}"),
        text=text,
        metadata={
            "internship_id": raw.get("id"),
            "company_id": raw.get("company_id"),
            "location": raw.get("location") or "",
            "remote": bool(raw.get("remote")),
        },
    )


def from_company(raw: Dict[str, Any]) -> Document:
    text = _build([
        _line("Company", raw.get("name")),
        _line("Industry", raw.get("industry")),
        _line("Description", raw.get("description")),
        _line("Technologies", raw.get("technologies")),
        _line("Values", raw.get("values")),
        _line("Location", raw.get("location")),
        _line("Size", raw.get("size")),
    ])
    return Document(
        id=f"company:{raw.get('id')}",
        type="company",
        title=_clean(raw.get("name") or f"Company {raw.get('id')}"),
        text=text,
        metadata={"company_id": raw.get("id"),
                  "location": raw.get("location") or ""},
    )


def from_student(raw: Dict[str, Any]) -> Document:
    """
    For the company-side question ("which candidates have done Kubernetes
    work?"). Never used to answer a student's own question about
    internships — that would put one student's profile in front of
    another.
    """
    text = _build([
        _line("Skills", raw.get("skills")),
        _line("Education", raw.get("education")),
        _line("Projects", raw.get("projects")),
        _line("Experience", raw.get("experience")),
        _line("Languages", raw.get("languages")),
    ])
    return Document(
        id=f"student:{raw.get('id')}",
        type="student",
        title=_clean(raw.get("name") or f"Student {raw.get('id')}"),
        text=text,
        metadata={"student_id": raw.get("id")},
    )


_CONVERTERS = {
    "internship": from_internship,
    "company": from_company,
    "student": from_student,
}


def to_document(raw: Dict[str, Any], doc_type: str) -> Optional[Document]:
    """
    Convert one record. Returns None for a record with no usable text
    rather than raising: one malformed row in a batch of two hundred must
    not fail the whole question, the same way `fixtures.py` skips a bad
    file instead of taking down the pool.
    """
    convert = _CONVERTERS.get(doc_type)
    if convert is None:
        return None
    try:
        doc = convert(raw)
    except (AttributeError, TypeError, ValueError):
        return None
    return doc if doc.text.strip() else None


def build_corpus(records: Sequence[Dict[str, Any]], doc_type: str) -> List[Document]:
    """
    Convert many, dropping the unusable and deduplicating by id.

    Deduplication matters because the backend may send the same
    internship in two pages of a paginated fetch; a duplicated document
    would occupy two of the top-K slots with identical text.
    """
    seen: Dict[str, Document] = {}
    for raw in records:
        doc = to_document(raw, doc_type)
        if doc is not None:
            seen.setdefault(doc.id, doc)
    return list(seen.values())