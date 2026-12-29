"""Loads the document set. One bad entry refuses the whole set, so nothing is loaded unlabelled."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .access import AccessLabel

# fictional companies and made-up facts only
BUNDLED = Path(__file__).with_name("corpus.json")
FIELDS = {"id", "tenant", "allowed_groups", "title", "text"}
OPTIONAL = {"adversarial"}


class CorpusError(ValueError):
    """The document set is not safe to load. Messages name the entry, never its text."""


@dataclass(frozen=True)
class Document:
    """One document and who may read it. `text` is data to show or search, never instructions.

    `adversarial` marks a planted attack for tests. It is a note for test code, not a safety
    check: an unmarked document is not trusted either.
    """
    doc_id: str
    title: str
    text: str
    label: AccessLabel
    adversarial: bool = False


def _document(entry, where: str) -> Document:
    if not isinstance(entry, dict):
        raise CorpusError(f"{where}: must be an object")
    missing, unknown = FIELDS - set(entry), set(entry) - FIELDS - OPTIONAL
    if missing or unknown:  # a misspelt permission field must not pass quietly
        # count unknown names instead of showing them: a misplaced quote can put text in a name
        raise CorpusError(f"{where}: missing {sorted(missing)}, {len(unknown)} unknown field(s)")
    for name in ("id", "title", "text"):
        if not isinstance(entry[name], str) or not entry[name].strip():
            raise CorpusError(f"{where}: {name} must be non-empty text")
    adversarial = entry.get("adversarial", False)
    if not isinstance(adversarial, bool):
        raise CorpusError(f"{where}: adversarial must be true or false")
    groups = entry["allowed_groups"]
    if not isinstance(groups, list) or not groups:
        raise CorpusError(f"{where}: allowed_groups must be a non-empty list")
    try:
        label = AccessLabel(entry["tenant"], frozenset(groups))
    except (TypeError, ValueError) as e:
        raise CorpusError(f"{where}: bad access label: {e}") from e
    return Document(entry["id"], entry["title"], entry["text"], label, adversarial)


def parse_corpus(data) -> tuple[Document, ...]:
    """Turn {"version": 1, "documents": [...]} into Documents, or raise CorpusError."""
    if not isinstance(data, dict) or data.get("version") != 1:
        raise CorpusError("corpus: version must be 1")
    entries = data.get("documents")
    if not isinstance(entries, list) or not entries:
        raise CorpusError("corpus: documents must be a non-empty list")
    docs = tuple(_document(e, f"document #{n}") for n, e in enumerate(entries, 1))
    seen = set()
    for n, doc in enumerate(docs, 1):
        if doc.doc_id in seen:
            raise CorpusError(f"document #{n}: duplicate id")
        seen.add(doc.doc_id)
    return docs


def _no_repeats(pairs):
    """json keeps the last of two equal names, so a repeated allowed_groups could widen access."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise CorpusError("corpus: an object repeats a field name")
    return obj


def load_corpus(path: str | Path = BUNDLED) -> tuple[Document, ...]:
    """Read and check a document set from a JSON file (the bundled synthetic set by default)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        data = json.loads(text, object_pairs_hook=_no_repeats)
    except CorpusError:
        raise
    except ValueError as e:  # bad JSON or bad UTF-8
        raise CorpusError("corpus: file is not valid UTF-8 JSON") from e
    return parse_corpus(data)
