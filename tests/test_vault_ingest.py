"""Document loader: bad vectors never reach the database, and labels are stored unchanged."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from support_agent.vault import ingest
from support_agent.vault.corpus import load_corpus
from support_agent.vault.ingest import (
    DIMENSIONS, EmbeddingError, check_vectors, embed_documents, replace_documents)

DOCS = load_corpus()
GOOD = [0.5] * DIMENSIONS


class FakeModels:
    def __init__(self, vectors):
        self.vectors, self.request = vectors, None

    def embed_content(self, **request):
        self.request = request
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in self.vectors])


class FakeConnection:
    """Records each statement. No database is involved."""
    def __init__(self):
        self.calls, self.in_transaction = [], False

    @contextmanager
    def transaction(self):
        self.in_transaction = True
        yield
        self.in_transaction = False

    @contextmanager
    def cursor(self):
        yield self

    def execute(self, sql, params=None):
        assert self.in_transaction, "every statement must be inside the transaction"
        self.calls.append((sql, params))


def test_each_document_is_sent_as_its_own_item():
    models = FakeModels([GOOD] * len(DOCS))
    embed_documents(SimpleNamespace(models=models), DOCS)
    sent = models.request["contents"]
    assert len(sent) == len(DOCS)
    assert all(len(c.parts) == 1 for c in sent)
    assert sent[0].parts[0].text == f"title: {DOCS[0].title} | text: {DOCS[0].text}"
    assert models.request["config"].output_dimensionality == DIMENSIONS


@pytest.mark.parametrize("vectors", [
    pytest.param([], id="none"),
    pytest.param([GOOD], id="merged-into-one"),
    pytest.param([GOOD, GOOD, GOOD], id="one-too-many"),
    pytest.param([GOOD, None], id="missing-values"),
    pytest.param([GOOD, GOOD[1:]], id="too-short"),
    pytest.param([GOOD, GOOD + [0.5]], id="too-long"),
    pytest.param([GOOD, [float("nan")] + GOOD[1:]], id="not-a-number"),
    pytest.param([GOOD, [float("inf")] + GOOD[1:]], id="infinite"),
    pytest.param([GOOD, [0.0] * DIMENSIONS], id="all-zero"),
])
def test_unusable_vectors_are_refused_before_anything_is_deleted(vectors):
    with pytest.raises(EmbeddingError):
        embed_documents(SimpleNamespace(models=FakeModels(vectors)), DOCS[:2])
    conn = FakeConnection()
    with pytest.raises(EmbeddingError):
        replace_documents(conn, DOCS[:2], vectors)
    assert conn.calls == []


def test_good_vectors_are_returned_unchanged():
    assert check_vectors([GOOD], 1) == [GOOD]


def test_admin_rights_are_dropped_before_the_old_set_is_deleted():
    conn = FakeConnection()
    replace_documents(conn, DOCS[:1], [GOOD])
    assert [sql for sql, _ in conn.calls[:2]] == [
        "set local role service_role", "delete from vault_rag.documents"]


def test_every_document_is_stored_with_its_own_label_text_and_vector():
    conn = FakeConnection()
    vectors = [[float(n)] * DIMENSIONS for n in range(1, len(DOCS) + 1)]
    replace_documents(conn, DOCS, vectors)
    params = [p for _, p in conn.calls[2:]]
    assert params[0::2] == [
        (d.doc_id, d.label.tenant_id, sorted(d.label.allowed_groups), d.title) for d in DOCS]
    assert params[1::2] == [(d.doc_id, d.text, v) for d, v in zip(DOCS, vectors)]


def test_only_this_computer_can_be_loaded():
    assert ingest.LOCAL_DB["host"] == ingest.LOCAL_DB["hostaddr"] == "127.0.0.1"
