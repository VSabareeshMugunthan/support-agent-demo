"""Document loader: bad vectors never reach the database, and labels are stored unchanged."""
import re
from contextlib import contextmanager
from types import SimpleNamespace

import psycopg
import pytest
from google.genai.errors import APIError

from support_agent.vault import ingest
from support_agent.vault.corpus import load_corpus
from support_agent.vault.gemini import DIMENSIONS, EmbeddingError, check_vectors
from support_agent.vault.ingest import embed_documents, replace_documents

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
    def __init__(self, error=None):
        self.calls, self.transactions, self.in_transaction, self.error = [], 0, False, error

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    @contextmanager
    def transaction(self):
        self.transactions += 1
        self.in_transaction = True
        yield
        self.in_transaction = False

    @contextmanager
    def cursor(self):
        yield self

    def execute(self, sql, params=None):
        assert self.in_transaction, "every statement must be inside the transaction"
        if self.error:
            raise self.error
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


def test_an_empty_set_is_refused_instead_of_deleting_everything():
    conn = FakeConnection()
    with pytest.raises(EmbeddingError, match="nothing to turn"):
        replace_documents(conn, (), [])
    assert conn.calls == []


def stored(sql, params):
    """Pair each value with the column it is written to: {"vault_rag.documents.doc_id": ...}."""
    table, columns, values = re.fullmatch(
        r"insert into (\S+) \((.+?)\) values \((.+)\)", sql).groups()
    columns, values, params = columns.split(", "), values.split(", "), iter(params)
    row = {f"{table}.{c}": next(params) if v.startswith("%s") else v
           for c, v in zip(columns, values, strict=True)}
    assert next(params, None) is None
    return row


def test_every_document_is_stored_under_its_own_label_in_one_transaction():
    conn = FakeConnection()
    vectors = [[float(n)] * DIMENSIONS for n in range(1, len(DOCS) + 1)]
    replace_documents(conn, DOCS, vectors)
    expected = []
    for doc, vector in zip(DOCS, vectors):
        expected.append({"vault_rag.documents.doc_id": doc.doc_id,
                         "vault_rag.documents.tenant_id": doc.label.tenant_id,
                         "vault_rag.documents.allowed_groups": sorted(doc.label.allowed_groups),
                         "vault_rag.documents.title": doc.title})
        expected.append({"vault_rag.chunks.doc_id": doc.doc_id,
                         "vault_rag.chunks.chunk_index": "0",
                         "vault_rag.chunks.content": doc.text,
                         "vault_rag.chunks.embedding": vector})
    assert [stored(*call) for call in conn.calls[2:]] == expected
    assert conn.transactions == 1


# The command itself, with Google and the database replaced by fakes.

SECRET = "secret-key-or-document-text"


@pytest.fixture
def command(monkeypatch):
    """Runs main(). Shows where it would connect, and lets a test make one step fail."""
    fake = SimpleNamespace(client=None, database=None, conn=FakeConnection(),
                           models=FakeModels([GOOD] * len(DOCS)), connect_error=None)

    def make_client(**options):
        fake.client = options
        return SimpleNamespace(models=fake.models)

    def connect(**options):
        fake.database = options
        if fake.connect_error:
            raise fake.connect_error
        return fake.conn

    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)  # never read a real .env
    monkeypatch.setattr("google.genai.Client", make_client)
    monkeypatch.setattr("psycopg.connect", connect)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", SECRET)
    return fake


def failure(capsys):
    with pytest.raises(SystemExit) as e:
        ingest.main()
    out = capsys.readouterr()
    message = f"{e.value.code}{out.out}{out.err}"
    assert SECRET not in message
    return message


def test_command_only_talks_to_google_and_this_computer(command, monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://elsewhere.example")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("PGHOST", "elsewhere.example")
    ingest.main()
    assert command.client["http_options"]["base_url"] == "https://generativelanguage.googleapis.com/"
    assert command.client["vertexai"] is False
    assert command.database["host"] == command.database["hostaddr"] == "127.0.0.1"
    assert command.database["port"] == 54322
    assert len(command.conn.calls) == 2 + 2 * len(DOCS)
    assert "Loaded 21 documents" in capsys.readouterr().out


def test_missing_key_stops_before_any_connection(command, monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", " ")
    assert "GOOGLE_API_KEY is missing" in failure(capsys)
    assert command.client is None and command.database is None


def test_google_failure_hides_details_and_never_opens_the_database(command, monkeypatch, capsys):
    def fail(**_):
        raise RuntimeError(SECRET)
    monkeypatch.setattr(command.models, "embed_content", fail)
    message = failure(capsys)
    assert "RuntimeError" in message and "Nothing was changed" in message
    assert command.database is None


@pytest.mark.parametrize("code, shown", [
    (429, " 429"), (429.0, ""), (SECRET, ""), ([SECRET], ""), ({"text": SECRET}, ""), (123456789, ""), (None, "")])
def test_google_error_code_is_shown_only_if_it_is_an_http_status(
        command, monkeypatch, capsys, code, shown):
    def fail(**_):
        raise APIError(0, {"error": {"code": code, "message": SECRET, "status": SECRET}})
    monkeypatch.setattr(command.models, "embed_content", fail)
    assert failure(capsys) == f"Gemini request failed: APIError{shown}\nNothing was changed."


def test_unusable_vectors_never_open_the_database(command, capsys):
    command.models.vectors = [GOOD]
    assert "Nothing was changed" in failure(capsys)
    assert command.database is None


def test_unreachable_database_hides_details(command, capsys):
    command.connect_error = psycopg.OperationalError(SECRET)
    message = failure(capsys)
    assert "npx supabase start" in message and "Nothing was changed" in message


@pytest.mark.parametrize("error", [psycopg.OperationalError, psycopg.errors.CheckViolation])
def test_failed_load_hides_details_and_does_not_claim_nothing_changed(command, capsys, error):
    command.conn.error = error(SECRET)
    message = failure(capsys)
    assert error.__name__ in message and "never a mix" in message
    assert "Nothing was changed" not in message
