"""Replace every document in the LOCAL database: python -m support_agent.vault.ingest"""
from __future__ import annotations

import sys

from . import gemini
from .corpus import CorpusError, Document, load_corpus
from .gemini import EmbeddingError, check_vectors

# Fixed on purpose: this script deletes before it loads, so it has no setting that could point it
# at a live project. The password is the public default of every local Supabase, not a secret.
LOCAL_DB = {"host": "127.0.0.1", "hostaddr": "127.0.0.1", "port": 54322,
            "dbname": "postgres", "user": "postgres", "password": "postgres"}


def embed_documents(client, docs: tuple[Document, ...]) -> list[list[float]]:
    """One vector per document. They are short, so each one is a single chunk."""
    return gemini.embed(client, [f"title: {d.title} | text: {d.text}" for d in docs])


def replace_documents(conn, docs: tuple[Document, ...], vectors: list[list[float]]) -> None:
    """Swap the whole set in one transaction, so a failure leaves the old set in place."""
    check_vectors(vectors, len(docs))
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("set local role service_role")  # drop admin rights: only table access is needed
        cur.execute("delete from vault_rag.documents")  # chunks go with their document
        for doc, vector in zip(docs, vectors):
            cur.execute(
                "insert into vault_rag.documents (doc_id, tenant_id, allowed_groups, title) "
                "values (%s, %s, %s, %s)",
                (doc.doc_id, doc.label.tenant_id, sorted(doc.label.allowed_groups), doc.title))
            cur.execute(
                "insert into vault_rag.chunks (doc_id, chunk_index, content, embedding) "
                "values (%s, 0, %s, %s::float8[]::extensions.vector)",
                (doc.doc_id, doc.text, vector))


def main() -> None:
    key = gemini.api_key()
    if not key:
        sys.exit("GOOGLE_API_KEY is missing or empty: set it in .env")

    import psycopg

    # Below, print only the error's name: its text could hold request details or document text.
    try:
        docs = load_corpus()
        vectors = embed_documents(gemini.make_client(key), docs)
    except (CorpusError, EmbeddingError) as e:  # our own messages, which never quote a document
        sys.exit(f"{e}\nNothing was changed.")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"{gemini.failure(e)}\nNothing was changed.")
    try:
        conn = psycopg.connect(**LOCAL_DB, connect_timeout=10)
    except psycopg.Error:
        sys.exit("Local database not reachable: run npx supabase start\nNothing was changed.")
    try:
        with conn:
            replace_documents(conn, docs, vectors)
    except psycopg.Error as e:  # a lost connection can hide whether the commit went through
        sys.exit(f"The load did not finish: {type(e).__name__}\n"
                 "The database holds the old set or the new one, never a mix. Run this again.")
    print(f"Loaded {len(docs)} documents into the local database.")


if __name__ == "__main__":
    main()
