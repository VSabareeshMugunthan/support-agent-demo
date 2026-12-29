"""Replace every document in the LOCAL database: python -m support_agent.vault.ingest"""
from __future__ import annotations

import math
import os
import sys

from .corpus import CorpusError, Document, load_corpus

EMBED_MODEL = "gemini-embedding-2"
DIMENSIONS = 768  # must match vault_rag.chunks.embedding

# Fixed on purpose: this script deletes before it loads, so it has no setting that could point it
# at a live project. The password is the public default of every local Supabase, not a secret.
LOCAL_DB = {"host": "127.0.0.1", "hostaddr": "127.0.0.1", "port": 54322,
            "dbname": "postgres", "user": "postgres", "password": "postgres"}
# Also fixed: the Google library lets environment variables send the key and documents elsewhere.
GEMINI_URL = "https://generativelanguage.googleapis.com/"


class EmbeddingError(ValueError):
    """The model's answer cannot be stored. Raised before the database is touched."""


def check_vectors(vectors, expected: int) -> list[list[float]]:
    """Return the vectors, or refuse them all if one is missing or unusable."""
    if expected < 1:  # replacing the set with nothing would delete every document
        raise EmbeddingError("there are no documents to load")
    if len(vectors) != expected:
        raise EmbeddingError(f"expected {expected} vectors, got {len(vectors)}")
    for n, vector in enumerate(vectors, 1):
        if vector is None or len(vector) != DIMENSIONS:
            raise EmbeddingError(f"vector #{n}: must have {DIMENSIONS} numbers")
        if not all(math.isfinite(x) for x in vector) or not any(vector):
            raise EmbeddingError(f"vector #{n}: must be finite and not all zero")
    return vectors


def embed_documents(client, docs: tuple[Document, ...]) -> list[list[float]]:
    """One vector per document. They are short, so each one is a single chunk."""
    from google.genai import types

    # Each text needs its own Content: this model merges plain strings into a single vector.
    contents = [types.Content(parts=[types.Part(text=f"title: {d.title} | text: {d.text}")])
                for d in docs]
    result = client.models.embed_content(
        model=EMBED_MODEL, contents=contents,
        config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS))
    return check_vectors([e.values for e in result.embeddings or []], len(docs))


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
    from dotenv import load_dotenv

    load_dotenv()
    key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        sys.exit("GOOGLE_API_KEY is missing or empty: set it in .env")

    import psycopg
    from google import genai

    # Below, print only the error's name: its text could hold request details or document text.
    try:
        docs = load_corpus()
        client = genai.Client(api_key=key, vertexai=False,
                              http_options={"base_url": GEMINI_URL, "timeout": 60_000})
        vectors = embed_documents(client, docs)
    except (CorpusError, EmbeddingError) as e:  # our own messages, which never quote a document
        sys.exit(f"{e}\nNothing was changed.")
    except Exception as e:  # noqa: BLE001
        code = getattr(e, "code", None)
        if code not in range(100, 600):  # the reply sets this, so it could hold any text
            code = ""
        sys.exit(f"Gemini request failed: {type(e).__name__} {code}\nNothing was changed.")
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
