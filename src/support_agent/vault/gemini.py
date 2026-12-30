"""The only way VaultRAG talks to Gemini: fixed address, checked vectors, errors without details."""
from __future__ import annotations

import math
import os

EMBED_MODEL = "gemini-embedding-2"
ANSWER_MODEL = "gemini-3.5-flash-lite"
DIMENSIONS = 768  # must match vault_rag.chunks.embedding

# Fixed on purpose: the Google library lets environment variables send the key and text elsewhere.
GEMINI_URL = "https://generativelanguage.googleapis.com/"


class EmbeddingError(ValueError):
    """The model's vectors cannot be used. The message never quotes the text."""


def api_key() -> str:
    """The key from .env, or an empty string."""
    from dotenv import load_dotenv

    load_dotenv()
    return (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()


def make_client(key: str):
    from google import genai

    return genai.Client(api_key=key, vertexai=False,
                        http_options={"base_url": GEMINI_URL, "timeout": 60_000})


def check_vectors(vectors, expected: int) -> list[list[float]]:
    """Return the vectors, or refuse them all if one is missing or unusable."""
    if expected < 1:  # replacing the set with nothing would delete every document
        raise EmbeddingError("there is nothing to turn into vectors")
    if len(vectors) != expected:
        raise EmbeddingError(f"expected {expected} vectors, got {len(vectors)}")
    for n, vector in enumerate(vectors, 1):
        if vector is None or len(vector) != DIMENSIONS:
            raise EmbeddingError(f"vector #{n}: must have {DIMENSIONS} numbers")
        if not all(math.isfinite(x) for x in vector) or not any(vector):
            raise EmbeddingError(f"vector #{n}: must be finite and not all zero")
    return vectors


def embed(client, texts: list[str]) -> list[list[float]]:
    """One vector per text."""
    from google.genai import types

    # Each text needs its own Content: this model merges plain strings into a single vector.
    contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
    result = client.models.embed_content(
        model=EMBED_MODEL, contents=contents,
        config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS))
    return check_vectors([e.values for e in result.embeddings or []], len(texts))


def failure(error: Exception) -> str:
    """Name an error without its text, which could hold the key, a question or a document."""
    for name in ("code", "status_code"):  # Google's library, then PydanticAI's
        code = getattr(error, name, None)
        if type(code) is int and 100 <= code < 600:  # the reply sets it, so it could hold any text
            return f"Gemini request failed: {type(error).__name__} {code}"
    return f"Gemini request failed: {type(error).__name__}"
