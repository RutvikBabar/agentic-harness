"""Embedding backends for the reference-docs index.

The embedding model is configured separately from the chat model (EMBED_MODEL in
config/servers.yaml), so switching chat models never forces a reindex.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_EMBED_BASE_URL = "http://localhost:11434"
BATCH_SIZE = 16


class EmbeddingError(Exception):
    """The embedding model could not be reached or refused the request."""


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Embeddings from a local Ollama model."""

    def __init__(self, model: str, base_url: str = DEFAULT_EMBED_BASE_URL) -> None:
        from langchain_ollama import OllamaEmbeddings

        self.name = model
        self._client = OllamaEmbeddings(model=model, base_url=base_url)
        # nomic-embed-text is trained with task prefixes; using them improves retrieval.
        self._prefixes = model.split(":")[0].startswith("nomic-embed-text")

    def _fail(self, exc: Exception) -> EmbeddingError:
        return EmbeddingError(
            f"Embedding model '{self.name}' is not available ({type(exc).__name__}: {exc}). "
            f"Is Ollama running, and has the model been pulled? Try: ollama pull {self.name}"
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), BATCH_SIZE):
                batch = texts[start : start + BATCH_SIZE]
                if self._prefixes:
                    batch = [f"search_document: {text}" for text in batch]
                vectors.extend(self._client.embed_documents(batch))
        except Exception as exc:  # noqa: BLE001 - reported with a hint on how to fix it
            raise self._fail(exc) from exc
        return vectors

    def embed_query(self, text: str) -> list[float]:
        try:
            query = f"search_query: {text}" if self._prefixes else text
            return self._client.embed_query(query)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(exc) from exc


class HashEmbedder:
    """A model-free fallback: hashed bag-of-words vectors.

    Works with no model and no network, and is fully deterministic, which is what the test
    suite needs. It only matches shared words, so real use should prefer an Ollama model.
    Select it with EMBED_MODEL=hash.
    """

    name = "hash"
    dimensions = 512

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimensions
            vector[bucket] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def get_embedder(model: str | None = None, base_url: str | None = None) -> Embedder:
    name = (model or DEFAULT_EMBED_MODEL).strip()
    if name == "hash":
        return HashEmbedder()
    return OllamaEmbedder(name, base_url or DEFAULT_EMBED_BASE_URL)
