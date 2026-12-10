"""Embeddings behind LangChain's Embeddings interface: OpenRouter API or local fastembed."""

from __future__ import annotations

import logging
import math
import time

from langchain_core.embeddings import Embeddings

log = logging.getLogger("rag_docs.embeddings")


def truncate_and_normalize(vector: list[float], dims: int) -> list[float]:
    """Keep the first `dims` values and rescale to unit length.

    Valid for Matryoshka-trained models (the leading dimensions carry the most
    information); cosine search then works on the shorter vectors.
    """
    if dims and len(vector) > dims:
        vector = vector[:dims]
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


class OpenRouterEmbeddings(Embeddings):
    """Embeddings from OpenRouter's OpenAI-compatible /embeddings endpoint.

    Nothing runs locally, so the API fits a 512 MB instance.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        dimensions: int = 0,
        batch_size: int = 32,
        attempts: int = 3,
        client=None,
    ):
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, base_url=base_url, timeout=60, default_headers={"X-Title": "RAG-Docs"})
        self.client = client
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.attempts = attempts

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(1, self.attempts + 1):
            try:
                resp = self.client.embeddings.create(model=self.model, input=texts, encoding_format="float")
                data = sorted(resp.data, key=lambda d: d.index)
                if len(data) != len(texts):
                    raise RuntimeError(f"expected {len(texts)} embeddings, got {len(data)}")
                return [truncate_and_normalize(list(d.embedding), self.dimensions) for d in data]
            except Exception as exc:
                if attempt == self.attempts:
                    raise
                log.warning("Embedding request failed (attempt %d/%d): %s", attempt, self.attempts, exc)
                time.sleep(2 * attempt)
        raise AssertionError("unreachable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._embed_batch(texts[i : i + self.batch_size]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


class FastEmbedEmbeddings(Embeddings):
    """Local embeddings with fastembed (ONNX runtime, CPU only).

    Optional: install requirements-local.txt. The model loads on first use so
    the API starts fast and health checks answer before it is in memory.
    """

    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 32, dimensions: int = 0):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.dimensions = dimensions
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.embed(texts, batch_size=self.batch_size)
        return [truncate_and_normalize(v.tolist(), self.dimensions) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
