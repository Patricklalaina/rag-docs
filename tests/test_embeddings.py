import math
from types import SimpleNamespace

import pytest

from app.embeddings import OpenRouterEmbeddings, truncate_and_normalize
from app.main import build_embeddings, embedding_dim
from tests.conftest import make_settings


class FakeEmbeddingsAPI:
    """Stands in for openai.OpenAI(): records calls, returns 2048-d vectors."""

    def __init__(self, fail_first=0):
        self.calls = []
        self.fail_first = fail_first
        self.embeddings = self

    def create(self, model, input, encoding_format):
        self.calls.append((model, list(input)))
        if self.fail_first:
            self.fail_first -= 1
            raise ConnectionError("temporary")
        # Return items out of order to check they're sorted back by index.
        data = [SimpleNamespace(index=i, embedding=[float(i + 1)] * 2048) for i in range(len(input))]
        return SimpleNamespace(data=list(reversed(data)))


def test_truncate_and_normalize():
    v = truncate_and_normalize([3.0, 4.0, 12.0], 2)
    assert v == [0.6, 0.8]
    assert math.isclose(sum(x * x for x in v), 1.0)
    assert truncate_and_normalize([0.0, 0.0], 0) == [0.0, 0.0]


def test_openrouter_embeddings_batches_truncates_and_keeps_order():
    api = FakeEmbeddingsAPI()
    emb = OpenRouterEmbeddings("nvidia/x:free", "key", dimensions=1024, batch_size=2, client=api)
    vectors = emb.embed_documents(["a", "b", "c"])
    assert [len(v) for v in vectors] == [1024, 1024, 1024]
    assert [c[1] for c in api.calls] == [["a", "b"], ["c"]]  # batches of 2
    assert api.calls[0][0] == "nvidia/x:free"
    # constant vectors normalise to the same unit vector whatever their index
    assert math.isclose(vectors[0][0], 1 / math.sqrt(1024))


def test_openrouter_embeddings_retries(monkeypatch):
    monkeypatch.setattr("app.embeddings.time.sleep", lambda s: None)
    api = FakeEmbeddingsAPI(fail_first=2)
    emb = OpenRouterEmbeddings("m", "k", dimensions=8, client=api, attempts=3)
    assert len(emb.embed_query("q")) == 8
    assert len(api.calls) == 3


def test_openrouter_embeddings_gives_up(monkeypatch):
    monkeypatch.setattr("app.embeddings.time.sleep", lambda s: None)
    emb = OpenRouterEmbeddings("m", "k", client=FakeEmbeddingsAPI(fail_first=5), attempts=2)
    with pytest.raises(ConnectionError):
        emb.embed_query("q")


def test_openrouter_provider_needs_a_key():
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        build_embeddings(make_settings(embedding_provider="openrouter", openrouter_api_key=""))


def test_embedding_dim_checks_configured_size():
    small = OpenRouterEmbeddings("m", "k", dimensions=0, client=FakeEmbeddingsAPI())
    small.embed_query = lambda text: [0.1] * 512
    with pytest.raises(RuntimeError, match="fewer than EMBEDDING_DIMENSIONS"):
        embedding_dim(small, make_settings(embedding_dimensions=1024))
    assert embedding_dim(small, make_settings(embedding_dimensions=0)) == 512
