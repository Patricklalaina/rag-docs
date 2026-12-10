import hashlib
import re

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings
from app.main import create_app
from app.store import InMemoryStore

API_KEY = "test-key"


class WordHashEmbeddings(Embeddings):
    """Bag-of-words hashed into a small vector: texts sharing words are similar.

    Deterministic and offline, so retrieval behaves sensibly in tests without
    downloading a model.
    """

    dim = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            if len(word) > 2:
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_settings(**overrides) -> Settings:
    base = dict(
        database_url="",
        openrouter_api_key="",
        admin_api_key=API_KEY,
        chunk_size=200,
        chunk_overlap=20,
        min_score=0.2,
        ask_rate_limit=100,
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture
def make_client():
    def _make(responses=("Rome is the capital of Italy [1].",), settings=None, llm="fake"):
        chat = FakeListChatModel(responses=list(responses)) if llm == "fake" else llm
        app = create_app(settings or make_settings(), InMemoryStore(), WordHashEmbeddings(), chat)
        client = TestClient(app)
        client.__enter__()  # runs the lifespan
        client.llm = chat
        return client

    return _make


@pytest.fixture
def client(make_client):
    return make_client()


def upload(client, name, content, key=API_KEY, ctype="text/markdown", session=None):
    data = content if isinstance(content, bytes) else content.encode()
    headers = {"X-API-Key": key} if key else {}
    if session:
        headers["X-Session-Id"] = session
    return client.post("/documents", files=[("files", (name, data, ctype))], headers=headers)
