"""Integration tests against a real Postgres with pgvector (CI runs one as a service)."""

import os

import pytest

from app.store import PgVectorStore

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = [pytest.mark.pg, pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")]


@pytest.fixture
def store():
    import psycopg

    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS public.rag_chunks, public.rag_documents")
    s = PgVectorStore(URL, dim=3)
    yield s
    s.pool.close()


def test_add_search_list_delete(store):
    a = store.add_document("a.md", "text/markdown", 10, ["apples", "pears"], [[1, 0, 0], [0.9, 0.1, 0]])
    b = store.add_document("b.md", "text/markdown", 10, ["cars"], [[0, 0, 1]])

    hits = store.search([1, 0, 0], k=2)
    assert [h.content for h in hits] == ["apples", "pears"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert hits[0].filename == "a.md"

    assert {d.id for d in store.list_documents()} == {a.id, b.id}
    assert store.count_documents() == 2

    assert store.delete_document(a.id) is True
    assert store.delete_document(a.id) is False
    assert store.delete_document("not-a-uuid") is False
    assert [h.content for h in store.search([1, 0, 0], k=5)] == ["cars"]  # chunks cascade-deleted


def test_dimension_mismatch_is_explained(store):
    with pytest.raises(RuntimeError, match="dimension"):
        PgVectorStore(URL, dim=5)


def test_works_with_empty_search_path(store):
    import psycopg

    with psycopg.connect(URL, autocommit=True) as conn:
        user = conn.execute("SELECT current_user").fetchone()[0]
        conn.execute(f"ALTER ROLE \"{user}\" SET search_path = ''")
    try:
        s = PgVectorStore(URL, dim=3)
        s.add_document("c.md", "text/markdown", 1, ["x"], [[1, 1, 1]])
        assert s.search([1, 1, 1], k=1)[0].content == "x"
        s.pool.close()
    finally:
        with psycopg.connect(URL, autocommit=True) as conn:
            conn.execute(f'ALTER ROLE "{user}" RESET search_path')
