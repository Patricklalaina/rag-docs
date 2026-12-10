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


A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"


def test_session_scope_and_expiry(store):
    from datetime import UTC, datetime, timedelta

    soon = datetime.now(UTC) + timedelta(hours=1)
    past = datetime.now(UTC) - timedelta(seconds=1)
    shared = store.add_document("shared.md", "text/markdown", 1, ["shared"], [[1, 0, 0]])
    mine = store.add_document("mine.md", "text/markdown", 1, ["mine"], [[1, 0, 0]], A, soon)
    store.add_document("old.md", "text/markdown", 1, ["old"], [[1, 0, 0]], A, past)

    assert {d.filename for d in store.list_documents(A)} == {"shared.md", "mine.md"}
    assert {d.filename for d in store.list_documents(B)} == {"shared.md"}
    assert {d.filename for d in store.list_documents(None)} == {"shared.md"}

    assert {h.content for h in store.search([1, 0, 0], k=10, session_id=A)} == {"shared", "mine"}
    assert {h.content for h in store.search([1, 0, 0], k=10, session_id=B)} == {"shared"}

    # Openings: the session's own documents first, expired ones never.
    assert [h.content for h in store.first_chunks(10, A)] == ["mine", "shared"]
    assert [h.content for h in store.first_chunks(10, B)] == ["shared"]
    assert [h.content for h in store.first_chunks(1, A)] == ["mine"]

    assert store.get_document(mine.id).session_id == A
    assert store.get_document(shared.id).session_id is None
    assert store.count_documents() == 1
    assert store.count_session_documents(A) == 1
    assert store.count_session_documents() == 1
    assert store.purge_expired() == 1


def test_upgrades_a_database_from_the_first_release():
    import psycopg

    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS public.rag_chunks, public.rag_documents")
        # Schema as created by the first release (no session columns).
        conn.execute(
            "CREATE TABLE public.rag_documents (id uuid PRIMARY KEY, filename text NOT NULL, "
            "content_type text NOT NULL, size_bytes integer NOT NULL, chunk_count integer NOT NULL, "
            "created_at timestamptz NOT NULL DEFAULT now())"
        )
        conn.execute(
            "INSERT INTO public.rag_documents (id, filename, content_type, size_bytes, chunk_count) "
            "VALUES (gen_random_uuid(), 'legacy.md', 'text/markdown', 1, 0)"
        )
    s = PgVectorStore(URL, dim=3)
    try:
        docs = s.list_documents()
        assert [d.filename for d in docs] == ["legacy.md"]
        assert docs[0].session_id is None and docs[0].expires_at is None
    finally:
        s.pool.close()
