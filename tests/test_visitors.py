"""Visitor trial space: uploads without the admin key, scoped to a browser session."""

from datetime import UTC, datetime, timedelta

from tests.conftest import API_KEY, make_settings, upload
from tests.test_api import GEO, SESSION_A, SESSION_B

SESSION_C = "33333333-3333-4333-8333-333333333333"
FOOD = "# Cuisine\n\nLa recette des crêpes demande de la farine, des oeufs et du lait."


def headers(session=None, key=None):
    h = {}
    if session:
        h["X-Session-Id"] = session
    if key:
        h["X-API-Key"] = key
    return h


def test_visitor_upload_is_private_and_expires(client):
    r = upload(client, "food.md", FOOD, key=None, session=SESSION_A)
    assert r.status_code == 201, r.text
    doc = r.json()["documents"][0]
    assert doc["scope"] == "session"
    expires = datetime.fromisoformat(doc["expires_at"])
    assert timedelta(minutes=55) < expires - datetime.now(UTC) <= timedelta(minutes=60)

    assert [d["id"] for d in client.get("/documents", headers=headers(SESSION_A)).json()] == [doc["id"]]
    assert client.get("/documents", headers=headers(SESSION_B)).json() == []
    assert client.get("/documents").json() == []


def test_shared_documents_are_visible_to_everyone(client):
    upload(client, "geo.md", GEO)  # admin key: shared
    upload(client, "food.md", FOOD, key=None, session=SESSION_A)
    scopes_a = sorted(d["scope"] for d in client.get("/documents", headers=headers(SESSION_A)).json())
    assert scopes_a == ["session", "shared"]
    assert [d["scope"] for d in client.get("/documents", headers=headers(SESSION_B)).json()] == ["shared"]


def test_search_is_scoped_to_the_session(make_client):
    c = make_client(responses=["Farine, oeufs et lait [1]."] * 3)
    upload(c, "food.md", FOOD, key=None, session=SESSION_A)
    q = {"question": "Quelle est la recette des crêpes ?"}

    mine = c.post("/ask", json=q, headers=headers(SESSION_A)).json()
    assert mine["sources"] and mine["sources"][0]["filename"] == "food.md"

    theirs = c.post("/ask", json=q, headers=headers(SESSION_B)).json()
    assert theirs["sources"] == []  # B can't read A's documents
    assert c.post("/ask", json=q).json()["sources"] == []


def test_invalid_session_header_is_ignored(client):
    upload(client, "food.md", FOOD, key=None, session=SESSION_A)
    assert client.get("/documents", headers=headers("not-a-uuid")).json() == []
    assert upload(client, "x.md", "text", key=None, session="not-a-uuid").status_code == 400


def test_visitor_file_limits(make_client):
    c = make_client(settings=make_settings(visitor_max_files=2, visitor_max_upload_mb=1))
    assert upload(c, "a.md", "alpha text", key=None, session=SESSION_A).status_code == 201
    assert upload(c, "b.md", "beta text", key=None, session=SESSION_A).status_code == 201
    r = upload(c, "c.md", "gamma text", key=None, session=SESSION_A)
    assert r.status_code == 409 and "0 left" in r.json()["detail"]
    # another session has its own quota
    assert upload(c, "c.md", "gamma text", key=None, session=SESSION_B).status_code == 201
    big = "x" * (1024 * 1024 + 1)
    assert upload(c, "big.txt", big, key=None, ctype="text/plain", session=SESSION_C).status_code == 413


def test_admin_keeps_the_larger_limit(make_client):
    c = make_client(settings=make_settings(visitor_max_upload_mb=1, max_upload_mb=3))
    big = "word " * 250_000  # ~1.2 MB
    assert upload(c, "big.txt", big, ctype="text/plain").status_code == 201


def test_global_cap_on_visitor_documents(make_client):
    c = make_client(settings=make_settings(visitor_max_active_documents=1))
    assert upload(c, "a.md", "alpha", key=None, session=SESSION_A).status_code == 201
    assert upload(c, "b.md", "beta", key=None, session=SESSION_B).status_code == 503


def test_visitor_upload_rate_limit(make_client):
    c = make_client(settings=make_settings(visitor_upload_rate_limit=2, visitor_max_files=10))
    codes = [upload(c, f"{i}.md", "some text", key=None, session=SESSION_A).status_code for i in range(3)]
    assert codes == [201, 201, 429]


def test_delete_permissions(client):
    shared = upload(client, "geo.md", GEO).json()["documents"][0]["id"]
    mine = upload(client, "food.md", FOOD, key=None, session=SESSION_A).json()["documents"][0]["id"]

    assert client.delete(f"/documents/{shared}", headers=headers(SESSION_A)).status_code == 401
    assert client.delete(f"/documents/{mine}", headers=headers(SESSION_B)).status_code == 404
    assert client.delete(f"/documents/{mine}", headers=headers(SESSION_A)).status_code == 204
    assert client.delete(f"/documents/{shared}", headers=headers(key=API_KEY)).status_code == 204


def test_expired_documents_disappear_and_are_purged(client):
    store = client.app.state.store
    old = store.add_document(
        "old.md", "text/markdown", 3, ["old text"], [[1.0] * 64], SESSION_A, datetime.now(UTC) - timedelta(seconds=1)
    )
    # Hidden at once, even before the periodic sweep removes it.
    assert store.get_document(old.id) is None
    assert store.list_documents(SESSION_A) == []
    assert store.purge_expired() == 1
    assert store.purge_expired() == 0


def test_embedding_failure_is_a_clear_502(client):
    def boom(texts):
        raise ConnectionError("provider down")

    client.app.state.embeddings.embed_documents = boom
    r = upload(client, "geo.md", GEO)
    assert r.status_code == 502
    assert "embedding service failed" in r.json()["detail"]


def test_public_config(client):
    assert client.get("/config").json() == {
        "visitor_uploads": True,
        "visitor_max_files": 3,
        "visitor_max_upload_mb": 2,
        "visitor_ttl_minutes": 60,
        "admin_max_upload_mb": 10,
        "allowed_extensions": [".md", ".pdf", ".txt"],
    }


def test_openings_put_the_visitor_documents_first():
    from app.store import InMemoryStore

    store = InMemoryStore()
    soon = datetime.now(UTC) + timedelta(hours=1)
    store.add_document("shared.md", "text/markdown", 1, ["shared", "more"], [[1.0, 0.0], [0.0, 1.0]])
    store.add_document("mine.md", "text/markdown", 1, ["mine"], [[1.0, 0.0]], SESSION_A, soon)
    assert [h.content for h in store.first_chunks(10, SESSION_A)] == ["mine", "shared"]
    assert [h.content for h in store.first_chunks(10, SESSION_B)] == ["shared"]
