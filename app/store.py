"""Vector stores: pgvector on Postgres (production) and an in-memory one (dev/tests).

Both store whole documents plus their chunks, so documents can be listed and
deleted as a unit, which a bare vector index can't do.

Documents have a scope:
- shared (session_id None): the demo base, managed with the admin key, never expires;
- session (session_id set): a visitor's trial uploads, visible only to that
  browser session and deleted once `expires_at` has passed.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

log = logging.getLogger("rag_docs.store")


@dataclass
class StoredDocument:
    id: str
    filename: str
    content_type: str
    size_bytes: int
    chunk_count: int
    created_at: datetime
    session_id: str | None = None
    expires_at: datetime | None = None


@dataclass
class Hit:
    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: float  # cosine similarity, 1 = identical


class VectorStore(Protocol):
    name: str

    def add_document(
        self,
        filename: str,
        content_type: str,
        size_bytes: int,
        chunks: list[str],
        vectors: list[list[float]],
        session_id: str | None = None,
        expires_at: datetime | None = None,
    ) -> StoredDocument: ...

    def get_document(self, document_id: str) -> StoredDocument | None: ...

    def list_documents(self, session_id: str | None = None) -> list[StoredDocument]:
        """Shared documents, plus this session's own (if any). Expired ones excluded."""
        ...

    def delete_document(self, document_id: str) -> bool: ...

    def search(self, vector: list[float], k: int, session_id: str | None = None) -> list[Hit]:
        """Nearest chunks among the shared documents and this session's own."""
        ...

    def first_chunks(self, limit: int, session_id: str | None = None) -> list[Hit]:
        """Opening chunk of each visible document, the session's own first, newest first."""
        ...

    def count_documents(self) -> int:
        """Shared documents only."""
        ...

    def count_session_documents(self, session_id: str | None = None) -> int:
        """Live visitor documents: for one session, or for all sessions when None."""
        ...

    def purge_expired(self) -> int: ...


def _now() -> datetime:
    return datetime.now(UTC)


def _visible(doc: StoredDocument, session_id: str | None, now: datetime) -> bool:
    if doc.expires_at is not None and doc.expires_at <= now:
        return False
    return doc.session_id is None or (session_id is not None and doc.session_id == session_id)


# ─── In-memory ───────────────────────────────────────────────────────────────


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class InMemoryStore:
    name: str = "memory"
    _docs: dict[str, StoredDocument] = field(default_factory=dict)
    _chunks: list[tuple[str, int, str, list[float]]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add_document(self, filename, content_type, size_bytes, chunks, vectors, session_id=None, expires_at=None):
        doc = StoredDocument(
            id=str(uuid.uuid4()),
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            chunk_count=len(chunks),
            created_at=_now(),
            session_id=session_id,
            expires_at=expires_at,
        )
        with self._lock:
            self._docs[doc.id] = doc
            self._chunks.extend(
                (doc.id, i, text, vec) for i, (text, vec) in enumerate(zip(chunks, vectors, strict=True))
            )
        return doc

    def get_document(self, document_id):
        with self._lock:
            doc = self._docs.get(document_id)
        if doc and doc.expires_at is not None and doc.expires_at <= _now():
            return None
        return doc

    def list_documents(self, session_id=None):
        now = _now()
        with self._lock:
            docs = [d for d in self._docs.values() if _visible(d, session_id, now)]
        return sorted(docs, key=lambda d: d.created_at, reverse=True)

    def delete_document(self, document_id):
        with self._lock:
            if document_id not in self._docs:
                return False
            del self._docs[document_id]
            self._chunks = [c for c in self._chunks if c[0] != document_id]
            return True

    def search(self, vector, k, session_id=None):
        now = _now()
        with self._lock:
            scored = [
                Hit(doc_id, self._docs[doc_id].filename, idx, text, _cosine(vector, vec))
                for doc_id, idx, text, vec in self._chunks
                if _visible(self._docs[doc_id], session_id, now)
            ]
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    def first_chunks(self, limit, session_id=None):
        docs = sorted(self.list_documents(session_id), key=lambda d: d.session_id is None)[:limit]
        with self._lock:
            first = {doc_id: text for doc_id, idx, text, _ in self._chunks if idx == 0}
        return [Hit(d.id, d.filename, 0, first[d.id], 0.0) for d in docs if d.id in first]

    def count_documents(self):
        now = _now()
        with self._lock:
            return sum(1 for d in self._docs.values() if d.session_id is None and _visible(d, None, now))

    def count_session_documents(self, session_id=None):
        now = _now()
        with self._lock:
            return sum(
                1
                for d in self._docs.values()
                if d.session_id is not None
                and (session_id is None or d.session_id == session_id)
                and (d.expires_at is None or d.expires_at > now)
            )

    def purge_expired(self):
        now = _now()
        with self._lock:
            gone = {i for i, d in self._docs.items() if d.expires_at is not None and d.expires_at <= now}
            for i in gone:
                del self._docs[i]
            self._chunks = [c for c in self._chunks if c[0] not in gone]
        return len(gone)


# ─── pgvector ────────────────────────────────────────────────────────────────


class PgVectorStore:
    """Chunks and their embeddings in Postgres with the pgvector extension.

    Every statement names the `public` schema explicitly, so a connection with
    an empty search_path (seen after restoring dumps through Neon's pooler)
    still works.
    """

    name = "pgvector"

    def __init__(self, database_url: str, dim: int):
        from psycopg_pool import ConnectionPool

        self.dim = dim
        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=0,
            max_size=4,
            # Neon suspends idle computes and drops their connections: check
            # each connection before use and replace dead ones.
            check=ConnectionPool.check_connection,
            max_idle=120,
            kwargs={"autocommit": True},
            configure=self._configure,
            open=True,
        )
        self._migrate()

    @staticmethod
    def _configure(conn) -> None:
        from pgvector.psycopg import register_vector

        # register_vector looks the "vector" type up by name, so pin the schema first.
        conn.execute("SET search_path TO public")
        register_vector(conn)
        # pgvector >= 0.8: keep scanning the HNSW index until enough rows pass the
        # session filter, instead of returning too few results. Older versions: skip.
        with contextlib.suppress(Exception):
            conn.execute("SET hnsw.iterative_scan = relaxed_order")

    def _migrate(self) -> None:
        # The extension must exist before register_vector can find the type,
        # so create it on a plain connection first.
        import psycopg

        with psycopg.connect(self.pool.conninfo, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS public.rag_documents (
                  id           uuid PRIMARY KEY,
                  filename     text        NOT NULL,
                  content_type text        NOT NULL,
                  size_bytes   integer     NOT NULL,
                  chunk_count  integer     NOT NULL,
                  created_at   timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS public.rag_chunks (
                  id          bigserial PRIMARY KEY,
                  document_id uuid    NOT NULL REFERENCES public.rag_documents(id) ON DELETE CASCADE,
                  chunk_index integer NOT NULL,
                  content     text    NOT NULL,
                  embedding   public.vector({self.dim}) NOT NULL
                )
                """
            )
            row = conn.execute(
                """
                SELECT a.atttypmod FROM pg_attribute a
                WHERE a.attrelid = 'public.rag_chunks'::regclass AND a.attname = 'embedding'
                """
            ).fetchone()
            if row and row[0] not in (-1, self.dim):
                raise RuntimeError(
                    f"rag_chunks.embedding has dimension {row[0]} but the embedding model produces {self.dim}. "
                    "Keep the previous EMBEDDING_MODEL, or drop the rag_* tables to re-index with the new one."
                )
            if self.dim <= 2000:  # pgvector's HNSW limit for the vector type
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx "
                    "ON public.rag_chunks USING hnsw (embedding public.vector_cosine_ops)"
                )
            else:
                log.warning("Embeddings have %d dimensions (>2000): no HNSW index, exact search only.", self.dim)
            conn.execute("CREATE INDEX IF NOT EXISTS rag_chunks_document_idx ON public.rag_chunks (document_id)")
            # Visitor sessions (added after the first release: ALTER keeps old databases working).
            conn.execute("ALTER TABLE public.rag_documents ADD COLUMN IF NOT EXISTS session_id uuid")
            conn.execute("ALTER TABLE public.rag_documents ADD COLUMN IF NOT EXISTS expires_at timestamptz")
            conn.execute("CREATE INDEX IF NOT EXISTS rag_documents_session_idx ON public.rag_documents (session_id)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS rag_documents_expires_idx ON public.rag_documents (expires_at) "
                "WHERE expires_at IS NOT NULL"
            )

    _DOC_COLUMNS = "id, filename, content_type, size_bytes, chunk_count, created_at, session_id, expires_at"
    # Shared documents, plus the caller's session documents; never expired ones.
    _VISIBLE = "(d.expires_at IS NULL OR d.expires_at > now()) AND (d.session_id IS NULL OR d.session_id = %s)"

    @staticmethod
    def _uuid(value: str | None) -> uuid.UUID | None:
        if value is None:
            return None
        try:
            return uuid.UUID(value)
        except ValueError:
            return None

    @staticmethod
    def _doc(r) -> StoredDocument:
        return StoredDocument(str(r[0]), r[1], r[2], r[3], r[4], r[5], str(r[6]) if r[6] else None, r[7])

    def add_document(self, filename, content_type, size_bytes, chunks, vectors, session_id=None, expires_at=None):
        import numpy as np

        doc_id = uuid.uuid4()
        with self.pool.connection() as conn, conn.transaction():
            created = conn.execute(
                "INSERT INTO public.rag_documents "
                "(id, filename, content_type, size_bytes, chunk_count, session_id, expires_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING created_at",
                (doc_id, filename, content_type, size_bytes, len(chunks), self._uuid(session_id), expires_at),
            ).fetchone()[0]
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO public.rag_chunks (document_id, chunk_index, content, embedding) "
                    "VALUES (%s, %s, %s, %s)",
                    [
                        (doc_id, i, text, np.asarray(vec, dtype=np.float32))
                        for i, (text, vec) in enumerate(zip(chunks, vectors, strict=True))
                    ],
                )
        return StoredDocument(
            str(doc_id), filename, content_type, size_bytes, len(chunks), created, session_id, expires_at
        )

    def get_document(self, document_id):
        doc_uuid = self._uuid(document_id)
        if doc_uuid is None:
            return None
        with self.pool.connection() as conn:
            r = conn.execute(
                f"SELECT {self._DOC_COLUMNS} FROM public.rag_documents d "
                "WHERE d.id = %s AND (d.expires_at IS NULL OR d.expires_at > now())",
                (doc_uuid,),
            ).fetchone()
        return self._doc(r) if r else None

    def list_documents(self, session_id=None):
        with self.pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {self._DOC_COLUMNS} FROM public.rag_documents d WHERE {self._VISIBLE} "
                "ORDER BY d.created_at DESC",
                (self._uuid(session_id),),
            ).fetchall()
        return [self._doc(r) for r in rows]

    def delete_document(self, document_id):
        doc_uuid = self._uuid(document_id)
        if doc_uuid is None:
            return False
        with self.pool.connection() as conn:
            cur = conn.execute("DELETE FROM public.rag_documents WHERE id = %s", (doc_uuid,))
            return cur.rowcount > 0

    def search(self, vector, k, session_id=None):
        import numpy as np

        q = np.asarray(vector, dtype=np.float32)
        with self.pool.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.document_id, d.filename, c.chunk_index, c.content,
                       1 - (c.embedding OPERATOR(public.<=>) %s) AS score
                FROM public.rag_chunks c
                JOIN public.rag_documents d ON d.id = c.document_id
                WHERE {self._VISIBLE}
                ORDER BY c.embedding OPERATOR(public.<=>) %s
                LIMIT %s
                """,
                (q, self._uuid(session_id), q, k),
            ).fetchall()
        return [Hit(str(r[0]), r[1], r[2], r[3], float(r[4])) for r in rows]

    def first_chunks(self, limit, session_id=None):
        with self.pool.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.document_id, d.filename, c.chunk_index, c.content
                FROM public.rag_chunks c
                JOIN public.rag_documents d ON d.id = c.document_id
                WHERE c.chunk_index = 0 AND {self._VISIBLE}
                ORDER BY d.session_id IS NULL, d.created_at DESC
                LIMIT %s
                """,
                (self._uuid(session_id), limit),
            ).fetchall()
        return [Hit(str(r[0]), r[1], r[2], r[3], 0.0) for r in rows]

    def count_documents(self):
        with self.pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM public.rag_documents WHERE session_id IS NULL").fetchone()[0]

    def count_session_documents(self, session_id=None):
        sql = "SELECT count(*) FROM public.rag_documents WHERE session_id IS NOT NULL AND expires_at > now()"
        params: tuple = ()
        if session_id is not None:
            sql += " AND session_id = %s"
            params = (self._uuid(session_id),)
        with self.pool.connection() as conn:
            return conn.execute(sql, params).fetchone()[0]

    def purge_expired(self):
        with self.pool.connection() as conn:
            cur = conn.execute("DELETE FROM public.rag_documents WHERE expires_at IS NOT NULL AND expires_at <= now()")
            return cur.rowcount
