"""Vector stores: pgvector on Postgres (production) and an in-memory one (dev/tests).

Both store whole documents plus their chunks, so documents can be listed and
deleted as a unit, which a bare vector index can't do.
"""

from __future__ import annotations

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
        self, filename: str, content_type: str, size_bytes: int, chunks: list[str], vectors: list[list[float]]
    ) -> StoredDocument: ...

    def list_documents(self) -> list[StoredDocument]: ...

    def delete_document(self, document_id: str) -> bool: ...

    def search(self, vector: list[float], k: int) -> list[Hit]: ...

    def count_documents(self) -> int: ...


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

    def add_document(self, filename, content_type, size_bytes, chunks, vectors):
        doc = StoredDocument(
            id=str(uuid.uuid4()),
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            chunk_count=len(chunks),
            created_at=datetime.now(UTC),
        )
        with self._lock:
            self._docs[doc.id] = doc
            self._chunks.extend(
                (doc.id, i, text, vec) for i, (text, vec) in enumerate(zip(chunks, vectors, strict=True))
            )
        return doc

    def list_documents(self):
        with self._lock:
            return sorted(self._docs.values(), key=lambda d: d.created_at, reverse=True)

    def delete_document(self, document_id):
        with self._lock:
            if document_id not in self._docs:
                return False
            del self._docs[document_id]
            self._chunks = [c for c in self._chunks if c[0] != document_id]
            return True

    def search(self, vector, k):
        with self._lock:
            scored = [
                Hit(doc_id, self._docs[doc_id].filename, idx, text, _cosine(vector, vec))
                for doc_id, idx, text, vec in self._chunks
            ]
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    def count_documents(self):
        with self._lock:
            return len(self._docs)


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

    def add_document(self, filename, content_type, size_bytes, chunks, vectors):
        import numpy as np

        doc_id = uuid.uuid4()
        with self.pool.connection() as conn, conn.transaction():
            created = conn.execute(
                "INSERT INTO public.rag_documents (id, filename, content_type, size_bytes, chunk_count) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING created_at",
                (doc_id, filename, content_type, size_bytes, len(chunks)),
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
        return StoredDocument(str(doc_id), filename, content_type, size_bytes, len(chunks), created)

    def list_documents(self):
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, filename, content_type, size_bytes, chunk_count, created_at "
                "FROM public.rag_documents ORDER BY created_at DESC"
            ).fetchall()
        return [StoredDocument(str(r[0]), r[1], r[2], r[3], r[4], r[5]) for r in rows]

    def delete_document(self, document_id):
        try:
            doc_uuid = uuid.UUID(document_id)
        except ValueError:
            return False
        with self.pool.connection() as conn:
            cur = conn.execute("DELETE FROM public.rag_documents WHERE id = %s", (doc_uuid,))
            return cur.rowcount > 0

    def search(self, vector, k):
        import numpy as np

        q = np.asarray(vector, dtype=np.float32)
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.document_id, d.filename, c.chunk_index, c.content,
                       1 - (c.embedding OPERATOR(public.<=>) %s) AS score
                FROM public.rag_chunks c
                JOIN public.rag_documents d ON d.id = c.document_id
                ORDER BY c.embedding OPERATOR(public.<=>) %s
                LIMIT %s
                """,
                (q, q, k),
            ).fetchall()
        return [Hit(str(r[0]), r[1], r[2], r[3], float(r[4])) for r in rows]

    def count_documents(self):
        with self.pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM public.rag_documents").fetchone()[0]
