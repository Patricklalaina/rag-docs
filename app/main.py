"""RAG-Docs API: upload documents, then ask questions answered from them, with sources."""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from . import __version__
from .config import Settings, get_settings
from .loaders import ALLOWED_EXTENSIONS, UnsupportedFile, extension_of, extract_text, split_text
from .rag import EmptyAnswer, RagPipeline
from .schemas import AskIn, AskOut, DocumentOut, Health, IngestResult, Source
from .store import InMemoryStore, PgVectorStore, StoredDocument, VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag_docs")

STATIC_DIR = Path(__file__).parent / "static"

# Declared as a security scheme so Swagger (/docs) shows an "Authorize" button.
# Module level: annotations are resolved from module globals.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "local":
        from .embeddings import FastEmbedEmbeddings

        return FastEmbedEmbeddings(
            settings.embedding_model,
            settings.embedding_cache_dir,
            settings.embedding_batch_size,
            settings.embedding_dimensions,
        )
    if not settings.openrouter_api_key:
        raise RuntimeError("EMBEDDING_PROVIDER=openrouter needs OPENROUTER_API_KEY (or use EMBEDDING_PROVIDER=local).")
    from .embeddings import OpenRouterEmbeddings

    return OpenRouterEmbeddings(
        settings.embedding_model,
        settings.openrouter_api_key,
        settings.openrouter_base_url,
        settings.embedding_dimensions,
        settings.embedding_batch_size,
    )


def embedding_dim(embeddings: Embeddings, settings: Settings) -> int:
    """Vector size to store. Truncated models report it from config; otherwise ask the model once."""
    probe = len(embeddings.embed_query("dimension probe"))
    if settings.embedding_dimensions and probe != settings.embedding_dimensions:
        raise RuntimeError(
            f"{settings.embedding_model} returns {probe} dimensions, fewer than EMBEDDING_DIMENSIONS="
            f"{settings.embedding_dimensions}. Lower EMBEDDING_DIMENSIONS or pick another model."
        )
    return probe


def build_llm(settings: Settings) -> BaseChatModel | None:
    if not settings.openrouter_api_key:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_s,
        max_retries=1,
        default_headers={"X-Title": "RAG-Docs"},
    )


def create_app(
    settings: Settings | None = None,
    store: VectorStore | None = None,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
) -> FastAPI:
    """App factory. Tests inject fakes; production builds everything from settings."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        emb = embeddings if embeddings is not None else build_embeddings(settings)
        st = store
        if st is None:
            if settings.database_url:
                st = PgVectorStore(settings.database_url, embedding_dim(emb, settings))
            else:
                log.warning("DATABASE_URL is empty: using an in-memory store (documents are lost on restart).")
                st = InMemoryStore()
        chat = llm if llm is not None else build_llm(settings)
        app.state.store = st
        app.state.pipeline = (
            RagPipeline(st, emb, chat, top_k=settings.top_k, min_score=settings.min_score) if chat else None
        )
        app.state.embeddings = emb
        log.info(
            "RAG-Docs %s ready (store=%s, embeddings=%s, llm=%s)",
            __version__,
            st.name,
            settings.embedding_model,
            settings.llm_model if chat else "off",
        )
        yield

    app = FastAPI(
        title="RAG-Docs API",
        version=__version__,
        description=(
            "Upload PDF, Markdown or text files, then ask questions. Answers come only from your documents "
            "and cite the passages they use. Writes need the `X-API-Key` header."
        ),
        lifespan=lifespan,
    )

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins or ["*"], allow_methods=["*"], allow_headers=["*"])

    # ── Dependencies ──────────────────────────────────────────────────────────

    def require_api_key(x_api_key: Annotated[str | None, Security(api_key_header)] = None) -> None:
        if not settings.admin_api_key:
            raise HTTPException(503, "Uploads are disabled: ADMIN_API_KEY is not set on the server.")
        if not x_api_key or not secrets.compare_digest(x_api_key, settings.admin_api_key):
            raise HTTPException(401, "Missing or wrong X-API-Key header.")

    hits: dict[str, deque[float]] = defaultdict(deque)
    hits_lock = threading.Lock()

    def rate_limit(request: Request) -> None:
        # Behind Render's proxy the client IP is the first X-Forwarded-For entry.
        fwd = request.headers.get("x-forwarded-for", "")
        ip = fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")
        now = time.monotonic()
        with hits_lock:
            q = hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= settings.ask_rate_limit:
                raise HTTPException(429, "Too many questions. Wait a minute and try again.")
            q.append(now)

    def to_out(d: StoredDocument) -> DocumentOut:
        return DocumentOut(**d.__dict__)

    # ── Chat UI (static files, same origin as the API: no CORS needed) ────────

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # ── Routes ────────────────────────────────────────────────────────────────

    @app.get("/health", response_model=Health, tags=["system"])
    def health(request: Request) -> Health:
        st: VectorStore = request.app.state.store
        return Health(status="ok", version=settings.app_git_sha, store=st.name, documents=st.count_documents())

    @app.get("/documents", response_model=list[DocumentOut], tags=["documents"])
    def list_documents(request: Request) -> list[DocumentOut]:
        return [to_out(d) for d in request.app.state.store.list_documents()]

    @app.post(
        "/documents",
        response_model=IngestResult,
        status_code=201,
        tags=["documents"],
        dependencies=[Depends(require_api_key)],
        summary="Upload and index documents (.pdf, .md, .txt)",
    )
    def upload_documents(request: Request, files: Annotated[list[UploadFile], File()]) -> IngestResult:
        max_bytes = settings.max_upload_mb * 1024 * 1024
        prepared = []
        # Validate everything first so one bad file doesn't leave half a batch indexed.
        for f in files:
            name = f.filename or "untitled"
            data = f.file.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise HTTPException(413, f"'{name}' is larger than {settings.max_upload_mb} MB.")
            try:
                text = extract_text(name, data)
            except UnsupportedFile as exc:
                raise HTTPException(415, str(exc)) from exc
            chunks = split_text(text, settings.chunk_size, settings.chunk_overlap)
            prepared.append((name, ALLOWED_EXTENSIONS[extension_of(name)], len(data), chunks))

        emb: Embeddings = request.app.state.embeddings
        st: VectorStore = request.app.state.store
        stored = []
        for name, ctype, size, chunks in prepared:
            vectors = emb.embed_documents(chunks)
            stored.append(st.add_document(name, ctype, size, chunks, vectors))
            log.info("Indexed %s: %d chunks", name, len(chunks))
        return IngestResult(documents=[to_out(d) for d in stored])

    @app.delete(
        "/documents/{document_id}", status_code=204, tags=["documents"], dependencies=[Depends(require_api_key)]
    )
    def delete_document(request: Request, document_id: str) -> None:
        if not request.app.state.store.delete_document(document_id):
            raise HTTPException(404, "No document with this id.")

    @app.post("/ask", response_model=AskOut, tags=["questions"], dependencies=[Depends(rate_limit)])
    def ask(request: Request, body: AskIn) -> AskOut:
        pipeline: RagPipeline | None = request.app.state.pipeline
        if pipeline is None:
            raise HTTPException(503, "Questions are disabled: OPENROUTER_API_KEY is not set on the server.")
        try:
            history = [(t.role, t.content) for t in body.history]
            result = pipeline.answer(body.question.strip(), body.top_k, history)
        except EmptyAnswer as exc:
            raise HTTPException(502, "The language model returned an empty answer. Try again.") from exc
        except Exception as exc:
            log.exception("LLM call failed")
            raise HTTPException(502, "The language model is unavailable right now. Try again in a moment.") from exc

        sources = [
            Source(
                ref=i,
                document_id=h.document_id,
                filename=h.filename,
                chunk_index=h.chunk_index,
                score=round(h.score, 4),
                excerpt=h.content[:400],
            )
            for i, h in enumerate(result.hits, 1)
        ]
        return AskOut(answer=result.text, sources=sources, model=result.model)

    return app


app = create_app()
