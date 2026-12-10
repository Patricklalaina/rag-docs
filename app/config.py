from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables (or a local .env file)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Storage: a Postgres URL with pgvector (Neon in production). Empty = in-memory store,
    # handy for local experiments, lost on restart.
    database_url: str = ""

    # LLM through OpenRouter's OpenAI-compatible API.
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "openrouter/free"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1500
    llm_timeout_s: float = 45.0

    # Embeddings. "openrouter" (default) calls OpenRouter's /embeddings API: almost no
    # RAM, which fits Render's free 512 MB instance. "local" runs fastembed (ONNX) in
    # the process: no API, but needs requirements-local.txt and more memory.
    embedding_provider: Literal["openrouter", "local"] = "openrouter"
    embedding_model: str = "nvidia/nemotron-3.5-embed-1b:free"
    # Keep the first N dimensions and re-normalise (Matryoshka truncation). pgvector's
    # HNSW index accepts at most 2000 dimensions; 1024 keeps it fast and small.
    # 0 = keep the model's full size.
    embedding_dimensions: int = 1024
    embedding_batch_size: int = 32
    embedding_cache_dir: str | None = None

    # Chunking and retrieval.
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = Field(default=4, ge=1, le=20)
    min_score: float = 0.25

    # Uploads to the shared demo base need the admin key ("X-API-Key").
    max_upload_mb: int = 10
    admin_api_key: str = ""

    # Visitor trial space: anyone can upload a few small files without a key.
    # They are visible only to that browser session and deleted after the TTL.
    visitor_uploads: bool = True
    visitor_max_files: int = 3
    visitor_max_upload_mb: int = 2
    visitor_ttl_minutes: int = 60
    visitor_max_active_documents: int = 100  # across all visitors: protects the database
    visitor_upload_rate_limit: int = 6  # uploads per IP per 10 minutes

    # Comma-separated browser origins allowed to call the API ("*" for any).
    cors_origins: str = "*"
    # Questions per minute per client IP.
    ask_rate_limit: int = 10

    # Git commit baked into the image at build time (see Dockerfile). The GitOps
    # reconcile job reads it from /health to confirm the right version is live.
    app_git_sha: str = "dev"


@lru_cache
def get_settings() -> Settings:
    return Settings()
