from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    content_type: str
    size_bytes: int
    chunk_count: int
    created_at: datetime
    scope: Literal["shared", "session"] = Field(description="shared = demo base; session = this visitor's trial upload")
    expires_at: datetime | None = None


class IngestResult(BaseModel):
    documents: list[DocumentOut]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    # Previous turns of the conversation, oldest first; only the last few are used.
    history: list[Turn] = Field(default_factory=list, max_length=20)


class Source(BaseModel):
    ref: int = Field(description="Number used in the answer, e.g. [1]")
    document_id: str
    filename: str
    chunk_index: int
    score: float
    excerpt: str


class AskOut(BaseModel):
    answer: str
    sources: list[Source]
    model: str | None = None


class Health(BaseModel):
    status: str
    version: str
    store: str
    documents: int


class PublicConfig(BaseModel):
    visitor_uploads: bool
    visitor_max_files: int
    visitor_max_upload_mb: int
    visitor_ttl_minutes: int
    admin_max_upload_mb: int
    allowed_extensions: list[str]
