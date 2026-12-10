from datetime import datetime

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    content_type: str
    size_bytes: int
    chunk_count: int
    created_at: datetime


class IngestResult(BaseModel):
    documents: list[DocumentOut]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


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
