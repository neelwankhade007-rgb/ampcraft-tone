
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from .enums import (
    KnowledgeDomain,
    SourceType,
    DocumentFormat,
)


class ResearchDocument(BaseModel):
    document_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    title: str
    content: str = Field(min_length=1)

    source_uri: str

    domain: KnowledgeDomain
    source_type: SourceType = SourceType.UNKNOWN
    document_format: DocumentFormat

    author: str | None = None
    published_at: datetime | None = None

    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    metadata: dict = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    chunk_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    document_id: str

    text: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)

    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None

    metadata: dict = Field(default_factory=dict)

    @field_validator("text", mode="before")
    @classmethod
    def clean_chunk_text(cls, value):
        if isinstance(value, str):
            return value.strip()

        return value


class RetrievedChunk(BaseModel):
    chunk: DocumentChunk

    semantic_score: float | None = None
    keyword_score: float | None = None
    combined_score: float | None = None

    rank: int = Field(ge=1)
