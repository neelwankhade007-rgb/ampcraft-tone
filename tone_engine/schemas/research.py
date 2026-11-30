
from pydantic import BaseModel, Field, field_validator

from .enums import KnowledgeDomain


class ResearchRequest(BaseModel):
    song: str = Field(min_length=1)
    artist: str = Field(min_length=1)

    album: str | None = None
    guitarist: str | None = None
    section: str | None = None
    version: str | None = None

    @field_validator("song", "artist", mode="before")
    @classmethod
    def clean_text(cls, value):
        if isinstance(value, str):
            return value.strip()

        return value


class SearchQuery(BaseModel):
    query: str = Field(min_length=1)
    domain: KnowledgeDomain
    purpose: str | None = None


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    query: str
