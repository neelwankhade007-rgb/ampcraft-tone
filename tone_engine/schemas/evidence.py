

from uuid import uuid4

from pydantic import BaseModel, Field

from .enums import (
    ClaimType,
    EvidenceStatus,
    KnowledgeDomain,
)


class EvidenceReference(BaseModel):
    document_id: str
    chunk_id: str

    evidence_text: str = Field(min_length=1)


class EvidenceClaim(BaseModel):
    claim_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    domain: KnowledgeDomain
    claim_type: ClaimType

    subject: str
    attribute: str
    value: str | int | float | bool | None

    unit: str | None = None

    references: list[EvidenceReference] = Field(
        default_factory=list
    )

    status: EvidenceStatus = EvidenceStatus.UNVALIDATED

    context: dict = Field(default_factory=dict)

    notes: str | None = None
