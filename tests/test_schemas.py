
import pytest

from pydantic import ValidationError

from tone_engine.schemas.research import ResearchRequest

from tone_engine.schemas.document import (
    ResearchDocument,
    DocumentChunk,
    RetrievedChunk,
)

from tone_engine.schemas.evidence import (
    EvidenceClaim,
    EvidenceReference,
)

from tone_engine.schemas.enums import (
    KnowledgeDomain,
    SourceType,
    DocumentFormat,
    ClaimType,
    EvidenceStatus,
)


def test_research_request():
    request = ResearchRequest(
        song="  One Step Closer  ",
        artist="Linkin Park"
    )

    assert request.song == "One Step Closer"
    assert request.album is None


def test_empty_song():
    with pytest.raises(ValidationError):
        ResearchRequest(
            song="   ",
            artist="Linkin Park"
        )


def test_document_creation():
    document = ResearchDocument(
        title="Example Tone Guide",
        content="For this recreation, set gain to 7.",
        source_uri="local://example-guide",
        domain=KnowledgeDomain.SONG,
        source_type=SourceType.TONE_GUIDE,
        document_format=DocumentFormat.TEXT
    )

    assert document.document_id
    assert document.content
    assert document.metadata == {}


def test_evidence_pipeline():
    document = ResearchDocument(
        title="Example Tone Guide",
        content="For this recreation, set gain to 7.",
        source_uri="local://example-guide",
        domain=KnowledgeDomain.SONG,
        source_type=SourceType.TONE_GUIDE,
        document_format=DocumentFormat.TEXT
    )

    chunk = DocumentChunk(
        document_id=document.document_id,
        text=document.content,
        chunk_index=0
    )

    retrieved = RetrievedChunk(
        chunk=chunk,
        rank=1
    )

    reference = EvidenceReference(
        document_id=document.document_id,
        chunk_id=retrieved.chunk.chunk_id,
        evidence_text="For this recreation, set gain to 7."
    )

    claim = EvidenceClaim(
        domain=KnowledgeDomain.SONG,
        claim_type=ClaimType.RECREATION,
        subject="Amplifier",
        attribute="gain",
        value=7,
        unit="0-10",
        references=[reference]
    )

    assert claim.value == 7
    assert claim.status == EvidenceStatus.UNVALIDATED
    assert claim.references[0].chunk_id == chunk.chunk_id
    assert claim.references[0].document_id == document.document_id

def test_empty_chunk():
    with pytest.raises(ValidationError):
        DocumentChunk(
            document_id="test_document",
            text="   ",
            chunk_index=0
        )