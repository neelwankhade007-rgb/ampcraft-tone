import json
from types import SimpleNamespace

from tone_engine.extraction import EvidenceExtractor, ExtractionResult
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk
from tone_engine.schemas.enums import EvidenceStatus


class _FakeCompletions:
    def __init__(self, responses: list[str], reject_json_schema: bool = False):
        self._responses = list(responses)
        self._reject_json_schema = reject_json_schema
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if (
            self._reject_json_schema
            and kwargs.get("response_format", {}).get("type") == "json_schema"
        ):
            raise RuntimeError("json_schema not supported")
        content = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeGroqClient:
    def __init__(self, responses: list[str], reject_json_schema: bool = False):
        self.completions = _FakeCompletions(
            responses,
            reject_json_schema=reject_json_schema,
        )
        self.chat = SimpleNamespace(completions=self.completions)


def _sample_retrieved_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="chunk-cali-30",
                document_id="doc-manual",
                text="| Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier® |",
                chunk_index=10,
                page_number=30,
                section_title="Amp Models",
                metadata={
                    "table_id": "p30-t2",
                    "source_uri": "data/documents/manual.pdf",
                },
            ),
            semantic_score=0.6423,
            keyword_score=12.87,
            combined_score=0.0325,
            rank=1,
        )
    ]


def test_extract_empty_chunks_skips_client_call():
    client = _FakeGroqClient([])
    extractor = EvidenceExtractor(groq_client=client)

    result = extractor.extract("What is Cali Rectifire based on?", [])

    assert isinstance(result, ExtractionResult)
    assert result.established is False
    assert result.status == EvidenceStatus.UNSUPPORTED
    assert result.claims == []
    assert client.completions.calls == []


def test_extract_hydrates_valid_claim_metadata_from_chunk():
    payload = json.dumps(
        {
            "established": True,
            "summary": "Cali Rectifire is based on the MESA/Boogie Dual Rectifier.",
            "claims": [
                {
                    "subject": "Cali Rectifire",
                    "attribute": "based_on",
                    "value": "MESA/Boogie Dual Rectifier",
                    "domain": "gear",
                    "claim_type": "gear_specification",
                    "chunk_id": "chunk-cali-30",
                    "evidence_text": "| Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier® |",
                }
            ],
        }
    )
    client = _FakeGroqClient([payload], reject_json_schema=True)
    extractor = EvidenceExtractor(groq_client=client)

    result = extractor.extract(
        "What is Cali Rectifire based on?",
        _sample_retrieved_chunks(),
    )

    assert result.established is True
    assert result.status == EvidenceStatus.SUPPORTED
    assert len(result.claims) == 1
    claim = result.claims[0]
    assert claim.subject == "Cali Rectifire"
    assert claim.value == "MESA/Boogie Dual Rectifier"
    assert claim.references[0].chunk_id == "chunk-cali-30"
    assert claim.references[0].document_id == "doc-manual"
    assert claim.context["page_number"] == 30
    assert claim.context["table_id"] == "p30-t2"
    assert claim.context["source_uri"] == "data/documents/manual.pdf"
    assert len(client.completions.calls) == 2  # json_schema fallback to json_object


def test_citation_guard_strips_hallucinated_chunk_id():
    payload = json.dumps(
        {
            "established": True,
            "summary": "Extracted claims.",
            "claims": [
                {
                    "subject": "Cali Rectifire",
                    "attribute": "based_on",
                    "value": "MESA/Boogie Dual Rectifier",
                    "chunk_id": "chunk-cali-30",
                    "evidence_text": "Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier®",
                },
                {
                    "subject": "Hallucinated Amp",
                    "attribute": "based_on",
                    "value": "Fake Amp",
                    "chunk_id": "nonexistent-chunk-id",
                    "evidence_text": "Fake quote",
                },
            ],
        }
    )
    client = _FakeGroqClient([payload])
    extractor = EvidenceExtractor(groq_client=client)

    result = extractor.extract(
        "What is Cali Rectifire based on?",
        _sample_retrieved_chunks(),
    )

    assert result.established is True
    assert len(result.claims) == 1
    assert result.claims[0].subject == "Cali Rectifire"


def test_extract_absent_information_returns_not_established():
    payload = json.dumps(
        {
            "established": False,
            "summary": "The provided chunks do not mention a Revv Generator amp model.",
            "claims": [],
        }
    )
    client = _FakeGroqClient([payload])
    extractor = EvidenceExtractor(groq_client=client)

    result = extractor.extract(
        "Does HX Stomp include a Revv Generator amp model?",
        _sample_retrieved_chunks(),
    )

    assert result.established is False
    assert result.status == EvidenceStatus.UNSUPPORTED
    assert result.claims == []
    assert "do not mention" in result.summary
