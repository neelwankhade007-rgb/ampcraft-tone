import json
import math
from pathlib import Path
from types import SimpleNamespace

from tone_engine.extraction import EvidenceExtractor, ExtractionResult
from tone_engine.ingestion.web_search import WebSearchResult
from tone_engine.pipeline import ResearchPipeline
from tone_engine.retrieval import HybridRetriever, KeywordStore, VectorStore
from tone_engine.schemas.document import ResearchDocument
from tone_engine.schemas.enums import DocumentFormat, EvidenceStatus, KnowledgeDomain, SourceType


class _FakeEmbedder:
    @staticmethod
    def _encode_one(text: str) -> list[float]:
        lowered = text.lower()
        vec = [
            1.0 if ("cali" in lowered or "rectifier" in lowered or "rectifire" in lowered) else 0.1,
            1.0 if ("nux" in lowered or "mighty" in lowered) else 0.1,
            1.0 if "amp" in lowered else 0.1,
            1.0 if "guitar" in lowered else 0.1,
        ]
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class _FakeGroqClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self._handler(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def _make_pipeline(tmp_path: Path, groq_handler, search_fn=None, load_fn=None) -> ResearchPipeline:
    retriever = HybridRetriever(
        vector_store=VectorStore(persist_dir=tmp_path / "vs", embedder=_FakeEmbedder()),
        keyword_store=KeywordStore(db_path=tmp_path / "kw.db"),
    )
    extractor = EvidenceExtractor(groq_client=_FakeGroqClient(groq_handler))
    return ResearchPipeline(
        retriever=retriever,
        extractor=extractor,
        search_fn=search_fn,
        load_fn=load_fn,
    )


def _extract_first_chunk_id(messages: list[dict]) -> str:
    user_msg = messages[-1]["content"]
    for line in user_msg.splitlines():
        if line.startswith("chunk_id: "):
            return line.split("chunk_id: ", 1)[1].strip()
    return ""


def test_pipeline_use_web_false_queries_local_only(tmp_path: Path):
    web_called = False

    def fake_search(query: str, max_results: int = 5):
        nonlocal web_called
        web_called = True
        return []

    def groq_handler(kwargs):
        cid = _extract_first_chunk_id(kwargs["messages"])
        return json.dumps(
            {
                "established": True,
                "summary": "Cali Rectifire is based on MESA/Boogie Dual Rectifier.",
                "claims": [
                    {
                        "subject": "Cali Rectifire",
                        "attribute": "based_on",
                        "value": "MESA/Boogie Dual Rectifier",
                        "chunk_id": cid,
                        "evidence_text": "Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier",
                    }
                ],
            }
        )

    pipeline = _make_pipeline(tmp_path, groq_handler, search_fn=fake_search, load_fn=lambda r, max_docs=2: [])
    local_doc = ResearchDocument(
        title="Manual",
        content="Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier",
        source_uri="data/documents/manual.pdf",
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
        document_format=DocumentFormat.PDF,
    )
    pipeline.ingest_document(local_doc)

    result = pipeline.research("What is Cali Rectifire based on?", use_web=False)

    assert web_called is False
    assert isinstance(result, ExtractionResult)
    assert result.established is True
    assert result.status == EvidenceStatus.SUPPORTED
    assert len(result.claims) == 1
    assert result.claims[0].context["source_uri"] == "data/documents/manual.pdf"


def test_pipeline_use_web_true_ingests_and_cites_web_doc(tmp_path: Path):
    def fake_search(query: str, max_results: int = 5):
        return [
            WebSearchResult(
                title="NUX Mighty Lite BT MKII Review",
                url="https://example.com/nux-mighty-lite",
                snippet="Amp models info",
                domain="example.com",
            )
        ]

    def fake_load(results, max_docs: int = 2):
        return [
            ResearchDocument(
                title="NUX Mighty Lite BT MKII Review",
                content="The NUX Mighty Lite BT MKII includes Plexi and Recto amp models for guitar.",
                source_uri="https://example.com/nux-mighty-lite",
                domain=KnowledgeDomain.GEAR,
                source_type=SourceType.TONE_GUIDE,
                document_format=DocumentFormat.WEB_PAGE,
            )
        ]

    def groq_handler(kwargs):
        cid = _extract_first_chunk_id(kwargs["messages"])
        return json.dumps(
            {
                "established": True,
                "summary": "NUX Mighty Lite BT MKII includes Plexi and Recto amp models.",
                "claims": [
                    {
                        "subject": "NUX Mighty Lite BT MKII",
                        "attribute": "amp_models",
                        "value": "Plexi and Recto",
                        "chunk_id": cid,
                        "evidence_text": "NUX Mighty Lite BT MKII includes Plexi and Recto amp models",
                    }
                ],
            }
        )

    pipeline = _make_pipeline(tmp_path, groq_handler, search_fn=fake_search, load_fn=fake_load)
    result = pipeline.research("NUX Mighty Lite BT MKII amp models", use_web=True)

    assert result.established is True
    assert len(result.claims) == 1
    assert result.claims[0].context["source_uri"] == "https://example.com/nux-mighty-lite"
    assert pipeline.retriever.vector_store.count() == 1
    assert pipeline.retriever.keyword_store.count() == 1


def test_pipeline_absent_query_returns_not_established(tmp_path: Path):
    def groq_handler(kwargs):
        return json.dumps(
            {
                "established": False,
                "summary": "No evidence found for Neural DSP Quad Cortex.",
                "claims": [],
            }
        )

    pipeline = _make_pipeline(tmp_path, groq_handler, search_fn=lambda q, max_results=5: [], load_fn=lambda r, max_docs=2: [])
    local_doc = ResearchDocument(
        title="Manual",
        content="Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier",
        source_uri="data/documents/manual.pdf",
        domain=KnowledgeDomain.GEAR,
        document_format=DocumentFormat.PDF,
    )
    pipeline.ingest_document(local_doc)

    result = pipeline.research("Does HX Stomp include Neural DSP Quad Cortex?", use_web=False)
    assert result.established is False
    assert result.status == EvidenceStatus.UNSUPPORTED
    assert result.claims == []


def test_pipeline_re_research_with_web_is_idempotent(tmp_path: Path):
    def fake_search(query: str, max_results: int = 5):
        return [
            WebSearchResult(
                title="NUX Guide",
                url="https://example.com/nux",
                snippet="NUX",
                domain="example.com",
            )
        ]

    def fake_load(results, max_docs: int = 2):
        return [
            ResearchDocument(
                title="NUX Guide",
                content="NUX Mighty Lite BT MKII features 7 amp models for guitar.",
                source_uri="https://example.com/nux",
                domain=KnowledgeDomain.GEAR,
                document_format=DocumentFormat.WEB_PAGE,
            )
        ]

    def groq_handler(kwargs):
        return json.dumps({"established": False, "summary": "Checked.", "claims": []})

    pipeline = _make_pipeline(tmp_path, groq_handler, search_fn=fake_search, load_fn=fake_load)

    pipeline.research("NUX Mighty Lite BT MKII", use_web=True)
    v_count_1 = pipeline.retriever.vector_store.count()
    k_count_1 = pipeline.retriever.keyword_store.count()

    pipeline.research("NUX Mighty Lite BT MKII", use_web=True)
    assert pipeline.retriever.vector_store.count() == v_count_1
    assert pipeline.retriever.keyword_store.count() == k_count_1
