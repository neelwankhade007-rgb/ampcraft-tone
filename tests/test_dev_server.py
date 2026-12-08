from types import SimpleNamespace

from fastapi.testclient import TestClient

from dev_ui.server import create_app
from tone_engine.extraction import ExtractionResult
from tone_engine.ingestion.web_search import WebSearchResult
from tone_engine.pipeline import WebIngestionTrace
from tone_engine.schemas.document import DocumentChunk, ResearchDocument, RetrievedChunk
from tone_engine.schemas.enums import (
    ClaimType,
    DocumentFormat,
    EvidenceStatus,
    KnowledgeDomain,
)
from tone_engine.schemas.evidence import EvidenceClaim, EvidenceReference


def _make_fake_pipeline():
    sample_chunk = RetrievedChunk(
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
                "title": "manual",
                "content_type": "table",
            },
        ),
        semantic_score=0.6423,
        keyword_score=12.8781,
        combined_score=0.0325,
        rank=1,
    )

    state = {"vector_count": 824, "keyword_count": 824}

    class _FakeStore:
        def __init__(self, key: str):
            self._key = key

        def count(self) -> int:
            return state[self._key]

    class _FakeRetriever:
        def __init__(self):
            self.vector_store = _FakeStore("vector_count")
            self.keyword_store = _FakeStore("keyword_count")

        def search(self, query: str, top_k: int = 6, filters=None):
            return [sample_chunk][:top_k]

    class _FakeExtractor:
        def extract(self, query: str, chunks):
            return ExtractionResult(
                query=query,
                established=True,
                status=EvidenceStatus.SUPPORTED,
                summary="Cali Rectifire is based on MESA/Boogie Dual Rectifier.",
                model="fake-model",
                claims=[
                    EvidenceClaim(
                        domain=KnowledgeDomain.GEAR,
                        claim_type=ClaimType.GEAR_SPECIFICATION,
                        subject="Cali Rectifire",
                        attribute="based_on",
                        value="MESA/Boogie Dual Rectifier",
                        references=[
                            EvidenceReference(
                                document_id="doc-manual",
                                chunk_id="chunk-cali-30",
                                evidence_text="| Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier® |",
                            )
                        ],
                        status=EvidenceStatus.SUPPORTED,
                        context={
                            "page_number": 30,
                            "table_id": "p30-t2",
                            "source_uri": "data/documents/manual.pdf",
                        },
                    )
                ],
            )

    def fake_search(query: str, max_results: int = 5):
        return [
            WebSearchResult(
                title="Web Result",
                url="https://example.com/rig",
                snippet="Rig snippet",
                domain="example.com",
            )
        ]

    def fake_load(results, max_docs: int = 2):
        return [
            ResearchDocument(
                title="Web Result",
                content="Detailed guitar rig breakdown " * 10,
                source_uri="https://example.com/rig",
                domain=KnowledgeDomain.SONG,
                document_format=DocumentFormat.WEB_PAGE,
            )
        ]

    def fake_ingest(doc: ResearchDocument):
        state["vector_count"] += 1
        state["keyword_count"] += 1
        return {"vector": 1, "keyword": 1}

    def fake_research_with_trace(
        query: str = "",
        song: str = "",
        artist: str = "",
        target_gear: str = "",
        mode: str = "manual",
        use_web: bool = False,
        max_web_results: int = 5,
        max_web_docs: int = 3,
        use_youtube: bool = False,
        max_youtube_docs: int = 2,
        top_k: int = 6,
    ):
        trace = WebIngestionTrace(
            queries_run=[f"{artist} {song} guitar rig rundown original amp gear".strip()] if use_web else [],
            urls_found=["https://example.com/rig"] if use_web else [],
            urls_loaded=["https://example.com/rig"] if use_web else [],
            urls_skipped=[],
            chunks_ingested=1 if use_web else 0,
            youtube_videos_found=[],
            youtube_docs_loaded=[],
            description_links=[],
        )
        if use_web:
            state["vector_count"] += 1
            state["keyword_count"] += 1
        effective_q = query or f"{artist} {song}".strip()
        chunks = [sample_chunk][:top_k]
        extraction = _FakeExtractor().extract(effective_q, chunks)
        return {
            "extraction": extraction,
            "chunks": chunks,
            "trace": trace,
        }

    return SimpleNamespace(
        retriever=_FakeRetriever(),
        extractor=_FakeExtractor(),
        search_fn=fake_search,
        load_fn=fake_load,
        ingest_document=fake_ingest,
        research_with_trace=fake_research_with_trace,
    )


def test_dev_ui_static_and_stats_endpoints():
    app = create_app(pipeline=_make_fake_pipeline())
    with TestClient(app) as client:
        res_index = client.get("/")
        assert res_index.status_code == 200
        assert "AmpCraft-Tone" in res_index.text

        assert client.get("/style.css").status_code == 200
        assert client.get("/app.js").status_code == 200

        res_stats = client.get("/api/stats")
        assert res_stats.status_code == 200
        assert res_stats.json() == {"vector_count": 824, "keyword_count": 824}


def test_dev_ui_retrieve_and_research_endpoints():
    app = create_app(pipeline=_make_fake_pipeline())
    with TestClient(app) as client:
        res_ret = client.post(
            "/api/retrieve",
            json={"query": "What is Cali Rectifire based on?", "top_k": 3},
        )
        assert res_ret.status_code == 200
        data_ret = res_ret.json()
        assert data_ret["query"] == "What is Cali Rectifire based on?"
        assert len(data_ret["chunks"]) == 1
        ch = data_ret["chunks"][0]
        assert ch["chunk_id"] == "chunk-cali-30"
        assert ch["page_number"] == 30
        assert ch["table_id"] == "p30-t2"
        assert ch["source_uri"] == "data/documents/manual.pdf"
        assert ch["title"] == "manual"
        assert "combined_score" in ch and "semantic_score" in ch and "keyword_score" in ch

        res_res = client.post(
            "/api/research",
            json={
                "query": "What is Cali Rectifire based on?",
                "use_web": True,
                "top_k": 6,
                "max_web_docs": 2,
            },
        )
        assert res_res.status_code == 200
        data_res = res_res.json()
        assert data_res["web_docs_ingested"] == 1
        assert data_res["stats"] == {"vector_count": 825, "keyword_count": 825}
        assert data_res["extraction"]["established"] is True
        assert data_res["extraction"]["status"] == "supported"
        assert len(data_res["extraction"]["claims"]) == 1
        assert len(data_res["chunks"]) == 1

        res_song = client.post(
            "/api/research",
            json={
                "mode": "song",
                "song": "Hotel California",
                "artist": "Eagles",
                "target_gear": "ToneLib GFX",
                "use_web": True,
                "top_k": 6,
                "max_web_docs": 3,
            },
        )
        assert res_song.status_code == 200
        data_song = res_song.json()
        assert data_song["trace"]["queries_run"] == [
            "Eagles Hotel California guitar rig rundown original amp gear"
        ]
        assert data_song["trace"]["urls_loaded"] == ["https://example.com/rig"]
        assert data_song["trace"]["chunks_ingested"] == 1
        assert data_song["web_docs_ingested"] == 1


def test_dev_ui_research_endpoint_with_use_youtube():
    """Test that /api/research passes use_youtube and max_youtube_docs through to pipeline."""
    app = create_app(pipeline=_make_fake_pipeline())
    with TestClient(app) as client:
        res_song_yt = client.post(
            "/api/research",
            json={
                "mode": "song",
                "song": "Hotel California",
                "artist": "Eagles",
                "target_gear": "ToneLib GFX",
                "use_web": False,
                "use_youtube": True,
                "max_youtube_docs": 2,
                "top_k": 6,
            },
        )
        assert res_song_yt.status_code == 200
        data_song_yt = res_song_yt.json()
        # Should have youtube_docs_ingested in response
        assert "youtube_docs_ingested" in data_song_yt
        # Should have youtube_videos_found in trace
        assert "youtube_videos_found" in data_song_yt["trace"]
        assert "youtube_docs_loaded" in data_song_yt["trace"]
        assert "description_links" in data_song_yt["trace"]
