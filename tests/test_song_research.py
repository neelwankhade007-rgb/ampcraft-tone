import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tone_engine.extraction import EvidenceExtractor
from tone_engine.ingestion.query_planner import build_song_queries, build_youtube_queries
from tone_engine.ingestion.web_search import WebSearchResult
from tone_engine.ingestion.youtube_loader import YouTubeVideoResult, search_and_load_youtube
from tone_engine.pipeline import ResearchPipeline, WebIngestionTrace
from tone_engine.retrieval import HybridRetriever, KeywordStore, VectorStore
from tone_engine.schemas.document import ResearchDocument
from tone_engine.schemas.enums import DocumentFormat, KnowledgeDomain, SourceType


class _FakeEmbedder:
    @staticmethod
    def _encode_one(text: str) -> list[float]:
        lowered = text.lower()
        vec = [
            1.0 if ("hotel" in lowered or "california" in lowered or "eagles" in lowered) else 0.1,
            1.0 if ("amp" in lowered or "guitar" in lowered) else 0.1,
            1.0 if "tonelib" in lowered else 0.1,
            1.0 if "stomp" in lowered else 0.1,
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
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        content = self._handler(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def test_build_song_queries_variants():
    assert build_song_queries("  Hotel   California ", " Eagles ", " ToneLib   GFX ") == [
        "Eagles Hotel California guitar rig rundown original amp gear",
        "Eagles Hotel California guitar tone amp settings",
        "Eagles Hotel California ToneLib GFX preset settings",
    ]

    assert build_song_queries("Faint", artist="", target_gear="") == [
        "Faint guitar rig rundown original amp gear",
        "Faint guitar tone amp settings",
    ]

    with pytest.raises(ValueError, match="Song name must not be empty"):
        build_song_queries("   ")


def test_song_mode_scopes_retrieval_to_web_pages_and_records_trace(tmp_path: Path):
    retriever = HybridRetriever(
        vector_store=VectorStore(persist_dir=tmp_path / "vs", embedder=_FakeEmbedder()),
        keyword_store=KeywordStore(db_path=tmp_path / "kw.db"),
    )

    def groq_handler(kwargs):
        user_msg = kwargs["messages"][-1]["content"]
        chunk_id = ""
        for line in user_msg.splitlines():
            if line.startswith("chunk_id: "):
                chunk_id = line.split("chunk_id: ", 1)[1].strip()
                break
        return json.dumps(
            {
                "established": True,
                "summary": "Eagles Hotel California uses a Tweed Deluxe / Fender amp.",
                "claims": [
                    {
                        "subject": "Hotel California",
                        "attribute": "amp",
                        "value": "Fender Tweed Deluxe",
                        "chunk_id": chunk_id,
                        "evidence_text": "Hotel California guitar rig uses a Fender Tweed Deluxe amp.",
                    }
                ],
            }
        )

    def fake_search(query: str, max_results: int = 5):
        return [
            WebSearchResult(
                title="Skipped Thin Page",
                url="https://example.com/skipped",
                snippet="thin",
                domain="example.com",
            ),
            WebSearchResult(
                title="Hotel California Rig Breakdown",
                url="https://example.com/hotel-california",
                snippet="Eagles rig",
                domain="example.com",
            ),
        ]

    def fake_load(results, max_docs: int = 3):
        return [
            ResearchDocument(
                title="Hotel California Rig Breakdown",
                content="Eagles Hotel California guitar rig uses a Fender Tweed Deluxe amp and ToneLib GFX preset.",
                source_uri="https://example.com/hotel-california",
                domain=KnowledgeDomain.SONG,
                source_type=SourceType.RIG_RUNDOWN,
                document_format=DocumentFormat.WEB_PAGE,
            )
        ]

    pipeline = ResearchPipeline(
        retriever=retriever,
        extractor=EvidenceExtractor(groq_client=_FakeGroqClient(groq_handler)),
        search_fn=fake_search,
        load_fn=fake_load,
    )

    # Index a local PDF manual chunk that also mentions "Hotel California guitar amp settings"
    local_manual = ResearchDocument(
        title="HX Stomp Manual",
        content="Hotel California guitar amp settings example in local HX Stomp manual.",
        source_uri="data/documents/manual.pdf",
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
        document_format=DocumentFormat.PDF,
    )
    pipeline.ingest_document(local_manual)

    result = pipeline.research_with_trace(
        song="Hotel California",
        artist="Eagles",
        target_gear="ToneLib GFX",
        mode="song",
        use_web=True,
        max_web_docs=3,
        top_k=6,
    )

    chunks = result["chunks"]
    assert len(chunks) == 1
    assert chunks[0].chunk.metadata.get("document_format") == "web_page"
    assert chunks[0].chunk.metadata.get("source_uri") == "https://example.com/hotel-california"

    trace = result["trace"]
    assert isinstance(trace, WebIngestionTrace)
    assert len(trace.queries_run) == 3
    assert trace.urls_found == [
        "https://example.com/skipped",
        "https://example.com/hotel-california",
    ]
    assert trace.urls_loaded == ["https://example.com/hotel-california"]
    assert trace.urls_skipped == [
        {"url": "https://example.com/skipped", "reason": "fetch_failed_or_thin_content"}
    ]
    assert trace.chunks_ingested == 1
    assert result["extraction"].established is True


def test_build_youtube_queries_variants():
    assert build_youtube_queries("  Hotel   California ", " Eagles ", " ToneLib   GFX ") == [
        "Eagles Hotel California guitar tone",
        "Eagles Hotel California rig rundown",
        "Eagles Hotel California ToneLib GFX preset tone",
    ]

    assert build_youtube_queries("Faint", artist="", target_gear="") == [
        "Faint guitar tone",
        "Faint rig rundown",
    ]

    with pytest.raises(ValueError, match="Song name must not be empty"):
        build_youtube_queries("   ")


def test_multi_format_filter_returns_web_page_and_youtube_transcript_excludes_pdf(tmp_path: Path):
    """Test that multi-value document_format filter returns both web_page and youtube_transcript chunks but not pdf."""
    retriever = HybridRetriever(
        vector_store=VectorStore(persist_dir=tmp_path / "vs", embedder=_FakeEmbedder()),
        keyword_store=KeywordStore(db_path=tmp_path / "kw.db"),
    )

    # Index chunks of different formats
    web_doc = ResearchDocument(
        title="Web Page",
        content="Web page about Hotel California guitar tone.",
        source_uri="https://example.com/web",
        domain=KnowledgeDomain.SONG,
        document_format=DocumentFormat.WEB_PAGE,
    )
    yt_doc = ResearchDocument(
        title="YouTube Transcript",
        content="YouTube transcript about Hotel California rig rundown.",
        source_uri="https://youtube.com/watch?v=abc123",
        domain=KnowledgeDomain.SONG,
        document_format=DocumentFormat.YOUTUBE_TRANSCRIPT,
    )
    pdf_doc = ResearchDocument(
        title="PDF Manual",
        content="PDF manual about Hotel California amp settings.",
        source_uri="data/documents/manual.pdf",
        domain=KnowledgeDomain.GEAR,
        document_format=DocumentFormat.PDF,
    )

    pipeline = ResearchPipeline(retriever=retriever)
    pipeline.ingest_document(web_doc)
    pipeline.ingest_document(yt_doc)
    pipeline.ingest_document(pdf_doc)

    # Search with multi-format filter
    chunks = retriever.search(
        "Hotel California",
        top_k=10,
        filters={"document_format": ["web_page", "youtube_transcript"]},
    )

    # Should only return web_page and youtube_transcript chunks
    assert len(chunks) == 2
    formats = {c.chunk.metadata.get("document_format") for c in chunks}
    assert formats == {"web_page", "youtube_transcript"}

    # Search with single format (backward compatibility)
    chunks_web = retriever.search(
        "Hotel California",
        top_k=10,
        filters={"document_format": "web_page"},
    )
    assert len(chunks_web) == 1
    assert chunks_web[0].chunk.metadata.get("document_format") == "web_page"


def test_research_with_trace_use_youtube_ingests_youtube_docs_and_surfaces_description_links(tmp_path: Path):
    """Test that research_with_trace with use_youtube=True ingests YouTube docs and surfaces description_links."""
    retriever = HybridRetriever(
        vector_store=VectorStore(persist_dir=tmp_path / "vs", embedder=_FakeEmbedder()),
        keyword_store=KeywordStore(db_path=tmp_path / "kw.db"),
    )

    class _FakeGroqClient:
        def __init__(self, handler):
            self._handler = handler
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            content = self._handler(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    def groq_handler(kwargs):
        user_msg = kwargs["messages"][-1]["content"]
        chunk_id = ""
        for line in user_msg.splitlines():
            if line.startswith("chunk_id: "):
                chunk_id = line.split("chunk_id: ", 1)[1].strip()
                break
        return json.dumps(
            {
                "established": True,
                "summary": "Hotel California uses a Fender Tweed Deluxe amp.",
                "claims": [
                    {
                        "subject": "Hotel California",
                        "attribute": "amp",
                        "value": "Fender Tweed Deluxe",
                        "chunk_id": chunk_id,
                        "evidence_text": "Hotel California guitar rig uses a Fender Tweed Deluxe amp.",
                    }
                ],
            }
        )

    # Create mock YouTube video and transcript document
    mock_yt_video = YouTubeVideoResult(
        video_id="abc123",
        title="Hotel California Rig Rundown",
        url="https://www.youtube.com/watch?v=abc123",
        channel="Tone Channel",
        description="Preset here: https://tonelib.net/forum/preset/123",
        description_links=["https://tonelib.net/forum/preset/123"],
    )

    mock_yt_doc = ResearchDocument(
        title=mock_yt_video.title,
        content="Hotel California guitar rig uses a Fender Tweed Deluxe amp and ToneLib GFX preset.",
        source_uri=mock_yt_video.url,
        domain=KnowledgeDomain.SONG,
        source_type=SourceType.UNKNOWN,
        document_format=DocumentFormat.YOUTUBE_TRANSCRIPT,
        author=mock_yt_video.channel,
        metadata={
            "video_id": mock_yt_video.video_id,
            "channel": mock_yt_video.channel,
            "description_links": mock_yt_video.description_links,
        },
    )

    def fake_youtube_fn(query: str, max_results: int = 3, max_docs: int = 2, **kwargs):
        # Return (docs, videos, skipped) tuple as expected by pipeline
        return [mock_yt_doc], [mock_yt_video], []

    pipeline = ResearchPipeline(
        retriever=retriever,
        extractor=EvidenceExtractor(groq_client=_FakeGroqClient(groq_handler)),
        youtube_fn=fake_youtube_fn,
    )

    result = pipeline.research_with_trace(
        song="Hotel California",
        artist="Eagles",
        target_gear="ToneLib GFX",
        mode="song",
        use_web=False,
        use_youtube=True,
        max_youtube_docs=2,
        top_k=6,
    )

    trace = result["trace"]
    assert isinstance(trace, WebIngestionTrace)
    assert trace.youtube_videos_found
    assert len(trace.youtube_videos_found) == 1
    assert trace.youtube_videos_found[0]["video_id"] == "abc123"
    # youtube_docs_loaded may have duplicates due to multiple queries, check it contains the expected URL
    assert "https://www.youtube.com/watch?v=abc123" in trace.youtube_docs_loaded
    assert trace.description_links == ["https://tonelib.net/forum/preset/123"]

    # Verify chunks include youtube_transcript format
    chunks = result["chunks"]
    formats = {c.chunk.metadata.get("document_format") for c in chunks}
    assert "youtube_transcript" in formats


def test_youtube_videos_deduplicated_across_queries_and_capped(tmp_path: Path):
    retriever = HybridRetriever(
        vector_store=VectorStore(persist_dir=tmp_path / "vs", embedder=_FakeEmbedder()),
        keyword_store=KeywordStore(db_path=tmp_path / "kw.db"),
    )

    class _FakeGroqClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps({"established": False, "summary": "OK", "claims": []})
                        )
                    )
                ]
            )

    def _make_yt(vid_id: str):
        vid = YouTubeVideoResult(
            video_id=vid_id,
            title=f"Video {vid_id}",
            url=f"https://www.youtube.com/watch?v={vid_id}",
            channel="Ch",
            description="",
            description_links=[],
        )
        doc = ResearchDocument(
            title=vid.title,
            content=f"Hotel California guitar tone transcript for {vid_id}.",
            source_uri=vid.url,
            domain=KnowledgeDomain.SONG,
            document_format=DocumentFormat.YOUTUBE_TRANSCRIPT,
            metadata={"video_id": vid_id},
        )
        return doc, vid

    doc1, vid1 = _make_yt("dup1")
    doc2, vid2 = _make_yt("vid2")
    doc3, vid3 = _make_yt("vid3")

    call_count = 0

    def fake_youtube_fn(query: str, max_results: int = 3, max_docs: int = 2, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return [doc1], [vid1], []
        return [doc1, doc2, doc3], [vid1, vid2, vid3], []

    pipeline = ResearchPipeline(
        retriever=retriever,
        extractor=EvidenceExtractor(groq_client=_FakeGroqClient()),
        youtube_fn=fake_youtube_fn,
    )

    result = pipeline.research_with_trace(
        song="Hotel California",
        artist="Eagles",
        target_gear="ToneLib GFX",
        mode="song",
        use_web=False,
        use_youtube=True,
        max_youtube_docs=2,
        top_k=6,
    )

    trace = result["trace"]
    assert trace.youtube_docs_loaded == [
        "https://www.youtube.com/watch?v=dup1",
        "https://www.youtube.com/watch?v=vid2",
    ]
    assert [v["video_id"] for v in trace.youtube_videos_found] == ["dup1", "vid2", "vid3"]


def test_youtube_chunks_surface_in_top_k_when_web_chunks_outrank(tmp_path: Path):
    retriever = HybridRetriever(
        vector_store=VectorStore(persist_dir=tmp_path / "vs", embedder=_FakeEmbedder()),
        keyword_store=KeywordStore(db_path=tmp_path / "kw.db"),
    )

    class _FakeGroqClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps({"established": False, "summary": "OK", "claims": []})
                        )
                    )
                ]
            )

    pipeline = ResearchPipeline(
        retriever=retriever,
        extractor=EvidenceExtractor(groq_client=_FakeGroqClient()),
        youtube_fn=lambda q, max_results=3, max_docs=2, **kw: ([], [], []),
    )

    # Index 5 high-scoring web_page chunks that match all query keywords
    for i in range(5):
        pipeline.ingest_document(
            ResearchDocument(
                title=f"Web Rig {i}",
                content=(
                    f"Eagles Hotel California ToneLib GFX guitar rig amp settings guide {i}. "
                    "Eagles Hotel California ToneLib GFX guitar rig amp settings."
                ),
                source_uri=f"https://example.com/rig-{i}",
                domain=KnowledgeDomain.SONG,
                document_format=DocumentFormat.WEB_PAGE,
            )
        )

    # Index 1 youtube_transcript chunk with weaker keyword overlap
    pipeline.ingest_document(
        ResearchDocument(
            title="YT Rig",
            content="Acoustic intro and solo breakdown for this classic track.",
            source_uri="https://www.youtube.com/watch?v=yt999",
            domain=KnowledgeDomain.SONG,
            document_format=DocumentFormat.YOUTUBE_TRANSCRIPT,
        )
    )

    result = pipeline.research_with_trace(
        song="Hotel California",
        artist="Eagles",
        target_gear="ToneLib GFX",
        mode="song",
        use_web=False,
        use_youtube=True,
        top_k=4,
    )

    chunks = result["chunks"]
    assert len(chunks) == 4
    assert [c.rank for c in chunks] == [1, 2, 3, 4]
    formats = [c.chunk.metadata.get("document_format") for c in chunks]
    assert "youtube_transcript" in formats
    assert "web_page" in formats
