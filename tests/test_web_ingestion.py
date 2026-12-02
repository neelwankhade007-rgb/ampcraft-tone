from pathlib import Path
from types import SimpleNamespace

import pytest

from tone_engine.ingestion.chunker import chunk_document
from tone_engine.ingestion.web_loader import load_web_page, load_web_search_results
from tone_engine.ingestion.web_search import WebSearchResult, search_web
from tone_engine.retrieval import HybridRetriever, KeywordStore, VectorStore
from tone_engine.schemas.document import ResearchDocument
from tone_engine.schemas.enums import DocumentFormat, KnowledgeDomain, SourceType


class _FakeDDGS:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def text(self, query: str, max_results: int = 10) -> list[dict]:
        return self._rows[:max_results]


def test_search_web_deduplicates_filters_blocked_and_limits():
    fake_ddgs = _FakeDDGS(
        [
            {
                "title": "YouTube Rig Video",
                "href": "https://www.youtube.com/watch?v=123",
                "body": "Video link",
            },
            {
                "title": "Equipboard Rig",
                "href": "https://equipboard.com/pros/brad-delson#amps",
                "body": "Mesa Boogie Dual Rectifier",
            },
            {
                "title": "Equipboard Rig Duplicate",
                "href": "https://equipboard.com/pros/brad-delson#cabs",
                "body": "Duplicate fragment",
            },
            {
                "title": "Guitar World Rig",
                "href": "https://www.guitarworld.com/features/linkin-park-rig",
                "body": "Marshall and Mesa amps",
            },
            {
                "title": "Extra Result",
                "href": "https://example.com/extra",
                "body": "Should be truncated by max_results=2",
            },
        ]
    )

    results = search_web("Linkin Park guitar rig", max_results=2, ddgs_client=fake_ddgs)

    assert len(results) == 2
    assert results[0].url == "https://equipboard.com/pros/brad-delson"
    assert results[0].domain == "equipboard.com"
    assert results[1].url == "https://guitarworld.com/features/linkin-park-rig" or (
        results[1].url == "https://www.guitarworld.com/features/linkin-park-rig"
    )
    assert results[1].domain == "guitarworld.com"


def test_search_web_raises_on_empty_query():
    with pytest.raises(ValueError, match="must not be empty"):
        search_web("   ", ddgs_client=_FakeDDGS([]))


def test_load_web_page_returns_research_document():
    long_text = (
        "Brad Delson used a Mesa Boogie Dual Rectifier and Marshall JCM800 "
        "for Linkin Park's Faint, layered with a PRS Custom 24 in drop C#."
    )
    fake_doc = SimpleNamespace(
        text=long_text,
        title="Linkin Park Faint Rig",
        author="Tone Editor",
        date="2024-01-15",
        sitename="GuitarWorld",
    )

    doc = load_web_page(
        "https://www.guitarworld.com/linkin-park-faint",
        domain=KnowledgeDomain.SONG,
        source_type=SourceType.RIG_RUNDOWN,
        fetcher=lambda url: "<html><body>content</body></html>",
        extractor=lambda html, url: fake_doc,
    )

    assert isinstance(doc, ResearchDocument)
    assert doc.title == "Linkin Park Faint Rig"
    assert doc.source_uri == "https://www.guitarworld.com/linkin-park-faint"
    assert doc.domain == KnowledgeDomain.SONG
    assert doc.source_type == SourceType.RIG_RUNDOWN
    assert doc.document_format == DocumentFormat.WEB_PAGE
    assert doc.metadata["web_domain"] == "guitarworld.com"
    assert doc.metadata["author"] == "Tone Editor"
    assert doc.metadata["sitename"] == "GuitarWorld"


def test_load_web_page_returns_none_on_failed_fetch_or_thin_content():
    assert (
        load_web_page(
            "https://example.com/fail",
            fetcher=lambda url: None,
        )
        is None
    )

    assert (
        load_web_page(
            "https://example.com/thin",
            fetcher=lambda url: "<html><body>short</body></html>",
            extractor=lambda html, url: {"text": "Too short.", "title": "Thin"},
        )
        is None
    )


def test_load_web_search_results_skips_failures_and_caps_max_docs():
    results = [
        WebSearchResult(title="Fail", url="https://a.com", snippet="s", domain="a.com"),
        WebSearchResult(title="Good 1", url="https://b.com", snippet="s", domain="b.com"),
        WebSearchResult(title="Crash", url="https://c.com", snippet="s", domain="c.com"),
        WebSearchResult(title="Good 2", url="https://d.com", snippet="s", domain="d.com"),
        WebSearchResult(title="Good 3", url="https://e.com", snippet="s", domain="e.com"),
    ]

    def fake_loader(url: str) -> ResearchDocument | None:
        if url == "https://a.com":
            return None
        if url == "https://c.com":
            raise RuntimeError("network timeout")
        return ResearchDocument(
            title=url,
            content="Detailed guitar rig breakdown " * 10,
            source_uri=url,
            domain=KnowledgeDomain.SONG,
            document_format=DocumentFormat.WEB_PAGE,
        )

    docs = load_web_search_results(results, max_docs=2, loader=fake_loader)
    assert len(docs) == 2
    assert [d.source_uri for d in docs] == ["https://b.com", "https://d.com"]


def test_web_document_chunks_deterministically_and_indexes_into_hybrid_retriever(tmp_path: Path):
    class _FakeEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    text = (
        "Brad Delson's Faint guitar tone relies on a Mesa Boogie Dual Rectifier "
        "pushed into a Marshall 4x12 cabinet with Vintage 30 speakers. " * 3
    )
    doc = load_web_page(
        "https://equipboard.com/faint-rig",
        fetcher=lambda url: "<html>ok</html>",
        extractor=lambda html, url: {"text": text, "title": "Faint Rig"},
    )
    assert doc is not None

    chunks1 = chunk_document(doc)
    chunks2 = chunk_document(doc)
    assert [c.chunk_id for c in chunks1] == [c.chunk_id for c in chunks2]

    retriever = HybridRetriever(
        vector_store=VectorStore(persist_dir=tmp_path / "vs", embedder=_FakeEmbedder()),
        keyword_store=KeywordStore(db_path=tmp_path / "kw.db"),
    )
    counts = retriever.add_chunks(chunks1)
    assert counts["vector"] == len(chunks1)
    assert counts["keyword"] == len(chunks1)

    hits = retriever.search("Dual Rectifier", top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == chunks1[0].chunk_id


def test_search_web_catches_ddgs_exception_and_returns_empty():
    from ddgs.exceptions import DDGSException

    class _FailingDDGS:
        def text(self, query: str, max_results: int = 10) -> list[dict]:
            raise DDGSException("network error")

    results = search_web("Linkin Park Faint", ddgs_client=_FailingDDGS())
    assert results == []


def test_search_web_rotates_backends_on_ddgs_exception(monkeypatch):
    from ddgs.exceptions import DDGSException

    attempted_backends: list[str] = []

    class _RotatingDDGS:
        def __init__(self, timeout: int = 15):
            self.timeout = timeout

        def text(self, query: str, max_results: int = 10, backend: str = "auto") -> list[dict]:
            attempted_backends.append(backend)
            if backend == "yandex":
                raise DDGSException("yandex timeout")
            return [
                {
                    "title": "Faint Rig",
                    "href": "https://equipboard.com/faint",
                    "body": "Dual Rectifier",
                }
            ]

    monkeypatch.setattr("ddgs.DDGS", _RotatingDDGS)

    results = search_web(
        "Linkin Park Faint",
        max_results=3,
        backends=("yandex", "duckduckgo"),
    )

    assert attempted_backends == ["yandex", "duckduckgo"]
    assert len(results) == 1
    assert results[0].domain == "equipboard.com"
