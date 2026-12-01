import math
from pathlib import Path

from tone_engine.retrieval import VectorStore
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk


class FakeEmbedder:
    """Deterministic lightweight embedder for unit tests (no model loading)."""

    @staticmethod
    def _encode_one(text: str) -> list[float]:
        lowered = text.lower()
        vec = [
            1.0 if ("cali" in lowered or "rectifier" in lowered or "rectifire" in lowered) else 0.1,
            1.0 if ("brit" in lowered or "marshall" in lowered) else 0.1,
            1.0 if "looper" in lowered else 0.1,
            1.0 if "amp" in lowered else 0.1,
        ]
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        return self._encode_one(query.strip())


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="chunk-1",
            document_id="doc-manual",
            text="| Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier |",
            chunk_index=0,
            page_number=42,
            section_title="Amp Models",
            metadata={
                "title": "manual",
                "source_uri": "data/documents/manual.pdf",
                "domain": "gear",
                "source_type": "official_manual",
                "content_type": "table",
                "table_id": "tbl_42_1",
                "eligible_for_indexing": True,
            },
        ),
        DocumentChunk(
            chunk_id="chunk-2",
            document_id="doc-manual",
            text="| Brit 2204 | Guitar | Marshall JCM-800, 50W, 2204 |",
            chunk_index=1,
            page_number=42,
            section_title="Amp Models",
            metadata={
                "content_type": "table",
                "table_id": "tbl_42_1",
                "eligible_for_indexing": True,
            },
        ),
        DocumentChunk(
            chunk_id="chunk-3",
            document_id="doc-manual",
            text="Adjusts looper playback level so your live guitar can be louder.",
            chunk_index=2,
            page_number=55,
            section_title="Looper",
            metadata={
                "content_type": "prose",
            },
        ),
        DocumentChunk(
            chunk_id="chunk-4",
            document_id="doc-manual",
            text="Corrupted OCR noise that should not be indexed.",
            chunk_index=3,
            page_number=99,
            metadata={
                "content_type": "prose",
                "eligible_for_indexing": False,
            },
        ),
    ]


def test_add_chunks_filters_ineligible(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "vs", embedder=FakeEmbedder())
    added = store.add_chunks(_sample_chunks())

    assert added == 3
    assert store.count() == 3


def test_add_chunks_returns_zero_when_none_eligible(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "vs", embedder=FakeEmbedder())
    ineligible = [
        DocumentChunk(
            chunk_id="bad-1",
            document_id="doc-1",
            text="Bad text",
            chunk_index=0,
            metadata={"eligible_for_indexing": False},
        )
    ]
    assert store.add_chunks(ineligible) == 0
    assert store.count() == 0


def test_upsert_idempotency(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "vs", embedder=FakeEmbedder())
    chunks = _sample_chunks()[:3]

    assert store.add_chunks(chunks) == 3
    assert store.count() == 3

    updated_chunk = chunks[0].model_copy(
        update={"text": "| Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier Updated |"}
    )
    assert store.add_chunks([updated_chunk]) == 1
    assert store.count() == 3

    results = store.search("What is Cali Rectifire based on?", top_k=1)
    assert len(results) == 1
    assert "Updated" in results[0].chunk.text


def test_search_ranking_and_metadata_preservation(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "vs", embedder=FakeEmbedder())
    assert store.search("What is Cali Rectifire based on?") == []

    store.add_chunks(_sample_chunks())
    results = store.search("What is Cali Rectifire based on?", top_k=3)

    assert len(results) == 3
    assert all(isinstance(r, RetrievedChunk) for r in results)
    assert [r.rank for r in results] == [1, 2, 3]

    top = results[0]
    assert top.chunk.chunk_id == "chunk-1"
    assert top.chunk.document_id == "doc-manual"
    assert top.chunk.page_number == 42
    assert top.chunk.section_title == "Amp Models"
    assert top.chunk.metadata.get("table_id") == "tbl_42_1"
    assert top.semantic_score is not None
    assert top.combined_score == top.semantic_score
    assert top.semantic_score > results[1].semantic_score


def test_search_with_metadata_filter(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "vs", embedder=FakeEmbedder())
    store.add_chunks(_sample_chunks())

    results = store.search(
        "guitar",
        top_k=5,
        filters={"content_type": "table"},
    )

    assert len(results) == 2
    assert all(r.chunk.metadata.get("content_type") == "table" for r in results)


def test_persistence_across_reopen_and_clear(tmp_path: Path):
    persist_dir = tmp_path / "vs"
    store1 = VectorStore(persist_dir=persist_dir, embedder=FakeEmbedder())
    store1.add_chunks(_sample_chunks())
    assert store1.count() == 3

    store2 = VectorStore(persist_dir=persist_dir, embedder=FakeEmbedder())
    assert store2.count() == 3

    results = store2.search("Cali Rectifire", top_k=1)
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "chunk-1"

    store2.clear()
    assert store2.count() == 0
