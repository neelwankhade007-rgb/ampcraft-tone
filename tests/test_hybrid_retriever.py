import math
from pathlib import Path

from tone_engine.retrieval import HybridRetriever, KeywordStore, VectorStore
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk


class FakeEmbedder:
    """Deterministic lightweight embedder for unit tests (no model loading)."""

    @staticmethod
    def _encode_one(text: str) -> list[float]:
        lowered = text.lower()
        vec = [
            1.0 if ("cali" in lowered or "rectifier" in lowered or "rectifire" in lowered) else 0.1,
            1.0 if ("clipping" in lowered or "send/return" in lowered or "signal" in lowered) else 0.1,
            1.0 if ("marshall" in lowered or "brit" in lowered) else 0.1,
            1.0 if "guitar" in lowered else 0.1,
        ]
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        return self._encode_one(query.strip())


def _build_retriever(tmp_path: Path, rrf_k: int = 60) -> HybridRetriever:
    v_store = VectorStore(
        persist_dir=tmp_path / "vector_store",
        embedder=FakeEmbedder(),
    )
    k_store = KeywordStore(db_path=tmp_path / "keyword_store.db")
    return HybridRetriever(
        vector_store=v_store,
        keyword_store=k_store,
        rrf_k=rrf_k,
    )


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="c-both",
            document_id="doc-manual",
            text="| Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier |",
            chunk_index=0,
            page_number=30,
            section_title="Amp Models",
            metadata={
                "title": "manual",
                "content_type": "table",
                "table_id": "p30-t2",
                "eligible_for_indexing": True,
            },
        ),
        DocumentChunk(
            chunk_id="c-semantic-only",
            document_id="doc-manual",
            text="Dual Rectifier high-gain American tone description.",
            chunk_index=1,
            page_number=31,
            section_title="Amp Overview",
            metadata={
                "title": "manual",
                "content_type": "prose",
                "eligible_for_indexing": True,
            },
        ),
        DocumentChunk(
            chunk_id="c-keyword-rescue",
            document_id="doc-manual",
            text="| Brit 2204 | Guitar | Marshall JCM-800 50W 2204 ZX99-SPECIAL |",
            chunk_index=2,
            page_number=32,
            section_title="Amp Models",
            metadata={
                "title": "manual",
                "content_type": "table",
                "table_id": "p32-t1",
                "eligible_for_indexing": True,
            },
        ),
        DocumentChunk(
            chunk_id="c-ineligible",
            document_id="doc-manual",
            text="Cali Rectifire corrupted OCR noise.",
            chunk_index=3,
            page_number=99,
            metadata={
                "content_type": "prose",
                "eligible_for_indexing": False,
            },
        ),
    ]


def test_add_chunks_indexes_eligible_in_both_stores(tmp_path: Path):
    retriever = _build_retriever(tmp_path)
    counts = retriever.add_chunks(_sample_chunks())

    assert counts == {"vector": 3, "keyword": 3}
    assert retriever.vector_store.count() == 3
    assert retriever.keyword_store.count() == 3

    retriever.clear()
    assert retriever.vector_store.count() == 0
    assert retriever.keyword_store.count() == 0


def test_chunk_ranked_high_in_both_stores_outranks_single_store(tmp_path: Path):
    retriever = _build_retriever(tmp_path, rrf_k=60)
    retriever.add_chunks(_sample_chunks())

    # "Cali Rectifire" matches both semantically (cali/rectifire) and lexically (Cali Rectifire)
    results = retriever.search("Cali Rectifire", top_k=3)
    assert len(results) >= 2
    assert all(isinstance(r, RetrievedChunk) for r in results)
    assert results[0].chunk.chunk_id == "c-both"
    assert results[0].semantic_score is not None
    assert results[0].keyword_score is not None
    assert results[0].combined_score > results[1].combined_score
    assert [r.rank for r in results] == list(range(1, len(results) + 1))


def test_exact_keyword_rescues_chunk_with_low_semantic_similarity(tmp_path: Path):
    retriever = _build_retriever(tmp_path, rrf_k=60)
    retriever.add_chunks(_sample_chunks())

    # Query has no semantic keywords in FakeEmbedder, but exact token "ZX99" matches c-keyword-rescue
    results = retriever.search("ZX99", top_k=3)
    assert len(results) >= 1
    assert results[0].chunk.chunk_id == "c-keyword-rescue"
    assert results[0].keyword_score is not None and results[0].keyword_score > 0


def test_filters_propagate_to_both_stores(tmp_path: Path):
    retriever = _build_retriever(tmp_path)
    retriever.add_chunks(_sample_chunks())

    results = retriever.search(
        "Cali Rectifire",
        top_k=5,
        filters={"content_type": "prose"},
    )
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "c-semantic-only"
    assert results[0].chunk.metadata.get("content_type") == "prose"
