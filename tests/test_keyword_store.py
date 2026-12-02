from pathlib import Path

import pytest

from tone_engine.retrieval import KeywordStore
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="kw-1",
            document_id="doc-manual",
            text="| Brit 2203 | Guitar | Marshall JCM-800 2203 |",
            chunk_index=0,
            page_number=31,
            section_title="Amp Models",
            metadata={
                "title": "manual",
                "domain": "gear",
                "source_type": "official_manual",
                "content_type": "table",
                "table_id": "p31-t1",
                "eligible_for_indexing": True,
            },
        ),
        DocumentChunk(
            chunk_id="kw-2",
            document_id="doc-manual",
            text="| Brit 2204 | Guitar | Marshall JCM-800, 50W, 2204 |",
            chunk_index=1,
            page_number=31,
            section_title="Amp Models",
            metadata={
                "title": "manual",
                "domain": "gear",
                "source_type": "official_manual",
                "content_type": "table",
                "table_id": "p31-t1",
                "eligible_for_indexing": True,
            },
        ),
        DocumentChunk(
            chunk_id="kw-3",
            document_id="doc-manual",
            text="| Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier |",
            chunk_index=2,
            page_number=30,
            section_title="Amp Models",
            metadata={
                "title": "manual",
                "domain": "gear",
                "source_type": "official_manual",
                "content_type": "table",
                "table_id": "p30-t2",
            },
        ),
        DocumentChunk(
            chunk_id="kw-4",
            document_id="doc-manual",
            text="Adjusts looper playback level so your live guitar can be louder.",
            chunk_index=3,
            page_number=55,
            section_title="Looper",
            metadata={
                "title": "manual",
                "content_type": "prose",
            },
        ),
        DocumentChunk(
            chunk_id="kw-5",
            document_id="doc-manual",
            text="Corrupted OCR noise that should not be indexed.",
            chunk_index=4,
            page_number=99,
            metadata={
                "content_type": "prose",
                "eligible_for_indexing": False,
            },
        ),
    ]


def test_add_chunks_filters_ineligible(tmp_path: Path):
    store = KeywordStore(db_path=tmp_path / "test_keyword.db")
    added = store.add_chunks(_sample_chunks())

    assert added == 4
    assert store.count() == 4


def test_upsert_idempotency(tmp_path: Path):
    store = KeywordStore(db_path=tmp_path / "test_keyword.db")
    chunks = _sample_chunks()[:3]

    assert store.add_chunks(chunks) == 3
    assert store.count() == 3

    updated = chunks[0].model_copy(
        update={"text": "| Brit 2203 | Guitar | Marshall JCM-800 2203 Updated |"}
    )
    assert store.add_chunks([updated]) == 1
    assert store.count() == 3

    results = store.search("Brit 2203", top_k=1)
    assert len(results) == 1
    assert "Updated" in results[0].chunk.text


def test_exact_model_lookup_ranking(tmp_path: Path):
    store = KeywordStore(db_path=tmp_path / "test_keyword.db")
    store.add_chunks(_sample_chunks())

    res_2203 = store.search("Brit 2203", top_k=3)
    assert len(res_2203) >= 1
    assert isinstance(res_2203[0], RetrievedChunk)
    assert res_2203[0].chunk.chunk_id == "kw-1"
    assert res_2203[0].rank == 1
    assert res_2203[0].keyword_score is not None and res_2203[0].keyword_score > 0
    assert res_2203[0].combined_score == res_2203[0].keyword_score

    res_2204 = store.search("Brit 2204", top_k=3)
    assert res_2204[0].chunk.chunk_id == "kw-2"

    res_cali = store.search("Cali Rectifire", top_k=3)
    assert res_cali[0].chunk.chunk_id == "kw-3"


def test_punctuation_heavy_query_does_not_crash(tmp_path: Path):
    store = KeywordStore(db_path=tmp_path / "test_keyword.db")
    store.add_chunks(_sample_chunks())

    results = store.search("What is JCM-800 (50W)?", top_k=3)
    assert len(results) >= 1
    assert results[0].chunk.chunk_id == "kw-2"
    assert store.search("??? --- !!!", top_k=3) == []


def test_metadata_filtering_and_invalid_filter_key(tmp_path: Path):
    store = KeywordStore(db_path=tmp_path / "test_keyword.db")
    store.add_chunks(_sample_chunks())

    results = store.search("guitar", top_k=5, filters={"content_type": "table"})
    assert len(results) == 3
    assert all(r.chunk.metadata.get("content_type") == "table" for r in results)

    with pytest.raises(ValueError, match="Unsupported filter key"):
        store.search("guitar", filters={"unknown_col": "value"})


def test_nonexistent_model_returns_empty(tmp_path: Path):
    store = KeywordStore(db_path=tmp_path / "test_keyword.db")
    store.add_chunks(_sample_chunks())

    assert store.search("Revv Generator", top_k=5) == []


def test_persistence_across_reopen_and_clear(tmp_path: Path):
    db_path = tmp_path / "test_keyword.db"
    store1 = KeywordStore(db_path=db_path)
    store1.add_chunks(_sample_chunks())
    assert store1.count() == 4

    store2 = KeywordStore(db_path=db_path)
    assert store2.count() == 4
    results = store2.search("Cali Rectifire", top_k=1)
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "kw-3"

    store2.clear()
    assert store2.count() == 0
    assert store2.search("Cali Rectifire", top_k=1) == []
