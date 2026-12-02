import pytest
import pymupdf
from unittest.mock import patch, MagicMock

from tone_engine.ingestion.chunker import (
    split_text,
    chunk_document,
)

from tone_engine.ingestion.text_loader import load_text
from tone_engine.ingestion.pdf_loader import load_pdf

from tone_engine.schemas.enums import (
    KnowledgeDomain,
    SourceType,
)
from tone_engine.schemas.extraction import (
    ExtractionStrategy,
    TableCandidate,
)


def test_split_text():

    text = "one two three four five six seven eight"

    chunks = split_text(
        text,
        chunk_size=4,
        overlap=2
    )

    assert chunks == [
        "one two three four",
        "three four five six",
        "five six seven eight"
    ]


def test_empty_text():

    assert split_text("   ") == []


def test_invalid_overlap():

    with pytest.raises(ValueError):

        split_text(
            "Example text",
            chunk_size=10,
            overlap=10
        )


def test_text_loader(tmp_path):

    file = tmp_path / "example.txt"

    file.write_text(
        "The amplifier has three channels.",
        encoding="utf-8"
    )

    document = load_text(
        file_path=file,
        domain=KnowledgeDomain.GEAR
    )

    assert document.title == "example"

    assert document.content == (
        "The amplifier has three channels."
    )


def test_pdf_loader(tmp_path):

    file = tmp_path / "example.pdf"

    # Generate a small test PDF
    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "The amplifier has three channels."
        )

        pdf.save(file)

    document = load_pdf(
        file_path=file,
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
    )

    assert document.metadata["page_count"] == 1

    assert "three channels" in document.content

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].page_number == 1

    assert (
        chunks[0].document_id
        == document.document_id
    )


def test_pdf_geometry_tables_are_recovered_and_indexed(tmp_path):
    file = tmp_path / "side_by_side.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=750, height=500)
        page.insert_text((40, 35), "Amplifier reference tables")

        def draw_table(x, headers, rows):
            y0, row_h, col_w = 80, 28, 100
            x1 = x + col_w * len(headers)
            y1 = y0 + row_h * (len(rows) + 1)
            for r in range(len(rows) + 2):
                y = y0 + row_h * r
                page.draw_line((x, y), (x1, y), width=0.7)
            for c in range(len(headers) + 1):
                xx = x + col_w * c
                page.draw_line((xx, y0), (xx, y1), width=0.7)
            for r, values in enumerate([headers, *rows]):
                for c, value in enumerate(values):
                    page.insert_text(
                        (x + c * col_w + 4, y0 + row_h * (r + 1) - 8),
                        value,
                        fontsize=9,
                    )

        draw_table(
            45,
            ["Model", "Category", "Based On"],
            [
                ["Model A", "Guitar", "Classic A"],
                ["Model B", "Guitar", "Classic B"],
            ],
        )
        draw_table(
            405,
            ["Model", "Category", "Based On"],
            [
                ["Model C", "Bass", "Classic C"],
                ["Model D", "Bass", "Classic D"],
            ],
        )
        page.insert_text((40, 260), "These models are grouped by instrument type.")
        pdf.save(file)

    document = load_pdf(file, domain=KnowledgeDomain.GEAR)
    chunks = chunk_document(document)
    table_chunks = [c for c in chunks if c.metadata["content_type"] == "table"]

    assert len(document.metadata["pages"][0]["tables"]) == 2
    assert "Amplifier reference tables" in document.content
    assert "These models are grouped by instrument type." in document.content
    assert "| Model | Category | Based On |" in document.content
    for value in [
        "Model A", "Classic A", "Model B", "Classic B",
        "Model C", "Classic C", "Model D", "Classic D",
    ]:
        assert value in document.content
    assert len(table_chunks) == 2
    assert all(c.metadata["eligible_for_indexing"] for c in table_chunks)
    assert all(c.metadata.get("table_id") for c in table_chunks)
    assert all(c.metadata.get("table_bbox") for c in table_chunks)
    assert {c.metadata["table_id"] for c in table_chunks} == {"p1-t1", "p1-t2"}
    assert all(c.page_number == 1 for c in table_chunks)


def test_pdf_without_tables_uses_text_fallback(tmp_path):
    file = tmp_path / "no_table.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Plain manual prose without a table.")
        pdf.save(file)

    document = load_pdf(file, domain=KnowledgeDomain.GEAR)
    chunks = chunk_document(document)

    assert document.metadata["pages"][0]["tables"] == []
    assert "Plain manual prose without a table." in document.content
    assert chunks and chunks[0].metadata["content_type"] == "text"


# ---------------------------------------------------------------------------
# Partial-consensus safeguard test
#
# When a page has a table region detected by 2+ distinct strategies that
# fails validation, load_pdf must:
#   - NOT strip the original Markdown tables from the page text
#   - leave page["tables"] == []
#   - append "{n} table region(s) could not be recovered cleanly." to
#     page["quality_issues"]
#   - set page["review_required"] = True
# ---------------------------------------------------------------------------

def _make_candidate(
    page_number: int,
    bbox: tuple,
    headers: list[str],
    rows: list[list[str]],
    strategy_name: tuple[str, str],
    quality_issues: list[str] | None = None,
) -> TableCandidate:
    c = TableCandidate(
        page_number=page_number,
        strategy=ExtractionStrategy(
            vertical=strategy_name[0],
            horizontal=strategy_name[1],
        ),
        bbox=bbox,
        headers=headers,
        rows=rows,
    )
    if quality_issues is not None:
        c.quality_issues = quality_issues
    return c


def test_partial_consensus_safeguard_preserves_text_and_flags_review(
    tmp_path, monkeypatch
):
    """
    Scenario:
    - Page has two table regions each detected by 2+ strategies.
    - Region 1 (bbox A) reaches a clean consensus across two strategies.
    - Region 2 (bbox B) has empty headers → fails validation on all strategies,
      so select_consensus_candidate returns a candidate with quality_issues.

    Expected outcome (partial-consensus safeguard):
    - Original page text (including its Markdown table rows) is preserved.
    - page["tables"] == []
    - page["review_required"] is True
    - "1 table region(s) could not be recovered cleanly." is in quality_issues.
    """

    # ----- Build a minimal real PDF with a Markdown-ish table row -----
    file = tmp_path / "partial_consensus.pdf"
    page_text_with_table = (
        "Some intro text.\n\n"
        "| Model | Category | Based On |\n"
        "| --- | --- | --- |\n"
        "| Alpha | Guitar | Classic |\n"
    )

    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(file)

    # ----- Region 1: clean consensus (2 strategies agree, no issues) -----
    region_a_bbox = (10.0, 50.0, 310.0, 150.0)
    region_a_cand_1 = _make_candidate(
        page_number=1,
        bbox=region_a_bbox,
        headers=["Model", "Category", "Based On"],
        rows=[["Alpha", "Guitar", "Classic"]],
        strategy_name=("lines", "lines"),
        quality_issues=[],
    )
    region_a_cand_2 = _make_candidate(
        page_number=1,
        bbox=region_a_bbox,
        headers=["Model", "Category", "Based On"],
        rows=[["Alpha", "Guitar", "Classic"]],
        strategy_name=("lines_strict", "lines_strict"),
        quality_issues=[],
    )

    # ----- Region 2: detected by 2 strategies but empty headers → invalid -----
    region_b_bbox = (10.0, 200.0, 310.0, 300.0)
    region_b_cand_1 = _make_candidate(
        page_number=1,
        bbox=region_b_bbox,
        headers=["", "", ""],
        rows=[["x", "y", "z"]],
        strategy_name=("text", "text"),
        quality_issues=["Empty headers at positions: [0, 1, 2]."],
    )
    region_b_cand_2 = _make_candidate(
        page_number=1,
        bbox=region_b_bbox,
        headers=["", "", ""],
        rows=[["x", "y", "z"]],
        strategy_name=("lines", "text"),
        quality_issues=["Empty headers at positions: [0, 1, 2]."],
    )

    all_candidates = [
        region_a_cand_1,
        region_a_cand_2,
        region_b_cand_1,
        region_b_cand_2,
    ]

    # ----- Mock pymupdf4llm.to_markdown to return our crafted page text -----
    mock_page_chunk = {"text": page_text_with_table}

    # ----- Patch the two collaborators used inside load_pdf -----
    with patch(
        "tone_engine.ingestion.pdf_loader.pymupdf4llm.to_markdown",
        return_value=[mock_page_chunk],
    ), patch(
        "tone_engine.ingestion.pdf_loader.extract_page_tables",
        return_value=all_candidates,
    ):
        document = load_pdf(
            file_path=file,
            domain=KnowledgeDomain.GEAR,
        )

    page = document.metadata["pages"][0]

    # 1. Original Markdown table rows must still be present
    assert "| Model | Category | Based On |" in page["text"], (
        "Original page text was stripped even though a table region "
        "could not be recovered cleanly."
    )

    # 2. Tables list must be empty (safeguard)
    assert page["tables"] == [], (
        "tables should be [] when any table region could not be recovered."
    )

    # 3. review_required must be True
    assert page["review_required"] is True, (
        "review_required must be True when unrecovered_table_regions > 0."
    )

    # 4. Quality issue message must be present
    assert any(
        "1 table region(s) could not be recovered cleanly." in issue
        for issue in page["quality_issues"]
    ), (
        f"Expected unrecovered-region message in quality_issues, "
        f"got: {page['quality_issues']}"
    )


# ---------------------------------------------------------------------------
# Deterministic chunk_id tests
# ---------------------------------------------------------------------------

def test_deterministic_chunk_ids_across_separate_document_instances():
    from tone_engine.schemas.document import ResearchDocument
    from tone_engine.schemas.enums import DocumentFormat, SourceType

    doc1 = ResearchDocument(
        title="Manual",
        content="Page one text about Cali Rectifire.",
        source_uri="data\\documents\\manual.pdf",
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
        document_format=DocumentFormat.PDF,
        metadata={
            "pages": [
                {
                    "page_number": 30,
                    "text": "| Model | Based On |\n| --- | --- |\n| Cali Rectifire | Dual Rectifier |",
                    "tables": [
                        {
                            "table_id": "p30-t2",
                            "bbox": [0, 0, 100, 100],
                            "text": "| Model | Based On |\n| --- | --- |\n| Cali Rectifire | Dual Rectifier |",
                        }
                    ],
                }
            ]
        },
    )
    doc2 = ResearchDocument(
        title="Manual",
        content="Page one text about Cali Rectifire.",
        source_uri="  data/documents/manual.pdf  ",
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
        document_format=DocumentFormat.PDF,
        metadata=doc1.metadata,
    )

    assert doc1.document_id != doc2.document_id

    chunks1 = chunk_document(doc1)
    chunks2 = chunk_document(doc2)

    assert len(chunks1) == len(chunks2) >= 1
    assert [c.chunk_id for c in chunks1] == [c.chunk_id for c in chunks2]
    assert all(len(c.chunk_id) == 32 for c in chunks1)


def test_deterministic_chunk_ids_differ_by_source_or_page():
    from tone_engine.schemas.document import ResearchDocument
    from tone_engine.schemas.enums import DocumentFormat, SourceType

    base_kwargs = dict(
        title="Manual",
        content="Same content.",
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
        document_format=DocumentFormat.TEXT,
    )

    doc_a = ResearchDocument(
        source_uri="data/a.txt",
        metadata={"pages": [{"page_number": 1, "text": "Same content."}]},
        **base_kwargs,
    )
    doc_b = ResearchDocument(
        source_uri="data/b.txt",
        metadata={"pages": [{"page_number": 1, "text": "Same content."}]},
        **base_kwargs,
    )
    doc_a_p2 = ResearchDocument(
        source_uri="data/a.txt",
        metadata={"pages": [{"page_number": 2, "text": "Same content."}]},
        **base_kwargs,
    )

    id_a = chunk_document(doc_a)[0].chunk_id
    id_b = chunk_document(doc_b)[0].chunk_id
    id_a_p2 = chunk_document(doc_a_p2)[0].chunk_id

    assert id_a != id_b
    assert id_a != id_a_p2


def test_reingesting_same_document_into_hybrid_retriever_is_idempotent(tmp_path):
    from tone_engine.retrieval import HybridRetriever, KeywordStore, VectorStore
    from tone_engine.schemas.document import ResearchDocument
    from tone_engine.schemas.enums import DocumentFormat, SourceType

    class _FakeEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    retriever = HybridRetriever(
        vector_store=VectorStore(persist_dir=tmp_path / "vs", embedder=_FakeEmbedder()),
        keyword_store=KeywordStore(db_path=tmp_path / "kw.db"),
    )

    doc1 = ResearchDocument(
        title="Manual",
        content="Cali Rectifire amp model details.",
        source_uri="data/documents/manual.pdf",
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
        document_format=DocumentFormat.TEXT,
    )
    doc2 = ResearchDocument(
        title="Manual",
        content="Cali Rectifire amp model details.",
        source_uri="data/documents/manual.pdf",
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
        document_format=DocumentFormat.TEXT,
    )

    chunks1 = chunk_document(doc1)
    chunks2 = chunk_document(doc2)

    first_counts = retriever.add_chunks(chunks1)
    assert first_counts["vector"] == len(chunks1)
    assert first_counts["keyword"] == len(chunks1)

    retriever.add_chunks(chunks2)
    assert retriever.vector_store.count() == len(chunks1)
    assert retriever.keyword_store.count() == len(chunks1)
