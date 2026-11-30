"""
Real-manual regression tests for Phase 1.2.1.

These tests load `data/documents/manual.pdf` once via a module-scoped fixture
and verify specific pages against known-good properties established during
Phase 1.2.1 development.

All tests in this module are skipped cleanly when the PDF does not exist
(e.g. in CI environments where the proprietary file is not committed).
"""

from pathlib import Path

import pytest

from tone_engine.ingestion.pdf_loader import load_pdf
from tone_engine.ingestion.chunker import chunk_document
from tone_engine.schemas.enums import KnowledgeDomain, SourceType

MANUAL_PDF = Path("data/documents/manual.pdf")

_manual_exists = MANUAL_PDF.exists()

skip_if_no_manual = pytest.mark.skipif(
    not _manual_exists,
    reason=f"Real-manual regression: {MANUAL_PDF} not found.",
)


@pytest.fixture(scope="module")
def manual_document():
    """Load the manual PDF once for all tests in this module."""
    return load_pdf(
        file_path=MANUAL_PDF,
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
    )


@pytest.fixture(scope="module")
def manual_chunks(manual_document):
    """Chunk the already-loaded document once."""
    return chunk_document(manual_document)


@pytest.fixture(scope="module")
def pages_by_number(manual_document):
    """Dict mapping 1-based page_number -> page record."""
    return {
        p["page_number"]: p
        for p in manual_document.metadata["pages"]
    }


# ---------------------------------------------------------------------------
# Page 30: two clean tables with 31 data rows × 3 cols each
# ---------------------------------------------------------------------------

@skip_if_no_manual
def test_page30_not_flagged_for_review(pages_by_number):
    page = pages_by_number[30]
    assert page["review_required"] is False, (
        f"Page 30 should not require review, "
        f"quality_issues={page['quality_issues']}"
    )


@skip_if_no_manual
def test_page30_has_two_recovered_tables(pages_by_number):
    page = pages_by_number[30]
    assert len(page["tables"]) == 2, (
        f"Expected 2 recovered tables on page 30, "
        f"got {len(page['tables'])}."
    )


@skip_if_no_manual
def test_page30_tables_have_correct_shape(pages_by_number):
    page = pages_by_number[30]
    for table in page["tables"]:
        assert table["headers"] == ["Model", "Subcategory", "Based On*"], (
            f"Unexpected headers: {table['headers']}"
        )
        assert len(table["rows"]) == 31, (
            f"Expected 31 data rows, got {len(table['rows'])} "
            f"in table {table['table_id']}."
        )
        assert all(len(row) == 3 for row in table["rows"]), (
            f"All rows should have 3 columns in table {table['table_id']}."
        )


@skip_if_no_manual
def test_page30_cali_rectifire_in_eligible_chunk(manual_chunks):
    """
    The ligature-fix regression: 'Cali Rectifire' (corrected via
    page.get_text) must appear in an eligible (non-flagged) table chunk.
    """
    target = "| Cali Rectifire | Guitar | MESA/Boogie Dual Rectifier® |"
    eligible_table_chunks = [
        c for c in manual_chunks
        if c.page_number == 30
        and c.metadata["content_type"] == "table"
        and c.metadata["eligible_for_indexing"]
    ]
    assert any(target in c.text for c in eligible_table_chunks), (
        f"Expected chunk containing:\n  {target!r}\n"
        f"on page 30 among eligible table chunks. "
        f"Chunk texts:\n" +
        "\n---\n".join(c.text[:200] for c in eligible_table_chunks)
    )


# ---------------------------------------------------------------------------
# Page 27: two clean tables, no review flag
# ---------------------------------------------------------------------------

@skip_if_no_manual
def test_page27_not_flagged_for_review(pages_by_number):
    page = pages_by_number[27]
    assert page["review_required"] is False, (
        f"Page 27 should not require review, "
        f"quality_issues={page['quality_issues']}"
    )


@skip_if_no_manual
def test_page27_has_two_recovered_tables(pages_by_number):
    page = pages_by_number[27]
    assert len(page["tables"]) == 2, (
        f"Expected 2 recovered tables on page 27, "
        f"got {len(page['tables'])}."
    )


# ---------------------------------------------------------------------------
# Page 39: partial-consensus safeguard active — tables unrecoverable
# ---------------------------------------------------------------------------

@skip_if_no_manual
def test_page39_flagged_for_review(pages_by_number):
    page = pages_by_number[39]
    assert page["review_required"] is True, (
        "Page 39 should be flagged for review due to unrecovered table region."
    )


@skip_if_no_manual
def test_page39_tables_empty(pages_by_number):
    page = pages_by_number[39]
    assert page["tables"] == [], (
        f"Page 39 tables should be [] (safeguard), got {page['tables']}."
    )


@skip_if_no_manual
def test_page39_original_text_preserved(pages_by_number):
    page = pages_by_number[39]
    assert "Shuffling Looper" in page["text"], (
        "Original page text must be preserved on page 39 "
        "(Markdown tables must not be stripped)."
    )


@skip_if_no_manual
def test_page39_unrecovered_region_in_quality_issues(pages_by_number):
    page = pages_by_number[39]
    assert any(
        "1 table region(s) could not be recovered cleanly." in issue
        for issue in page["quality_issues"]
    ), (
        f"Expected unrecovered-region quality issue on page 39, "
        f"got: {page['quality_issues']}"
    )
