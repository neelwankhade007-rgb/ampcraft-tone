import pytest
from unittest.mock import MagicMock, call

from tone_engine.ingestion.geometry_extractor import (
    normalize_cell,
    validate_candidate,
    extract_table_rows,
)
from tone_engine.schemas.extraction import (
    ExtractionStrategy,
    TableCandidate,
)


def make_candidate(
    headers: list[str] | None = None,
    rows: list[list[str]] | None = None,
    bbox: tuple[float, float, float, float] = (0, 0, 100, 100),
    page_number: int = 1,
    strategy: tuple[str, str] = ("lines", "lines"),
) -> TableCandidate:
    return TableCandidate(
        page_number=page_number,
        strategy=ExtractionStrategy(
            vertical=strategy[0],
            horizontal=strategy[1],
        ),
        bbox=bbox,
        headers=headers if headers is not None else ["Model", "Category", "Based On"],
        rows=rows if rows is not None else [
            ["Model A", "Guitar", "Amplifier A"],
            ["Model B", "Guitar", "Amplifier B"],
        ],
    )


def test_normalize_cell_whitespace():
    assert normalize_cell("  hello   world  ") == "hello world"


def test_normalize_cell_newlines():
    assert normalize_cell("hello\nworld") == "hello world"


def test_normalize_cell_none():
    assert normalize_cell(None) == ""


def test_normalize_cell_empty():
    assert normalize_cell("") == ""


def test_validate_candidate_valid():
    candidate = make_candidate()
    issues = validate_candidate(candidate)
    assert issues == []


def test_validate_candidate_few_columns():
    candidate = make_candidate(
        headers=["Only"],
        rows=[["Value"]],
    )
    issues = validate_candidate(candidate)
    assert "Table has fewer than 2 columns." in issues


def test_validate_candidate_no_rows():
    candidate = make_candidate(rows=[])
    issues = validate_candidate(candidate)
    assert "Table has no data rows." in issues


def test_validate_candidate_inconsistent_row():
    candidate = make_candidate(
        rows=[
            ["Model A", "Guitar", "Amplifier A"],
            ["Model B", "Guitar"],
        ],
    )
    issues = validate_candidate(candidate)
    assert any("Row 1 has 2 cells" in issue for issue in issues)


def test_validate_candidate_empty_header():
    candidate = make_candidate(
        headers=["Model", "", "Based On"],
    )
    issues = validate_candidate(candidate)
    assert any("Empty headers" in issue for issue in issues)


def test_extraction_strategy_name():
    strategy = ExtractionStrategy(
        vertical="lines", horizontal="text"
    )
    assert strategy.name == "lines:text"


def test_candidate_properties():
    candidate = make_candidate()
    assert candidate.column_count == 3
    assert candidate.row_count == 2


def test_escaped_pipe_in_cell():
    """Cells containing pipe characters are preserved."""
    candidate = make_candidate(
        headers=["Name", "Value"],
        rows=[["A \\| B", "100"]],
    )
    issues = validate_candidate(candidate)
    assert issues == []
    assert candidate.rows[0][0] == "A \\| B"


# ---------------------------------------------------------------------------
# Tests for extract_table_rows (fix: use page.get_text to avoid ligature
# scrambling when table.rows is available; fallback to table.extract()
# otherwise).
# ---------------------------------------------------------------------------

def _make_row(cells):
    """Return a mock TableRow whose .cells attribute is a list of bboxes."""
    row = MagicMock()
    row.cells = cells
    return row


def test_extract_table_rows_uses_get_text_when_rows_present():
    """When table.rows is non-empty, cell text must come from page.get_text."""
    bbox1 = (10.0, 20.0, 110.0, 40.0)
    bbox2 = (110.0, 20.0, 210.0, 40.0)

    page = MagicMock()
    page.get_text.side_effect = lambda mode, clip: (
        "  Cali Rectifire  " if clip == bbox1 else "Guitar"
    )

    table = MagicMock()
    table.rows = [_make_row([bbox1, bbox2])]

    result = extract_table_rows(page, table)

    # Cell text must have been read via page.get_text, not table.extract()
    assert result == [["Cali Rectifire", "Guitar"]]
    page.get_text.assert_any_call("text", clip=bbox1)
    page.get_text.assert_any_call("text", clip=bbox2)
    table.extract.assert_not_called()


def test_extract_table_rows_normalizes_whitespace():
    """Whitespace and newlines in cell text are collapsed to single spaces."""
    bbox = (0.0, 0.0, 100.0, 20.0)

    page = MagicMock()
    page.get_text.return_value = "  hello\n  world  "

    table = MagicMock()
    table.rows = [_make_row([bbox])]

    result = extract_table_rows(page, table)

    assert result == [["hello world"]]


def test_extract_table_rows_returns_empty_string_for_none_bbox():
    """A None cell bounding box must produce an empty string, not an error."""
    bbox = (0.0, 0.0, 100.0, 20.0)

    page = MagicMock()
    page.get_text.return_value = "Value"

    table = MagicMock()
    # First cell has a real bbox, second cell bbox is None
    table.rows = [_make_row([bbox, None])]

    result = extract_table_rows(page, table)

    assert result == [["Value", ""]]
    # get_text must only have been called for the non-None bbox
    page.get_text.assert_called_once_with("text", clip=bbox)


def test_extract_table_rows_multiple_rows():
    """Multiple rows are all extracted via page.get_text."""
    bboxes = [
        [(0.0, 0.0, 50.0, 20.0), (50.0, 0.0, 100.0, 20.0)],
        [(0.0, 20.0, 50.0, 40.0), (50.0, 20.0, 100.0, 40.0)],
    ]

    page = MagicMock()
    # Return different text depending on the y-coordinate of clip
    def side_effect(mode, clip):
        return "Header A" if clip[1] == 0.0 and clip[0] == 0.0 else \
               "Header B" if clip[1] == 0.0 else \
               "Row A" if clip[0] == 0.0 else "Row B"

    page.get_text.side_effect = side_effect

    table = MagicMock()
    table.rows = [_make_row(bboxes[0]), _make_row(bboxes[1])]

    result = extract_table_rows(page, table)

    assert len(result) == 2
    assert len(result[0]) == 2
    assert len(result[1]) == 2


def test_extract_table_rows_fallback_when_rows_empty():
    """When table.rows is an empty list, fall back to table.extract()."""
    page = MagicMock()

    table = MagicMock()
    table.rows = []
    table.extract.return_value = [["ColA", "ColB"], ["v1", "v2"]]

    result = extract_table_rows(page, table)

    table.extract.assert_called_once()
    page.get_text.assert_not_called()
    assert result == [["ColA", "ColB"], ["v1", "v2"]]


def test_extract_table_rows_fallback_when_rows_missing():
    """When table has no .rows attribute at all, fall back to table.extract()."""
    page = MagicMock()

    table = MagicMock(spec=[])  # spec=[] means no attributes are defined
    # We still need extract() to work
    table_no_rows = MagicMock()
    del table_no_rows.rows  # remove the attribute entirely

    # Patch extract directly
    table_no_rows.extract.return_value = [["H1", "H2"], ["a", "b"]]

    result = extract_table_rows(page, table_no_rows)

    table_no_rows.extract.assert_called_once()
    page.get_text.assert_not_called()
    assert result == [["H1", "H2"], ["a", "b"]]


def test_extract_table_rows_fallback_normalizes_none_cells():
    """Fallback path: None cells from table.extract() become empty strings."""
    page = MagicMock()

    table = MagicMock()
    table.rows = []
    table.extract.return_value = [["ColA", None], [None, "value"]]

    result = extract_table_rows(page, table)

    assert result == [["ColA", ""], ["", "value"]]
