import pytest

from tone_engine.schemas.extraction import (
    ExtractionStrategy,
    TableCandidate,
)
from tone_engine.ingestion.extraction_recovery import (
    bbox_iou,
    candidate_to_markdown,
    group_by_location,
    select_consensus_candidate,
    table_fingerprint,
)


HEADERS = ["Model", "Category", "Based On"]
ROWS_A = [
    ["Model A", "Guitar", "Amplifier A"],
    ["Model B", "Guitar", "Amplifier B"],
]
ROWS_B = [
    ["Model X", "Guitar", "Amplifier X"],
    ["Model Y", "Guitar", "Amplifier Y"],
]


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
        headers=headers if headers is not None else HEADERS,
        rows=rows if rows is not None else ROWS_A,
    )


# --- Fingerprint tests ---

def test_fingerprint_consistency():
    c1 = make_candidate()
    c2 = make_candidate()
    assert table_fingerprint(c1) == table_fingerprint(c2)


def test_fingerprint_differs_for_different_content():
    c1 = make_candidate(rows=ROWS_A)
    c2 = make_candidate(rows=ROWS_B)
    assert table_fingerprint(c1) != table_fingerprint(c2)


def test_fingerprint_differs_for_different_headers():
    c1 = make_candidate(headers=["A", "B", "C"])
    c2 = make_candidate(headers=["X", "Y", "Z"])
    assert table_fingerprint(c1) != table_fingerprint(c2)


# --- Bounding-box IoU tests ---

def test_bbox_iou_identical():
    bbox = (0, 0, 100, 100)
    assert bbox_iou(bbox, bbox) == 1.0


def test_bbox_iou_no_overlap():
    a = (0, 0, 50, 50)
    b = (60, 60, 100, 100)
    assert bbox_iou(a, b) == 0.0


def test_bbox_iou_partial_overlap():
    a = (0, 0, 100, 100)
    b = (50, 0, 150, 100)
    iou = bbox_iou(a, b)
    # Intersection: 50x100=5000, Union: 10000+10000-5000=15000
    assert abs(iou - (5000 / 15000)) < 1e-6


def test_bbox_iou_contained():
    outer = (0, 0, 200, 200)
    inner = (50, 50, 100, 100)
    iou = bbox_iou(outer, inner)
    # Intersection: 2500, Union: 40000+2500-2500=40000
    assert abs(iou - (2500 / 40000)) < 1e-6


# --- Spatial grouping tests ---

def test_group_by_location_same_region():
    c1 = make_candidate(
        bbox=(0, 0, 100, 100),
        strategy=("lines", "lines"),
    )
    c2 = make_candidate(
        bbox=(5, 5, 105, 105),
        strategy=("text", "text"),
    )
    groups = group_by_location([c1, c2])
    assert len(groups) == 1
    assert len(groups[0]) == 2


def test_group_by_location_separate_regions():
    c1 = make_candidate(
        bbox=(0, 0, 100, 100),
        strategy=("lines", "lines"),
    )
    c2 = make_candidate(
        bbox=(200, 200, 300, 300),
        strategy=("text", "text"),
    )
    groups = group_by_location([c1, c2])
    assert len(groups) == 2


def test_identical_tables_different_locations():
    """Same content at different positions forms separate groups."""
    c1 = make_candidate(
        bbox=(0, 0, 100, 100),
        rows=ROWS_A,
    )
    c2 = make_candidate(
        bbox=(0, 300, 100, 400),
        rows=ROWS_A,
    )
    groups = group_by_location([c1, c2])
    assert len(groups) == 2


def test_group_by_location_empty():
    groups = group_by_location([])
    assert groups == []


def test_group_by_location_different_pages():
    c1 = make_candidate(
        page_number=1,
        bbox=(0, 0, 100, 100),
    )
    c2 = make_candidate(
        page_number=2,
        bbox=(0, 0, 100, 100),
    )
    groups = group_by_location([c1, c2])
    assert len(groups) == 2


# --- Consensus selection tests ---

def test_consensus_two_strategies():
    c1 = make_candidate(
        strategy=("lines", "lines"),
        rows=ROWS_A,
    )
    c2 = make_candidate(
        strategy=("text", "text"),
        rows=ROWS_A,
    )
    selected = select_consensus_candidate([c1, c2])
    assert selected is not None
    assert selected.rows == ROWS_A


def test_consensus_requires_two_strategies():
    """Single strategy is not enough for consensus."""
    c1 = make_candidate(
        strategy=("lines", "lines"),
        rows=ROWS_A,
    )
    selected = select_consensus_candidate([c1])
    assert selected is None


def test_consensus_rejects_tie():
    """Equal support for conflicting content is rejected."""
    c1 = make_candidate(
        strategy=("lines", "lines"),
        rows=ROWS_A,
    )
    c2 = make_candidate(
        strategy=("text", "text"),
        rows=ROWS_A,
    )
    c3 = make_candidate(
        strategy=("lines", "text"),
        rows=ROWS_B,
    )
    c4 = make_candidate(
        strategy=("text", "lines"),
        rows=ROWS_B,
    )
    selected = select_consensus_candidate([c1, c2, c3, c4])
    assert selected is None


def test_consensus_deduplicates_strategies():
    """Duplicate strategy names don't inflate vote count."""
    c1 = make_candidate(
        strategy=("lines", "lines"),
        rows=ROWS_A,
    )
    c2 = make_candidate(
        strategy=("lines", "lines"),
        rows=ROWS_A,
    )
    selected = select_consensus_candidate([c1, c2])
    assert selected is None


def test_consensus_empty_group():
    selected = select_consensus_candidate([])
    assert selected is None


def test_consensus_clear_majority():
    """3 strategies agree vs 1 disagreeing — consensus wins."""
    agreeing = [
        make_candidate(
            strategy=s,
            rows=ROWS_A,
        )
        for s in [
            ("lines", "lines"),
            ("text", "text"),
            ("lines", "text"),
        ]
    ]
    disagreeing = make_candidate(
        strategy=("text", "lines"),
        rows=ROWS_B,
    )
    selected = select_consensus_candidate(
        [*agreeing, disagreeing]
    )
    assert selected is not None
    assert selected.rows == ROWS_A


# --- Markdown conversion tests ---

def test_candidate_to_markdown():
    candidate = make_candidate()
    markdown = candidate_to_markdown(candidate)
    lines = markdown.splitlines()

    assert len(lines) == 4  # header + separator + 2 rows
    assert lines[0] == "| Model | Category | Based On |"
    assert lines[1] == "| --- | --- | --- |"
    assert "Model A" in lines[2]
    assert "Model B" in lines[3]


def test_candidate_to_markdown_escapes_pipes():
    candidate = make_candidate(
        headers=["Name", "Value"],
        rows=[["A | B", "100"]],
    )
    markdown = candidate_to_markdown(candidate)
    assert "A \\| B" in markdown


def test_candidate_to_markdown_empty_rows():
    candidate = make_candidate(rows=[])
    markdown = candidate_to_markdown(candidate)
    lines = markdown.splitlines()
    assert len(lines) == 2  # header + separator only


# --- Strategy failure handling ---

def test_strategy_failure_handling():
    """
    Verify that extract_page_tables gracefully handles
    strategy failures. We test this indirectly by verifying
    the consensus engine works with partial results.
    """
    # Simulate: 3 strategies succeed with ROWS_A,
    # 2 strategies would have failed (not present).
    candidates = [
        make_candidate(
            strategy=s,
            rows=ROWS_A,
        )
        for s in [
            ("lines", "lines"),
            ("text", "text"),
            ("lines", "text"),
        ]
    ]
    groups = group_by_location(candidates)
    assert len(groups) == 1

    selected = select_consensus_candidate(groups[0])
    assert selected is not None
    assert selected.rows == ROWS_A
