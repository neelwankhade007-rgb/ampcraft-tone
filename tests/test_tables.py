from tone_engine.ingestion.table_parser import (
    get_cells,
    parse_table,
    split_table,
)
from tone_engine.ingestion.quality_validator import validate_table
from tone_engine.ingestion.chunker import (
    chunk_document,
    split_structured_text,
)
from tone_engine.schemas.document import ResearchDocument
from tone_engine.schemas.enums import (
    DocumentFormat,
    KnowledgeDomain,
)

HEADER = "|Model|Category|Based On|"
SEPARATOR = "|---|---|---|"
ROWS = [
    "|Model A|Guitar|Amplifier A|",
    "|Model B|Guitar|Amplifier B|",
    "|Model C|Guitar|Amplifier C|",
]


def test_table_parsing():
    table = parse_table([HEADER, SEPARATOR, *ROWS])

    assert table.header == HEADER
    assert table.separator == SEPARATOR
    assert table.rows == ROWS
    assert get_cells(HEADER) == ["Model", "Category", "Based On"]


def test_header_preservation():
    table = parse_table([HEADER, SEPARATOR, *ROWS])
    chunks = split_table(table, max_words=250, max_rows=2)

    assert len(chunks) == 2
    for chunk in chunks:
        lines = chunk.splitlines()
        assert lines[0] == HEADER
        assert lines[1] == SEPARATOR


def test_complete_row_preservation():
    table = parse_table([HEADER, SEPARATOR, *ROWS])
    chunks = split_table(table, max_words=8, max_rows=10)

    assert len(chunks) == 3
    for i, chunk in enumerate(chunks):
        assert ROWS[i] in chunk


def test_column_count_validation():
    bad_rows = [
        HEADER,
        SEPARATOR,
        "|Model A|Guitar|",
    ]
    issues = validate_table(bad_rows)

    assert "Inconsistent column count in table row." in issues

    no_separator = [HEADER, ROWS[0]]
    assert "Invalid table separator." in validate_table(no_separator)


def test_merged_header_detection():
    merged_header = "|**Model**<br>**Model A**|**Category**|Based On|"
    issues = validate_table([merged_header, SEPARATOR, ROWS[0]])

    assert "Multiline or merged table header detected." in issues


def test_mixed_document_processing():
    text = (
        "# Amplifier Models\n\n"
        "These models cover classic guitar amplifiers.\n\n"
        f"{HEADER}\n{SEPARATOR}\n"
        + "\n".join(ROWS)
    )

    structured = split_structured_text(text, chunk_size=250, overlap=50)

    assert len(structured) == 2
    assert structured[0]["content_type"] == "text"
    assert structured[0]["section_title"] == "Amplifier Models"
    assert structured[1]["content_type"] == "table"
    assert structured[1]["section_title"] == "Amplifier Models"
    assert structured[1]["quality_issues"] == []


def test_suspicious_content_exclusion():
    merged_header = "|**Model**<br>**Model A**|**Category**|Based On|"
    bad_table_text = f"{merged_header}\n{SEPARATOR}\n{ROWS[0]}"

    document = ResearchDocument(
        title="Manual",
        content=bad_table_text,
        source_uri="file:///manual.pdf",
        domain=KnowledgeDomain.GEAR,
        document_format=DocumentFormat.PDF,
        metadata={
            "pages": [
                {
                    "page_number": 30,
                    "text": bad_table_text,
                    "quality_issues": ["Multiline or merged table header detected."],
                    "review_required": True,
                }
            ]
        },
    )

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].metadata["review_required"] is True
    assert chunks[0].metadata["eligible_for_indexing"] is False
    assert chunks[0].metadata["quality_issues"]


def test_valid_table_indexing():
    valid_table_text = f"{HEADER}\n{SEPARATOR}\n" + "\n".join(ROWS)

    document = ResearchDocument(
        title="Manual",
        content=valid_table_text,
        source_uri="file:///manual.pdf",
        domain=KnowledgeDomain.GEAR,
        document_format=DocumentFormat.PDF,
        metadata={
            "pages": [
                {
                    "page_number": 1,
                    "text": valid_table_text,
                    "quality_issues": [],
                    "review_required": False,
                }
            ]
        },
    )

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].metadata["content_type"] == "table"
    assert chunks[0].metadata["review_required"] is False
    assert chunks[0].metadata["eligible_for_indexing"] is True
    assert chunks[0].metadata["quality_issues"] == []
