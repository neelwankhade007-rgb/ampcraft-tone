from pathlib import Path

import pymupdf

from tone_engine.schemas.extraction import (
    ExtractionStrategy,
    TableCandidate,
)

STRATEGIES = [
    ("lines", "lines"),
    ("lines_strict", "lines_strict"),
    ("text", "text"),
    ("lines", "text"),
    ("text", "lines"),
]


def normalize_cell(value: str | None) -> str:
    if value is None:
        return ""
    return " ".join(value.split())


def extract_table_rows(
    page: pymupdf.Page,
    table,
) -> list[list[str]]:
    if not getattr(table, "rows", None):
        return [
            [normalize_cell(cell) for cell in row]
            for row in table.extract()
        ]

    extracted_rows: list[list[str]] = []
    for row in table.rows:
        row_cells: list[str] = []
        for cell_bbox in row.cells:
            if cell_bbox is None:
                row_cells.append("")
            else:
                cell_text = page.get_text("text", clip=cell_bbox)
                row_cells.append(normalize_cell(cell_text))
        extracted_rows.append(row_cells)

    return extracted_rows


def validate_candidate(
    candidate: TableCandidate,
) -> list[str]:
    issues: list[str] = []

    if candidate.column_count < 2:
        issues.append(
            "Table has fewer than 2 columns."
        )

    if candidate.row_count == 0:
        issues.append("Table has no data rows.")

    for row_index, row in enumerate(candidate.rows):
        if len(row) != candidate.column_count:
            issues.append(
                f"Row {row_index} has {len(row)} cells, "
                f"expected {candidate.column_count}."
            )

    empty_headers = [
        i for i, header in enumerate(candidate.headers)
        if not header.strip()
    ]
    if empty_headers:
        issues.append(
            f"Empty headers at positions: {empty_headers}."
        )

    return issues


def extract_page_tables(
    file_path: str | Path,
    page_number: int,
    strategies: list[tuple[str, str]] | None = None,
) -> list[TableCandidate]:

    path = Path(file_path).resolve()

    if strategies is None:
        strategies = STRATEGIES

    candidates: list[TableCandidate] = []

    with pymupdf.open(path) as document:

        if page_number < 1 or page_number > len(document):
            raise ValueError(
                f"Page number {page_number} out of range "
                f"(1-{len(document)})."
            )

        page = document[page_number - 1]

        for vertical, horizontal in strategies:

            strategy = ExtractionStrategy(
                vertical=vertical,
                horizontal=horizontal,
            )

            try:
                finder = page.find_tables(
                    vertical_strategy=vertical,
                    horizontal_strategy=horizontal,
                )
            except Exception as exc:
                # Record strategy failure but continue
                # with remaining strategies.
                print(
                    f"Strategy {strategy.name} failed: "
                    f"{exc}"
                )
                continue

            for table in finder.tables:
                extracted_rows = extract_table_rows(page, table)

                if not extracted_rows:
                    continue

                headers = extracted_rows[0]
                rows = extracted_rows[1:]

                candidate = TableCandidate(
                    page_number=page_number,
                    strategy=strategy,
                    bbox=table.bbox,
                    headers=headers,
                    rows=rows,
                )

                candidate.quality_issues = validate_candidate(
                    candidate
                )

                candidates.append(candidate)

    return candidates