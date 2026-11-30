from pathlib import Path

import pymupdf
import pymupdf4llm
from pymupdf4llm.ocr import rapidocr_api

from tone_engine.schemas.document import ResearchDocument
from tone_engine.schemas.enums import (
    DocumentFormat,
    KnowledgeDomain,
    SourceType,
)
from .quality_validator import inspect_page
from .geometry_extractor import extract_page_tables
from .extraction_recovery import (
    group_by_location,
    select_consensus_candidate,
    candidate_to_markdown,
)
from .table_parser import is_table_row


def load_pdf(
    file_path: str | Path,
    domain: KnowledgeDomain,
    source_type: SourceType = SourceType.UNKNOWN,
    metadata: dict | None = None,
    source_uri: str | None = None,
    retry_suspicious: bool = False,
) -> ResearchDocument:

    path = Path(file_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError("Expected a PDF file.")

    # Read document metadata before layout extraction.
    with pymupdf.open(path) as pdf:
        pdf_metadata = pdf.metadata or {}
        page_count = len(pdf)

    # Extract layout-aware Markdown with automatic selective OCR
    extracted_pages = pymupdf4llm.to_markdown(
        str(path),
        page_chunks=True,
        show_progress=False,
        use_ocr=True,
        force_ocr=False,
        ocr_function=rapidocr_api.exec_ocr,
    )

    if len(extracted_pages) != page_count:
        raise ValueError(
            "Extracted page count does not match "
            "the original PDF."
        )

    pages = []

    for index, page in enumerate(extracted_pages):
        page_number = index + 1
        text = page["text"].strip()
        tables = []
        unrecovered_table_regions = 0

        if any(is_table_row(line) for line in text.splitlines()):
            candidates = extract_page_tables(path, page_number)
            for group in group_by_location(candidates):
                distinct_strategies = {
                    candidate.strategy.name for candidate in group
                }
                selected = select_consensus_candidate(group)
                is_valid = (
                    selected is not None
                    and not selected.quality_issues
                    and selected.column_count >= 2
                    and selected.row_count >= 1
                )
                if not is_valid:
                    if len(distinct_strategies) >= 2:
                        unrecovered_table_regions += 1
                    continue
                tables.append({
                    "table_id": f"p{page_number}-t{len(tables) + 1}",
                    "bbox": list(selected.bbox),
                    "headers": selected.headers,
                    "rows": selected.rows,
                    "text": candidate_to_markdown(selected),
                })
            tables.sort(
                key=lambda table: (
                    table["bbox"][1],
                    table["bbox"][0],
                )
            )

        if tables and unrecovered_table_regions == 0:
            # pymupdf4llm can merge a header and first data row. Replace its
            # Markdown table blocks with the validated native table output.
            lines = text.splitlines()
            kept = []
            i = 0
            while i < len(lines):
                is_markdown_row = (
                    lines[i].strip().startswith("|")
                    and lines[i].strip().endswith("|")
                )
                if is_markdown_row:
                    while i < len(lines) and (
                        lines[i].strip().startswith("|")
                        and lines[i].strip().endswith("|")
                    ):
                        i += 1
                    continue
                kept.append(lines[i])
                i += 1
            text = "\n".join(kept).strip()
            while "\n\n\n" in text:
                text = text.replace("\n\n\n", "\n\n")
            table_text = "\n\n".join(table["text"] for table in tables)
            text = "\n\n".join(part for part in [text, table_text] if part)
        elif unrecovered_table_regions > 0:
            # Avoid silently dropping an unrecovered table on a mixed page.
            tables = []

        issues = inspect_page(text)
        if unrecovered_table_regions > 0:
            issues.append(
                f"{unrecovered_table_regions} table region(s) "
                "could not be recovered cleanly."
            )

        page_record = {
            "page_number": page_number,
            "text": text,
            "tables": tables,
            "quality_issues": issues,
            "review_required": bool(issues),
            "extraction_method": "layout_auto_ocr",
        }

        if issues and retry_suspicious:
            print(
                f"Retrying page {index + 1} "
                "with forced OCR..."
            )

            try:
                alternative = pymupdf4llm.to_markdown(
                    str(path),
                    pages=[index],
                    page_chunks=True,
                    show_progress=False,
                    use_ocr=True,
                    force_ocr=True,
                    ocr_function=rapidocr_api.exec_ocr,
                )

                alternative_text = (
                    alternative[0]["text"].strip()
                    if alternative
                    else ""
                )
                alternative_issues = inspect_page(alternative_text)

                page_record["alternative_ocr"] = {
                    "text": alternative_text,
                    "quality_issues": alternative_issues,
                    "review_required": bool(alternative_issues),
                    "extraction_method": "forced_ocr",
                }
            except Exception as exc:
                page_record["alternative_ocr_error"] = str(exc)

        pages.append(page_record)

    if not any(page["text"] for page in pages):
        raise ValueError(
            "No extractable text found in the PDF."
        )

    flagged_pages = [
        page["page_number"]
        for page in pages
        if page["review_required"]
    ]

    full_text = "\n\n".join(
        page["text"] for page in pages if page["text"]
    )

    document_metadata = {
        **(metadata or {}),
        "filename": path.name,
        "page_count": page_count,
        "extraction_method": "layout_auto_ocr",
        "flagged_pages": flagged_pages,
        "pages": pages,
    }

    return ResearchDocument(
        title=pdf_metadata.get("title") or path.stem,
        content=full_text,
        source_uri=source_uri or path.as_uri(),
        domain=domain,
        source_type=source_type,
        document_format=DocumentFormat.PDF,
        author=pdf_metadata.get("author") or None,
        metadata=document_metadata,
    )