import hashlib
import re

from tone_engine.schemas.document import (
    ResearchDocument,
    DocumentChunk,
)
from .table_parser import (
    is_separator,
    is_table_row,
    parse_table,
    split_table,
)
from .quality_validator import validate_table


def make_deterministic_chunk_id(
    source_key: str,
    page_number: int | None,
    table_id: str | None,
    chunk_index: int,
) -> str:
    canonical = f"{source_key}|{page_number}|{table_id or ''}|{chunk_index}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def split_text(
    text: str,
    chunk_size: int = 250,
    overlap: int = 50,
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be between 0 "
            "and chunk_size - 1."
        )

    # Locate words without losing original formatting
    words = list(re.finditer(r"\S+", text))

    chunks = []
    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        start_char = words[start].start()
        end_char = words[end - 1].end()

        chunk = text[start_char:end_char]

        chunks.append(chunk)

        # Stop if we reached the final word
        if end == len(words):
            break

        start = end - overlap

    return chunks


def split_structured_text(
    text: str,
    chunk_size: int = 250,
    overlap: int = 50,
    max_table_rows: int = 10,
) -> list[dict]:

    if not text or not text.strip():
        return []

    chunks: list[dict] = []
    paragraph_lines: list[str] = []
    current_heading: str | None = None

    def flush_paragraph():
        if not paragraph_lines:
            return

        paragraph_text = "\n".join(paragraph_lines).strip()
        paragraph_lines.clear()

        if not paragraph_text:
            return

        for part in split_text(
            text=paragraph_text,
            chunk_size=chunk_size,
            overlap=overlap,
        ):
            chunks.append({
                "text": part,
                "content_type": "text",
                "section_title": current_heading,
                "quality_issues": [],
            })

    lines = text.splitlines()
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("#"):
            flush_paragraph()
            heading_text = stripped.lstrip("#").strip()
            current_heading = heading_text or None
            i += 1
            continue

        if is_table_row(line):
            flush_paragraph()
            table_lines: list[str] = []
            while i < len(lines) and is_table_row(lines[i]):
                table_lines.append(lines[i])
                i += 1

            issues = validate_table(table_lines)

            if len(table_lines) >= 2 and is_separator(table_lines[1]):
                table = parse_table(table_lines)
                table_chunks = split_table(
                    table=table,
                    max_words=chunk_size,
                    max_rows=max_table_rows,
                )
                for table_chunk in table_chunks:
                    chunks.append({
                        "text": table_chunk,
                        "content_type": "table",
                        "section_title": current_heading,
                        "quality_issues": issues,
                    })
            else:
                chunks.append({
                    "text": "\n".join(table_lines),
                    "content_type": "table",
                    "section_title": current_heading,
                    "quality_issues": issues,
                })
            continue

        if not stripped:
            flush_paragraph()
            i += 1
            continue

        paragraph_lines.append(line)
        i += 1

    flush_paragraph()

    return chunks


def chunk_document(
    document: ResearchDocument,
    chunk_size: int = 250,
    overlap: int = 50,
    max_table_rows: int = 10,
) -> list[DocumentChunk]:

    chunks = []

    # Exclude full page contents from chunk metadata
    shared_metadata = {
        key: value
        for key, value in document.metadata.items()
        if key != "pages"
    }

    shared_metadata.update({
        "title": document.title,
        "source_uri": document.source_uri,
        "domain": document.domain.value,
        "source_type": document.source_type.value,
        "document_format": document.document_format.value,
    })

    source_key = (document.source_uri or document.title).strip().replace("\\", "/")

    pages = document.metadata.get("pages")

    if not pages:
        pages = [{
            "page_number": None,
            "text": document.content,
            "quality_issues": [],
            "review_required": False,
        }]

    for page in pages:

        structured_chunks = split_structured_text(
            text=page["text"],
            chunk_size=chunk_size,
            overlap=overlap,
            max_table_rows=max_table_rows,
        )

        page_issues = page.get("quality_issues", [])
        page_review_required = bool(page.get("review_required", False))

        for item in structured_chunks:
            combined_issues = list(
                dict.fromkeys([*page_issues, *item["quality_issues"]])
            )
            review_required = page_review_required or bool(combined_issues)

            chunk_metadata = shared_metadata.copy()
            chunk_metadata.update({
                "content_type": item["content_type"],
                "review_required": review_required,
                "eligible_for_indexing": not review_required,
                "quality_issues": combined_issues,
            })
            if item["content_type"] == "table":
                for table in page.get("tables", []):
                    table_rows = [
                        line
                        for line in table["text"].splitlines()[2:]
                        if line
                    ]
                    if any(row in item["text"] for row in table_rows):
                        chunk_metadata.update({
                            "table_id": table["table_id"],
                            "table_bbox": table["bbox"],
                        })
                        break

            chunk_index = len(chunks)
            chunk_id = make_deterministic_chunk_id(
                source_key=source_key,
                page_number=page["page_number"],
                table_id=chunk_metadata.get("table_id"),
                chunk_index=chunk_index,
            )

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                text=item["text"],
                chunk_index=chunk_index,
                page_number=page["page_number"],
                section_title=item["section_title"],
                metadata=chunk_metadata,
            )

            chunks.append(chunk)

    return chunks
