from pathlib import Path

from tone_engine.schemas.document import ResearchDocument
from tone_engine.schemas.enums import (
    KnowledgeDomain,
    SourceType,
    DocumentFormat,
)


def load_text(
    file_path: str | Path,
    domain: KnowledgeDomain,
    source_type: SourceType = SourceType.UNKNOWN,
    metadata: dict | None = None,
    source_uri: str | None = None,
) -> ResearchDocument:

    path = Path(file_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Text file not found: {path}"
        )

    if path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError(
            "Expected a TXT or Markdown file."
        )

    content = path.read_text(
        encoding="utf-8"
    ).strip()

    if not content:
        raise ValueError("Text file is empty.")

    return ResearchDocument(
        title=path.stem,
        content=content,
        source_uri=source_uri or path.as_uri(),
        domain=domain,
        source_type=source_type,
        document_format=DocumentFormat.TEXT,
        metadata={
            **(metadata or {}),
            "filename": path.name,
        },
    )
