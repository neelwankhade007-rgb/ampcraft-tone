from pathlib import Path

from tone_engine.ingestion.pdf_loader import load_pdf
from tone_engine.ingestion.chunker import chunk_document

from tone_engine.schemas.enums import (
    KnowledgeDomain,
    SourceType,
)


def main():

    file_path = Path("data/documents/manual.pdf")

    document = load_pdf(
        file_path=file_path,
        domain=KnowledgeDomain.GEAR,
        source_type=SourceType.OFFICIAL_MANUAL,
    )

    print("\n--- DOCUMENT INFORMATION ---")

    print(f"Title: {document.title}")
    print(f"Document ID: {document.document_id}")
    print(f"Source: {document.source_uri}")
    print(f"Pages: {document.metadata['page_count']}")
    print(f"Characters: {len(document.content)}")
    print(
        "Flagged pages:",
        document.metadata.get("flagged_pages", []),
    )

    chunks = chunk_document(
        document=document,
        chunk_size=250,
        overlap=50,
    )

    print("\n--- CHUNK INFORMATION ---")

    print(f"Total chunks: {len(chunks)}")

    eligible_count = 0
    flagged_count = 0

    for chunk in chunks:
        if chunk.metadata.get("eligible_for_indexing"):
            eligible_count += 1
        else:
            flagged_count += 1

    print(f"Eligible chunks: {eligible_count}")
    print(f"Flagged chunks: {flagged_count}")

    try:
        selected_page = int(input("\nEnter page number to inspect: "))
    except ValueError:
        print("Invalid page number.")
        return

    if selected_page < 1 or selected_page > document.metadata["page_count"]:
        print("Invalid page number.")
        return

    selected_chunks = [
        chunk for chunk in chunks if chunk.page_number == selected_page
    ]

    for chunk in selected_chunks:

        print("\n" + "=" * 50)

        print(f"Chunk index: {chunk.chunk_index}")
        print(f"Page: {chunk.page_number}")
        print(f"Words: {len(chunk.text.split())}")
        print(
            "Content type:",
            chunk.metadata.get("content_type"),
        )
        print(
            "Section:",
            chunk.section_title,
        )
        print(
            "Review required:",
            chunk.metadata.get("review_required"),
        )
        print(
            "Eligible for indexing:",
            chunk.metadata.get("eligible_for_indexing"),
        )
        print(
            "Quality issues:",
            chunk.metadata.get("quality_issues"),
        )

        print("\n" + chunk.text)


if __name__ == "__main__":
    main()
