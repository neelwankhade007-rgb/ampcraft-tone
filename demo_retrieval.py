import argparse
from pathlib import Path

from tone_engine.config import Config
from tone_engine.ingestion.chunker import chunk_document
from tone_engine.ingestion.pdf_loader import load_pdf
from tone_engine.retrieval import VectorStore
from tone_engine.schemas.enums import KnowledgeDomain, SourceType


def main():
    parser = argparse.ArgumentParser(description="Demo semantic retrieval on manual.pdf")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear and rebuild the vector store before querying.",
    )
    args = parser.parse_args()

    store = VectorStore(persist_dir=Config.VECTOR_STORE_DIR)

    if args.rebuild or store.count() == 0:
        if args.rebuild:
            print("Rebuilding vector store...")
            store.clear()

        manual_path = Path("data/documents/manual.pdf")
        print(f"Loading {manual_path}...")
        document = load_pdf(
            file_path=manual_path,
            domain=KnowledgeDomain.GEAR,
            source_type=SourceType.OFFICIAL_MANUAL,
        )
        chunks = chunk_document(
            document=document,
            chunk_size=250,
            overlap=50,
        )
        indexed = store.add_chunks(chunks)
        print(f"Indexed {indexed} eligible chunks (total in store: {store.count()}).")
    else:
        print(f"Using existing vector store ({store.count()} chunks).")

    query = "What is Cali Rectifire based on?"
    print(f"\nQuery: {query}\n")
    results = store.search(query, top_k=3)

    for res in results:
        table_id = res.chunk.metadata.get("table_id")
        print(
            f"Rank {res.rank} | score={res.semantic_score:.4f} | "
            f"page={res.chunk.page_number} | table_id={table_id}"
        )
        print(res.chunk.text)
        print("-" * 60)


if __name__ == "__main__":
    main()
