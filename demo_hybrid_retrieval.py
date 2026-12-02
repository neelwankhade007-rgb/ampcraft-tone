import argparse
from pathlib import Path

from tone_engine.ingestion.chunker import chunk_document
from tone_engine.ingestion.pdf_loader import load_pdf
from tone_engine.retrieval import HybridRetriever
from tone_engine.schemas.enums import KnowledgeDomain, SourceType


def main():
    parser = argparse.ArgumentParser(description="Demo hybrid retrieval on manual.pdf")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear and rebuild both vector and keyword stores before querying.",
    )
    args = parser.parse_args()

    retriever = HybridRetriever()

    if (
        args.rebuild
        or retriever.vector_store.count() == 0
        or retriever.keyword_store.count() == 0
    ):
        if args.rebuild:
            print("Rebuilding vector and keyword stores...")
            retriever.clear()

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
        counts = retriever.add_chunks(chunks)
        print(
            f"Indexed chunks -> vector={counts['vector']}, keyword={counts['keyword']} "
            f"(store totals: vector={retriever.vector_store.count()}, "
            f"keyword={retriever.keyword_store.count()})."
        )
    else:
        print(
            f"Using existing stores (vector={retriever.vector_store.count()}, "
            f"keyword={retriever.keyword_store.count()})."
        )

    queries = [
        "What is Cali Rectifire based on?",
        "How do I know if my Send/Return block is clipping?",
        "Does HX Stomp include a Revv Generator amp model?",
    ]

    for query in queries:
        print("\n" + "=" * 70)
        print(f"Query: {query}")
        print("=" * 70)
        results = retriever.search(query, top_k=3)
        for res in results:
            sem = f"{res.semantic_score:.4f}" if res.semantic_score is not None else "None"
            kw = f"{res.keyword_score:.4f}" if res.keyword_score is not None else "None"
            table_id = res.chunk.metadata.get("table_id")
            excerpt = res.chunk.text[:160].replace("\n", " ")
            print(
                f"Rank {res.rank} | combined={res.combined_score:.6f} | "
                f"semantic={sem} | keyword={kw} | "
                f"page={res.chunk.page_number} | table_id={table_id}"
            )
            print(f"  {excerpt}")


if __name__ == "__main__":
    main()
