from tone_engine.ingestion.chunker import chunk_document
from tone_engine.ingestion.web_loader import load_web_search_results
from tone_engine.ingestion.web_search import search_web
from tone_engine.schemas.enums import KnowledgeDomain, SourceType


def main():
    query = "Linkin Park Faint guitar rig amp settings"
    print(f"Searching: {query}\n")

    results = search_web(query, max_results=5)
    print(f"Found {len(results)} search results:")
    for i, r in enumerate(results, start=1):
        print(f"  {i}. [{r.domain}] {r.title} -> {r.url}")

    docs = load_web_search_results(
        results,
        max_docs=2,
        domain=KnowledgeDomain.SONG,
        source_type=SourceType.RIG_RUNDOWN,
    )
    print(f"\nLoaded {len(docs)} documents:\n")
    for doc in docs:
        chunks = chunk_document(doc)
        print(f"Title: {doc.title}")
        print(f"URL:   {doc.source_uri}")
        print(f"Chars: {len(doc.content)} | Chunks: {len(chunks)}")
        print("-" * 60)


if __name__ == "__main__":
    main()
