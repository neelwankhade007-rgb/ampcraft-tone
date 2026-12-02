from tone_engine.extraction import EvidenceExtractor
from tone_engine.retrieval import HybridRetriever


def main():
    retriever = HybridRetriever()
    print(
        f"Loaded stores (vector={retriever.vector_store.count()}, "
        f"keyword={retriever.keyword_store.count()})."
    )

    extractor = EvidenceExtractor()

    queries = [
        "What is Cali Rectifire based on?",
        "Does HX Stomp include a Revv Generator amp model?",
    ]

    for query in queries:
        print("\n" + "=" * 70)
        print(f"Query: {query}")
        print("=" * 70)

        chunks = retriever.search(query, top_k=5)
        result = extractor.extract(query, chunks)

        print(f"Status: {result.status.value} | Established: {result.established}")
        if result.summary:
            print(f"Summary: {result.summary}")
        print(f"Verified claims: {len(result.claims)}")

        for i, claim in enumerate(result.claims, start=1):
            ref = claim.references[0] if claim.references else None
            print(
                f"  {i}. {claim.subject} -> {claim.attribute} = {claim.value}"
            )
            if ref:
                print(
                    f"     Citation: page={claim.context.get('page_number')} | "
                    f"table_id={claim.context.get('table_id')} | "
                    f"chunk_id={ref.chunk_id}"
                )
                print(f"     Quote: {ref.evidence_text}")


if __name__ == "__main__":
    main()
