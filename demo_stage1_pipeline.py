from tone_engine.pipeline import ResearchPipeline


def _print_result(query: str, use_web: bool, result) -> None:
    print("\n" + "=" * 70)
    print(f"Query: {query} (use_web={use_web})")
    print("=" * 70)
    print(f"Status: {result.status.value} | Established: {result.established}")
    if result.summary:
        print(f"Summary: {result.summary}")
    print(f"Verified claims: {len(result.claims)}")

    for i, claim in enumerate(result.claims, start=1):
        ref = claim.references[0] if claim.references else None
        print(f"  {i}. {claim.subject} -> {claim.attribute} = {claim.value}")
        if ref:
            print(
                f"     Citation: page={claim.context.get('page_number')} | "
                f"table_id={claim.context.get('table_id')} | "
                f"source_uri={claim.context.get('source_uri')}"
            )
            print(f"     Quote: {ref.evidence_text}")


def main():
    pipeline = ResearchPipeline()
    print(
        f"Initialized Stage 1 ResearchPipeline "
        f"(vector={pipeline.retriever.vector_store.count()}, "
        f"keyword={pipeline.retriever.keyword_store.count()})."
    )

    # 1. Local manual lookup
    q1 = "What is Cali Rectifire based on?"
    _print_result(q1, False, pipeline.research(q1, use_web=False))

    # 2. Absent gear check (should return not established / 0 claims)
    q2 = "Does HX Stomp include a Neural DSP Quad Cortex capture?"
    _print_result(q2, False, pipeline.research(q2, use_web=False))

    # 3. Live web search + ingestion + grounded extraction
    q3 = "NUX Mighty Lite BT MKII amp models based on"
    _print_result(q3, True, pipeline.research(q3, use_web=True, max_web_results=5, max_web_docs=2))


if __name__ == "__main__":
    main()
