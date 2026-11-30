from tone_engine.ingestion.geometry_extractor import (
    extract_page_tables,
)
from tone_engine.ingestion.extraction_recovery import (
    candidate_to_markdown,
    group_by_location,
    select_consensus_candidate,
)


def main():
    file_path = "data/documents/manual.pdf"
    page_number = int(
        input("Enter page number: ")
    )

    candidates = extract_page_tables(
        file_path,
        page_number,
    )

    print(
        f"\nTotal candidates: {len(candidates)}"
    )

    groups = group_by_location(candidates)

    print(
        f"Table regions: {len(groups)}"
    )

    for index, group in enumerate(groups, start=1):

        print("\n" + "=" * 60)
        print(f"Table region: {index}")
        print(f"Candidates: {len(group)}")

        strategies = sorted({
            c.strategy.name for c in group
        })
        print("Supporting strategies:")
        for strategy in strategies:
            print(f"    {strategy}")

        selected = select_consensus_candidate(group)

        if selected is None:
            print("\nNo consensus candidate selected.")
            print("Reasons may include:")
            print("  - Fewer than 2 agreeing strategies")
            print("  - Equally supported conflicts")

            for candidate in group:
                print(f"\n  [{candidate.strategy.name}]")
                print(f"  Rows: {candidate.row_count}")
                print(f"  Columns: {candidate.column_count}")
                print(f"  Headers: {candidate.headers}")
                if candidate.quality_issues:
                    print(
                        f"  Issues: {candidate.quality_issues}"
                    )
            continue

        print(f"\nSelected strategy: {selected.strategy.name}")
        print(f"Rows: {selected.row_count}")
        print(f"Columns: {selected.column_count}")
        print(f"Headers: {selected.headers}")

        if selected.quality_issues:
            print(
                f"Quality issues: {selected.quality_issues}"
            )

        markdown = candidate_to_markdown(selected)

        print("\n--- Recovered Markdown ---\n")
        print(markdown)


if __name__ == "__main__":
    main()
