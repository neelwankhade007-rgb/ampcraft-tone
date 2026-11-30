from pathlib import Path

import pymupdf


def main():

    file_path = Path("data/documents/manual.pdf")

    with pymupdf.open(file_path) as document:

        print(f"Total pages: {len(document)}")

        try:
            page_number = int(
                input("Enter page number: ")
            )
        except ValueError:
            print("Invalid page number.")
            return

        if not 1 <= page_number <= len(document):
            print("Invalid page number.")
            return

        page = document[page_number - 1]

        strategies = [
            ("lines", "lines"),
            ("lines_strict", "lines_strict"),
            ("text", "text"),
            ("text", "lines"),
            ("lines", "text"),
        ]

        for vertical, horizontal in strategies:

            print("\n" + "=" * 60)

            print(f"Vertical strategy: {vertical}")
            print(f"Horizontal strategy: {horizontal}")

            try:

                finder = page.find_tables(
                    vertical_strategy=vertical,
                    horizontal_strategy=horizontal,
                )

                print(
                    f"Tables found: {len(finder.tables)}"
                )

                for index, table in enumerate(
                    finder.tables, start=1
                ):

                    print("\n" + "-" * 50)

                    print(f"Table: {index}")
                    print(f"Rows: {table.row_count}")
                    print(f"Columns: {table.col_count}")
                    print(f"Bounding box: {table.bbox}")

                    print("\nHeader:")
                    print(table.header.names)

                    print("\nFirst 8 extracted rows:")

                    rows = table.extract()

                    for row in rows[:8]:
                        print(row)

            except Exception as error:

                print(
                    f"{type(error).__name__}: {error}"
                )


if __name__ == "__main__":
    main()
