import pymupdf4llm
from pymupdf4llm.ocr import rapidocr_api

from tone_engine.ingestion.quality_validator import inspect_page


def main():
    file_path = "data/documents/manual.pdf"
    page_number = int(input("Enter page number: "))

    for force_ocr in [False, True]:
        print("\n" + "=" * 60)
        print(f"FORCED OCR: {force_ocr}")

        pages = pymupdf4llm.to_markdown(
            file_path,
            pages=[page_number - 1],
            page_chunks=True,
            show_progress=False,
            use_ocr=True,
            force_ocr=force_ocr,
            ocr_function=rapidocr_api.exec_ocr,
        )

        text = pages[0]["text"].strip() if pages else ""
        issues = inspect_page(text)

        print(f"Quality issues: {issues}")
        print("-" * 60)
        print(text)


if __name__ == "__main__":
    main()
