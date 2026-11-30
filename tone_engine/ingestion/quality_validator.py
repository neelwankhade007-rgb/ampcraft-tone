from .table_parser import (
    get_cells,
    is_separator,
    is_table_row,
)


def validate_table(lines: list[str]) -> list[str]:
    issues: list[str] = []

    if len(lines) < 2:
        return ["Incomplete table."]

    if not is_separator(lines[1]):
        return ["Invalid table separator."]

    header_cells = get_cells(lines[0])
    expected_columns = len(header_cells)

    separator_cells = get_cells(lines[1])
    if len(separator_cells) != expected_columns:
        issues.append("Header and separator column mismatch.")

    for cell in header_cells:
        if "<br" in cell.lower():
            msg = "Multiline or merged table header detected."
            if msg not in issues:
                issues.append(msg)

    for row in lines[2:]:
        if is_table_row(row) and len(get_cells(row)) != expected_columns:
            msg = "Inconsistent column count in table row."
            if msg not in issues:
                issues.append(msg)

    return issues


def inspect_page(text: str) -> list[str]:
    if not text or not text.strip():
        return ["Empty extracted page."]

    issues: list[str] = []

    if "\ufffd" in text:
        issues.append("Corrupted Unicode characters detected.")

    lines = text.splitlines()
    i = 0

    while i < len(lines):
        if is_table_row(lines[i]):
            table_lines: list[str] = []
            while i < len(lines) and is_table_row(lines[i]):
                table_lines.append(lines[i])
                i += 1

            for issue in validate_table(table_lines):
                if issue not in issues:
                    issues.append(issue)
        else:
            i += 1

    return issues
