import re
from dataclasses import dataclass


@dataclass
class MarkdownTable:
    header: str
    separator: str
    rows: list[str]


def is_table_row(line: str) -> bool:
    line = line.strip()
    return len(line) > 1 and line.startswith("|") and line.endswith("|")


def get_cells(line: str) -> list[str]:
    content = line.strip().strip("|")
    cells = re.split(r"(?<!\\)\|", content)
    return [cell.strip() for cell in cells]


def is_separator(line: str) -> bool:
    if not is_table_row(line):
        return False

    cells = get_cells(line)
    if not cells:
        return False

    return all(
        bool(re.fullmatch(r":?-{1,}:?", cell))
        for cell in cells
    )


def parse_table(lines: list[str]) -> MarkdownTable:
    if len(lines) < 2:
        raise ValueError("Table must contain at least a header and separator.")

    if not is_table_row(lines[0]) or not is_separator(lines[1]):
        raise ValueError("Invalid Markdown table header or separator.")

    rows = [
        line.strip()
        for line in lines[2:]
        if is_table_row(line)
    ]

    return MarkdownTable(
        header=lines[0].strip(),
        separator=lines[1].strip(),
        rows=rows,
    )


def split_table(
    table: MarkdownTable,
    max_words: int = 250,
    max_rows: int = 10,
) -> list[str]:
    if max_words <= 0:
        raise ValueError("max_words must be positive.")

    if max_rows <= 0:
        raise ValueError("max_rows must be positive.")

    if not table.rows:
        return [f"{table.header}\n{table.separator}"]

    chunks: list[str] = []
    current_rows: list[str] = []

    for row in table.rows:
        candidate = "\n".join([table.header, table.separator, *current_rows, row])
        word_count = len(candidate.split())

        if current_rows and (len(current_rows) >= max_rows or word_count > max_words):
            chunks.append("\n".join([table.header, table.separator, *current_rows]))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        chunks.append("\n".join([table.header, table.separator, *current_rows]))

    return chunks
