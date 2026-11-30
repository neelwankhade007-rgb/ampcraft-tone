import hashlib
import json
from collections import defaultdict

from tone_engine.schemas.extraction import (
    TableCandidate,
)


def table_fingerprint(
    candidate: TableCandidate,
) -> str:
    payload = {
        "headers": candidate.headers,
        "rows": candidate.rows,
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def bbox_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])

    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)

    if intersection == 0.0:
        return 0.0

    area_first = (
        (first[2] - first[0]) * (first[3] - first[1])
    )
    area_second = (
        (second[2] - second[0]) * (second[3] - second[1])
    )

    union = area_first + area_second - intersection

    if union <= 0.0:
        return 0.0

    return intersection / union


def group_by_location(
    candidates: list[TableCandidate],
    iou_threshold: float = 0.6,
) -> list[list[TableCandidate]]:

    if not candidates:
        return []

    assigned = [False] * len(candidates)
    groups: list[list[TableCandidate]] = []

    for i, candidate in enumerate(candidates):
        if assigned[i]:
            continue

        group = [candidate]
        assigned[i] = True

        for j in range(i + 1, len(candidates)):
            if assigned[j]:
                continue

            if candidates[j].page_number != candidate.page_number:
                continue

            iou = bbox_iou(candidate.bbox, candidates[j].bbox)

            if iou >= iou_threshold:
                group.append(candidates[j])
                assigned[j] = True

        groups.append(group)

    return groups


def select_consensus_candidate(
    group: list[TableCandidate],
) -> TableCandidate | None:

    if not group:
        return None

    # Group candidates by their content fingerprint.
    fingerprint_groups: dict[str, list[TableCandidate]] = (
        defaultdict(list)
    )

    for candidate in group:
        fp = table_fingerprint(candidate)
        fingerprint_groups[fp].append(candidate)

    # Count distinct strategies per fingerprint,
    # deduplicating strategies with the same name.
    best_fp: str | None = None
    best_count = 0
    tie = False

    for fp, fp_candidates in fingerprint_groups.items():
        distinct_strategies = {
            c.strategy.name for c in fp_candidates
        }
        count = len(distinct_strategies)

        if count > best_count:
            best_count = count
            best_fp = fp
            tie = False
        elif count == best_count and count > 0:
            tie = True

    # Require at least two distinct supporting strategies.
    if best_count < 2:
        return None

    # Reject equally supported conflicting candidates.
    if tie:
        return None

    if best_fp is None:
        return None

    # Return the first candidate with this fingerprint.
    return fingerprint_groups[best_fp][0]


def candidate_to_markdown(
    candidate: TableCandidate,
) -> str:
    def escape_pipe(value: str) -> str:
        return value.replace("|", "\\|")

    header_line = (
        "| "
        + " | ".join(escape_pipe(h) for h in candidate.headers)
        + " |"
    )

    separator_line = (
        "| "
        + " | ".join("---" for _ in candidate.headers)
        + " |"
    )

    row_lines = []
    for row in candidate.rows:
        row_line = (
            "| "
            + " | ".join(escape_pipe(cell) for cell in row)
            + " |"
        )
        row_lines.append(row_line)

    parts = [header_line, separator_line, *row_lines]
    return "\n".join(parts)
