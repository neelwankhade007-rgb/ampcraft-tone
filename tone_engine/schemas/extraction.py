from uuid import uuid4

from pydantic import BaseModel, Field


class ExtractionStrategy(BaseModel):
    vertical: str
    horizontal: str

    @property
    def name(self) -> str:
        return f"{self.vertical}:{self.horizontal}"


class TableCandidate(BaseModel):
    candidate_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    page_number: int = Field(ge=1)
    strategy: ExtractionStrategy

    bbox: tuple[float, float, float, float]

    headers: list[str]
    rows: list[list[str]]

    quality_issues: list[str] = Field(
        default_factory=list
    )

    @property
    def column_count(self) -> int:
        return len(self.headers)

    @property
    def row_count(self) -> int:
        return len(self.rows)
