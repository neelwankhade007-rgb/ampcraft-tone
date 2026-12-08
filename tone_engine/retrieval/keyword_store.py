from __future__ import annotations

import json
import re
import sqlite3
from enum import Enum
from pathlib import Path
from typing import Any

from tone_engine.config import Config
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk

_ALLOWED_FILTER_KEYS = frozenset(
    {
        "document_id",
        "domain",
        "source_type",
        "document_format",
        "content_type",
        "table_id",
        "page_number",
        "title",
    }
)


def _to_scalar(value: Any) -> str | int | float | bool | None:
    if value is None:
        return None
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _serialize_metadata(metadata: dict[str, Any]) -> str:
    cleaned = {
        key: _to_scalar(value)
        for key, value in metadata.items()
        if _to_scalar(value) is not None
    }
    return json.dumps(cleaned)


def sanitize_fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", query or "")
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def _build_where_clauses(filters: dict | None) -> tuple[list[str], list[Any]]:
    """Build WHERE clauses and params for multi-value filter support."""
    where_clauses = ["chunks_fts MATCH ?"]
    params: list[Any] = []

    if filters:
        for key, value in filters.items():
            if isinstance(value, (list, tuple)):
                # Use IN clause for multi-value filters
                scalar_vals = [_to_scalar(v) for v in value if v is not None]
                if scalar_vals:
                    placeholders = ", ".join("?" for _ in scalar_vals)
                    where_clauses.append(f"c.{key} IN ({placeholders})")
                    params.extend(scalar_vals)
            else:
                scalar = _to_scalar(value)
                if scalar is None:
                    where_clauses.append(f"c.{key} IS NULL")
                else:
                    where_clauses.append(f"c.{key} = ?")
                    params.append(scalar)
    return where_clauses, params


class KeywordStore:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path is not None else Config.KEYWORD_STORE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    section_title TEXT,
                    title TEXT,
                    domain TEXT,
                    source_type TEXT,
                    document_format TEXT,
                    content_type TEXT,
                    table_id TEXT,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(chunks)").fetchall()
            }
            if "document_format" not in cols:
                self._conn.execute(
                    "ALTER TABLE chunks ADD COLUMN document_format TEXT"
                )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(chunk_id UNINDEXED, title, section_title, text)
                """
            )

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        eligible = [
            chunk
            for chunk in chunks
            if chunk.metadata.get("eligible_for_indexing", True) is True
        ]
        if not eligible:
            return 0

        with self._conn:
            for chunk in eligible:
                title = _to_scalar(chunk.metadata.get("title"))
                domain = _to_scalar(chunk.metadata.get("domain"))
                source_type = _to_scalar(chunk.metadata.get("source_type"))
                document_format = _to_scalar(chunk.metadata.get("document_format"))
                content_type = _to_scalar(chunk.metadata.get("content_type"))
                table_id = _to_scalar(chunk.metadata.get("table_id"))
                metadata_json = _serialize_metadata(chunk.metadata)

                self._conn.execute(
                    "DELETE FROM chunks WHERE chunk_id = ?",
                    (chunk.chunk_id,),
                )
                self._conn.execute(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?",
                    (chunk.chunk_id,),
                )
                self._conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id,
                        document_id,
                        chunk_index,
                        page_number,
                        section_title,
                        title,
                        domain,
                        source_type,
                        document_format,
                        content_type,
                        table_id,
                        text,
                        metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.chunk_index,
                        chunk.page_number,
                        chunk.section_title,
                        title,
                        domain,
                        source_type,
                        document_format,
                        content_type,
                        table_id,
                        chunk.text,
                        metadata_json,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, title, section_title, text)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        title or "",
                        chunk.section_title or "",
                        chunk.text,
                    ),
                )

        return len(eligible)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict | None = None,
    ) -> list[RetrievedChunk]:
        if filters:
            for key in filters:
                if key not in _ALLOWED_FILTER_KEYS:
                    raise ValueError(f"Unsupported filter key: {key}")

        fts_query = sanitize_fts_query(query)
        if not fts_query or top_k <= 0 or self.count() == 0:
            return []

        where_clauses, params = _build_where_clauses(filters)
        # The first param is the FTS query
        params = [fts_query] + params
        params.append(top_k)
        sql = f"""
            SELECT c.*, bm25(chunks_fts) AS raw_bm25
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?
        """

        rows = self._conn.execute(sql, params).fetchall()
        retrieved: list[RetrievedChunk] = []
        for rank, row in enumerate(rows, start=1):
            metadata = json.loads(row["metadata_json"])
            doc_chunk = DocumentChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                text=row["text"],
                chunk_index=row["chunk_index"],
                page_number=row["page_number"],
                section_title=row["section_title"],
                metadata=metadata,
            )
            keyword_score = -float(row["raw_bm25"])
            retrieved.append(
                RetrievedChunk(
                    chunk=doc_chunk,
                    keyword_score=keyword_score,
                    combined_score=keyword_score,
                    rank=rank,
                )
            )
        return retrieved

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM chunks_fts")
