from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import chromadb

from tone_engine.config import Config
from tone_engine.retrieval.embedder import Embedder
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk

_METADATA_KEYS = (
    "title",
    "source_uri",
    "domain",
    "source_type",
    "document_format",
    "content_type",
    "table_id",
)


def _to_scalar(value: Any) -> str | int | float | bool | None:
    if value is None:
        return None
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _build_chroma_metadata(chunk: DocumentChunk) -> dict[str, str | int | float | bool]:
    raw: dict[str, Any] = {
        "document_id": chunk.document_id,
        "chunk_index": chunk.chunk_index,
        "page_number": chunk.page_number,
        "section_title": chunk.section_title,
    }
    for key in _METADATA_KEYS:
        raw[key] = chunk.metadata.get(key)

    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in raw.items():
        scalar = _to_scalar(value)
        if scalar is not None:
            cleaned[key] = scalar
    return cleaned


class VectorStore:
    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str = "ampcraft_chunks",
        embedder: Embedder | None = None,
    ):
        self.persist_dir = Path(persist_dir) if persist_dir is not None else Config.VECTOR_STORE_DIR
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedder = embedder if embedder is not None else Embedder()

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        eligible = [
            chunk
            for chunk in chunks
            if chunk.metadata.get("eligible_for_indexing", True) is True
        ]
        if not eligible:
            return 0

        texts = [chunk.text for chunk in eligible]
        embeddings = self.embedder.embed_texts(texts)
        ids = [chunk.chunk_id for chunk in eligible]
        metadatas = [_build_chroma_metadata(chunk) for chunk in eligible]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(eligible)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict | None = None,
    ) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0 or top_k <= 0:
            return []

        query_embedding = self.embedder.embed_query(query)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if filters is not None:
            query_kwargs["where"] = filters

        results = self._collection.query(**query_kwargs)

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for rank, (chunk_id, text, meta, distance) in enumerate(
            zip(ids, documents, metadatas, distances),
            start=1,
        ):
            remaining_meta = dict(meta or {})
            document_id = str(remaining_meta.pop("document_id", ""))
            chunk_index = int(remaining_meta.pop("chunk_index", 0))
            page_number = remaining_meta.pop("page_number", None)
            section_title = remaining_meta.pop("section_title", None)

            doc_chunk = DocumentChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text=text,
                chunk_index=chunk_index,
                page_number=page_number,
                section_title=section_title,
                metadata=remaining_meta,
            )
            semantic_score = 1.0 - float(distance)
            retrieved.append(
                RetrievedChunk(
                    chunk=doc_chunk,
                    semantic_score=semantic_score,
                    combined_score=semantic_score,
                    rank=rank,
                )
            )
        return retrieved

    def count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
