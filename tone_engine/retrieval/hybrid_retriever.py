from __future__ import annotations

from typing import Any

from tone_engine.retrieval.keyword_store import KeywordStore
from tone_engine.retrieval.vector_store import VectorStore
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore | None = None,
        keyword_store: KeywordStore | None = None,
        rrf_k: int = 60,
    ):
        self.vector_store = vector_store if vector_store is not None else VectorStore()
        self.keyword_store = keyword_store if keyword_store is not None else KeywordStore()
        self.rrf_k = rrf_k

    def add_chunks(self, chunks: list[DocumentChunk]) -> dict[str, int]:
        v_count = self.vector_store.add_chunks(chunks)
        k_count = self.keyword_store.add_chunks(chunks)
        return {"vector": v_count, "keyword": k_count}

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict | None = None,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []

        candidate_k = max(top_k * 3, 20)
        vector_results = self.vector_store.search(
            query,
            top_k=candidate_k,
            filters=filters,
        )
        keyword_results = self.keyword_store.search(
            query,
            top_k=candidate_k,
            filters=filters,
        )

        merged: dict[str, dict[str, Any]] = {}

        for res in vector_results:
            cid = res.chunk.chunk_id
            entry = merged.setdefault(
                cid,
                {
                    "chunk": res.chunk,
                    "semantic_score": None,
                    "keyword_score": None,
                    "combined_score": 0.0,
                },
            )
            entry["semantic_score"] = res.semantic_score
            entry["combined_score"] += 1.0 / (self.rrf_k + res.rank)

        for res in keyword_results:
            cid = res.chunk.chunk_id
            entry = merged.setdefault(
                cid,
                {
                    "chunk": res.chunk,
                    "semantic_score": None,
                    "keyword_score": None,
                    "combined_score": 0.0,
                },
            )
            entry["keyword_score"] = res.keyword_score
            entry["combined_score"] += 1.0 / (self.rrf_k + res.rank)

        ranked = sorted(
            merged.values(),
            key=lambda item: item["combined_score"],
            reverse=True,
        )[:top_k]

        return [
            RetrievedChunk(
                chunk=item["chunk"],
                semantic_score=item["semantic_score"],
                keyword_score=item["keyword_score"],
                combined_score=item["combined_score"],
                rank=rank,
            )
            for rank, item in enumerate(ranked, start=1)
        ]

    def clear(self) -> None:
        self.vector_store.clear()
        self.keyword_store.clear()
