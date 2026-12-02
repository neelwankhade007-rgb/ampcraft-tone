from __future__ import annotations

from collections.abc import Callable

from tone_engine.extraction import EvidenceExtractor, ExtractionResult
from tone_engine.ingestion.chunker import chunk_document
from tone_engine.ingestion.web_loader import load_web_search_results
from tone_engine.ingestion.web_search import WebSearchResult, search_web
from tone_engine.retrieval import HybridRetriever
from tone_engine.schemas.document import ResearchDocument


class ResearchPipeline:
    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        extractor: EvidenceExtractor | None = None,
        search_fn: Callable[..., list[WebSearchResult]] | None = None,
        load_fn: Callable[..., list[ResearchDocument]] | None = None,
    ):
        self.retriever = retriever if retriever is not None else HybridRetriever()
        self.extractor = extractor if extractor is not None else EvidenceExtractor()
        self.search_fn = search_fn if search_fn is not None else search_web
        self.load_fn = load_fn if load_fn is not None else load_web_search_results

    def ingest_document(self, document: ResearchDocument) -> dict[str, int]:
        chunks = chunk_document(document)
        return self.retriever.add_chunks(chunks)

    def research(
        self,
        query: str,
        use_web: bool = True,
        max_web_results: int = 5,
        max_web_docs: int = 2,
        top_k: int = 6,
        filters: dict | None = None,
    ) -> ExtractionResult:
        if use_web:
            results = self.search_fn(query, max_results=max_web_results)
            if results:
                docs = self.load_fn(results, max_docs=max_web_docs)
                for doc in docs:
                    self.ingest_document(doc)

        chunks = self.retriever.search(query, top_k=top_k, filters=filters)
        return self.extractor.extract(query, chunks)
