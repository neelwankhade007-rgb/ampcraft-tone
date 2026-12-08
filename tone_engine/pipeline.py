from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from tone_engine.extraction import EvidenceExtractor, ExtractionResult
from tone_engine.ingestion.chunker import chunk_document
from tone_engine.ingestion.query_planner import build_song_queries, build_youtube_queries
from tone_engine.ingestion.web_loader import load_web_search_results
from tone_engine.ingestion.web_search import WebSearchResult, search_web
from tone_engine.ingestion.youtube_loader import search_and_load_youtube
from tone_engine.retrieval import HybridRetriever
from tone_engine.schemas.document import ResearchDocument


class WebIngestionTrace(BaseModel):
    queries_run: list[str] = Field(default_factory=list)
    urls_found: list[str] = Field(default_factory=list)
    urls_loaded: list[str] = Field(default_factory=list)
    urls_skipped: list[dict[str, str]] = Field(default_factory=list)
    chunks_ingested: int = 0
    youtube_videos_found: list[dict] = Field(default_factory=list)
    youtube_docs_loaded: list[str] = Field(default_factory=list)
    description_links: list[str] = Field(default_factory=list)


def _build_song_extraction_query(
    song: str,
    artist: str = "",
    target_gear: str = "",
) -> str:
    clean_song = " ".join(song.split())
    clean_artist = " ".join(artist.split())
    clean_gear = " ".join(target_gear.split())
    by_artist = f" by {clean_artist}" if clean_artist else ""
    gear_part = f", or {clean_gear} settings" if clean_gear else ""
    return (
        f"What original guitar rig, amp settings, effects{gear_part} "
        f"are used for '{clean_song}'{by_artist}?"
    )


class ResearchPipeline:
    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        extractor: EvidenceExtractor | None = None,
        search_fn: Callable[..., list[WebSearchResult]] | None = None,
        load_fn: Callable[..., list[ResearchDocument]] | None = None,
        youtube_fn: Callable[..., tuple[list[ResearchDocument], list[Any], list[dict[str, str]]]] | None = None,
    ):
        self.retriever = retriever if retriever is not None else HybridRetriever()
        self.extractor = extractor if extractor is not None else EvidenceExtractor()
        self.search_fn = search_fn if search_fn is not None else search_web
        self.load_fn = load_fn if load_fn is not None else load_web_search_results
        self.youtube_fn = youtube_fn if youtube_fn is not None else search_and_load_youtube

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

    def research_with_trace(
        self,
        query: str = "",
        song: str = "",
        artist: str = "",
        target_gear: str = "",
        mode: str = "manual",
        use_web: bool = False,
        max_web_results: int = 5,
        max_web_docs: int = 3,
        use_youtube: bool = False,
        max_youtube_docs: int = 2,
        top_k: int = 6,
    ) -> dict[str, Any]:
        is_song = (mode == "song") or bool(song.strip())

        if is_song:
            planned_queries = build_song_queries(song, artist, target_gear)
            extraction_query = _build_song_extraction_query(song, artist, target_gear)
            clean_parts = [
                " ".join(part.split())
                for part in (artist, song, target_gear, "guitar rig amp settings")
                if part and part.strip()
            ]
            retrieval_query = " ".join(clean_parts)
            filters: dict[str, Any] | None = {"document_format": ["web_page", "youtube_transcript"]}
        else:
            clean_query = " ".join(query.split())
            if not clean_query:
                raise ValueError("Query must not be empty.")
            planned_queries = [clean_query]
            extraction_query = clean_query
            retrieval_query = clean_query
            filters = None

        trace = WebIngestionTrace(queries_run=planned_queries if use_web else [])

        if use_web:
            unique_results: list[WebSearchResult] = []
            seen_urls: set[str] = set()
            for q in planned_queries:
                for res in self.search_fn(q, max_results=max_web_results) or []:
                    if res.url not in seen_urls:
                        seen_urls.add(res.url)
                        unique_results.append(res)

            trace.urls_found = [res.url for res in unique_results]

            if unique_results:
                loaded_docs = self.load_fn(unique_results, max_docs=max_web_docs) or []
                loaded_urls = [doc.source_uri for doc in loaded_docs]
                loaded_set = set(loaded_urls)
                trace.urls_loaded = loaded_urls

                if len(loaded_docs) < max_web_docs:
                    attempted_urls = trace.urls_found
                else:
                    last_loaded_idx = max(
                        (
                            idx
                            for idx, u in enumerate(trace.urls_found)
                            if u in loaded_set
                        ),
                        default=-1,
                    )
                    attempted_urls = trace.urls_found[: last_loaded_idx + 1]

                trace.urls_skipped = [
                    {"url": u, "reason": "fetch_failed_or_thin_content"}
                    for u in attempted_urls
                    if u not in loaded_set
                ]

                for doc in loaded_docs:
                    if is_song:
                        if song.strip():
                            doc.metadata["song"] = " ".join(song.split())
                        if artist.strip():
                            doc.metadata["artist"] = " ".join(artist.split())
                        if target_gear.strip():
                            doc.metadata["target_gear"] = " ".join(target_gear.split())
                    counts = self.ingest_document(doc)
                    trace.chunks_ingested += counts.get("vector", 0)

        if use_youtube and is_song:
            youtube_queries = build_youtube_queries(song, artist, target_gear)
            trace.queries_run.extend(youtube_queries)

            all_youtube_docs: list[ResearchDocument] = []
            all_videos: list[Any] = []
            all_skipped: list[dict[str, str]] = []
            all_description_links: list[str] = []

            for yt_query in youtube_queries:
                docs, videos, skipped = self.youtube_fn(
                    yt_query, max_results=3, max_docs=max_youtube_docs
                )
                all_youtube_docs.extend(docs)
                all_videos.extend(videos)
                all_skipped.extend(skipped)
                for video in videos:
                    all_description_links.extend(video.description_links)

            # Deduplicate videos by video_id
            seen_video_ids: set[str] = set()
            unique_videos = []
            for video in all_videos:
                if video.video_id not in seen_video_ids:
                    seen_video_ids.add(video.video_id)
                    unique_videos.append(video)

            trace.youtube_videos_found = [
                {"video_id": v.video_id, "title": v.title, "url": v.url, "channel": v.channel}
                for v in unique_videos
            ]
            trace.youtube_docs_loaded = [doc.source_uri for doc in all_youtube_docs]
            trace.description_links = list(dict.fromkeys(all_description_links))

            for doc in all_youtube_docs:
                if song.strip():
                    doc.metadata["song"] = " ".join(song.split())
                if artist.strip():
                    doc.metadata["artist"] = " ".join(artist.split())
                if target_gear.strip():
                    doc.metadata["target_gear"] = " ".join(target_gear.split())
                counts = self.ingest_document(doc)
                trace.chunks_ingested += counts.get("vector", 0)

        chunks = self.retriever.search(retrieval_query, top_k=top_k, filters=filters)
        extraction = self.extractor.extract(extraction_query, chunks)

        return {
            "extraction": extraction,
            "chunks": chunks,
            "trace": trace,
        }
