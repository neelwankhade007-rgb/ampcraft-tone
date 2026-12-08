from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

DEV_UI_DIR = Path(__file__).resolve().parent
ROOT_DIR = DEV_UI_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tone_engine.pipeline import ResearchPipeline, WebIngestionTrace  # noqa: E402
from tone_engine.schemas.document import RetrievedChunk  # noqa: E402


class RetrieveRequest(BaseModel):
    mode: str = "manual"
    query: str = ""
    song: str = ""
    artist: str = ""
    target_gear: str = ""
    top_k: int = Field(default=6, ge=1, le=50)
    use_youtube: bool = False


class ResearchRequest(BaseModel):
    mode: str = "manual"
    query: str = ""
    song: str = ""
    artist: str = ""
    target_gear: str = ""
    use_web: bool = False
    use_youtube: bool = False
    top_k: int = Field(default=6, ge=1, le=50)
    max_web_docs: int = Field(default=3, ge=1, le=10)
    max_youtube_docs: int = Field(default=2, ge=1, le=5)


def _get_stats(pipeline: ResearchPipeline) -> dict[str, int]:
    return {
        "vector_count": pipeline.retriever.vector_store.count(),
        "keyword_count": pipeline.retriever.keyword_store.count(),
    }


def _serialize_chunk(rc: RetrievedChunk) -> dict[str, Any]:
    chunk = rc.chunk
    return {
        "chunk_id": chunk.chunk_id,
        "rank": rc.rank,
        "combined_score": rc.combined_score,
        "semantic_score": rc.semantic_score,
        "keyword_score": rc.keyword_score,
        "page_number": chunk.page_number,
        "table_id": chunk.metadata.get("table_id"),
        "source_uri": chunk.metadata.get("source_uri"),
        "title": chunk.metadata.get("title"),
        "section_title": chunk.section_title,
        "content_type": chunk.metadata.get("content_type"),
        "document_format": chunk.metadata.get("document_format"),
        "text": chunk.text,
    }


def create_app(pipeline: ResearchPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if getattr(fastapi_app.state, "pipeline", None) is None:
            fastapi_app.state.pipeline = (
                pipeline if pipeline is not None else ResearchPipeline()
            )
        yield

    fastapi_app = FastAPI(
        title="AmpCraft-Tone Stage 1 Inspector",
        lifespan=lifespan,
    )

    @fastapi_app.get("/")
    async def index():
        return FileResponse(DEV_UI_DIR / "index.html")

    @fastapi_app.get("/style.css")
    async def stylesheet():
        return FileResponse(DEV_UI_DIR / "style.css", media_type="text/css")

    @fastapi_app.get("/app.js")
    async def script():
        return FileResponse(DEV_UI_DIR / "app.js", media_type="application/javascript")

    @fastapi_app.get("/api/stats")
    async def stats():
        pl: ResearchPipeline = fastapi_app.state.pipeline
        return _get_stats(pl)

    @fastapi_app.post("/api/retrieve")
    async def retrieve(req: RetrieveRequest):
        pl: ResearchPipeline = fastapi_app.state.pipeline
        is_song = (req.mode == "song") or bool(req.song.strip())

        if is_song:
            if not req.song.strip():
                raise HTTPException(status_code=422, detail="Song name must not be empty.")
            clean_parts = [
                " ".join(part.split())
                for part in (req.artist, req.song, req.target_gear, "guitar rig amp settings")
                if part and part.strip()
            ]
            retrieval_query = " ".join(clean_parts)
            formats = ["web_page"]
            if req.use_youtube:
                formats.append("youtube_transcript")
            filters: dict[str, Any] | None = {"document_format": formats}
        else:
            retrieval_query = " ".join(req.query.split())
            if not retrieval_query:
                raise HTTPException(status_code=422, detail="Query must not be empty.")
            filters = None

        chunks = pl.retriever.search(retrieval_query, top_k=req.top_k, filters=filters)
        return {
            "query": retrieval_query,
            "chunks": [_serialize_chunk(c) for c in chunks],
            "trace": WebIngestionTrace().model_dump(),
            "stats": _get_stats(pl),
        }

    @fastapi_app.post("/api/research")
    async def research(req: ResearchRequest):
        pl: ResearchPipeline = fastapi_app.state.pipeline
        try:
            result = pl.research_with_trace(
                query=req.query,
                song=req.song,
                artist=req.artist,
                target_gear=req.target_gear,
                mode=req.mode,
                use_web=req.use_web,
                max_web_docs=req.max_web_docs,
                use_youtube=req.use_youtube,
                max_youtube_docs=req.max_youtube_docs,
                top_k=req.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        trace_data = result["trace"].model_dump()
        return {
            "extraction": result["extraction"].model_dump(),
            "chunks": [_serialize_chunk(c) for c in result["chunks"]],
            "trace": trace_data,
            "web_docs_ingested": len(trace_data["urls_loaded"]),
            "youtube_docs_ingested": len(trace_data["youtube_docs_loaded"]),
            "stats": _get_stats(pl),
        }

    return fastapi_app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
