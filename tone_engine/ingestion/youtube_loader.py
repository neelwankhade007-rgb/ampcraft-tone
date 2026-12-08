from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from tone_engine.schemas.document import ResearchDocument
from tone_engine.schemas.enums import DocumentFormat, KnowledgeDomain, SourceType


_NOISY_DOMAINS: tuple[str, ...] = (
    "youtube.com/subscribe",
    "youtube.com/channel",
    "youtube.com/@",
    "youtu.be",
    "instagram.com",
    "twitter.com",
    "x.com",
    "facebook.com",
    "tiktok.com",
    "patreon.com",
    "ko-fi.com",
    "buymeacoffee.com",
    "gofundme.com",
    "paypal.com",
    "discord.gg",
    "discord.com/invite",
    "linktr.ee",
    "linktr.ee/",
    "lnk.bio",
    "beacons.ai",
    "carrd.co",
    "amazon.com",
    "amazon.co.uk",
    "amzn.to",
    "ebay.com",
    "ebay.to",
    "reverb.com",
    "reverb.grsm.io",
    "sweetwater.com",
    "sweetwater.sjv.io",
    "wp.me",
    "guitarcenter.com",
    "thomann.de",
    "zounds.com",
    "musiciansfriend.com",
)

_ALLOWED_DOMAINS: tuple[str, ...] = (
    "dropbox.com",
    "drive.google.com",
    "docs.google.com",
    "patchstorage.com",
    "tonelib.net",
    "github.com",
    "gitlab.com",
    "disk.yandex.ru",
    "bit.ly",
)

_URL_REGEX = re.compile(r"https?://[^\s\"'>)]+", re.IGNORECASE)


class YouTubeVideoResult(BaseModel):
    video_id: str
    title: str
    url: str
    channel: str = ""
    description: str = ""
    description_links: list[str] = Field(default_factory=list)


def extract_description_links(description: str) -> list[str]:
    if not description:
        return []

    raw_urls = _URL_REGEX.findall(description)
    seen: set[str] = set()
    filtered: list[str] = []

    for url in raw_urls:
        url = url.rstrip(".,);]")
        if url in seen:
            continue

        netloc = urlparse(url).netloc.lower().removeprefix("www.")
        is_allowed = any(allowed in netloc for allowed in _ALLOWED_DOMAINS)
        is_noisy = any(noisy in netloc or noisy in url.lower() for noisy in _NOISY_DOMAINS)

        if is_noisy and not is_allowed:
            continue

        seen.add(url)
        filtered.append(url)

    return filtered


def search_youtube_videos(
    query: str,
    max_results: int = 3,
    ydl_client: Any = None,
) -> list[YouTubeVideoResult]:
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")
    if max_results <= 0:
        return []

    if ydl_client is not None:
        ydl = ydl_client
    else:
        import yt_dlp

        ydl = yt_dlp.YoutubeDL(
            {
                "quiet": True,
                "no_warnings": True,
                "extract_flat": False,
                "skip_download": True,
                "ignoreerrors": True,
            }
        )

    search_query = f"ytsearch{max_results}:{query.strip()}"
    info = ydl.extract_info(search_query, download=False)

    if not info or "entries" not in info:
        return []

    results: list[YouTubeVideoResult] = []
    for entry in info["entries"]:
        if not entry:
            continue

        video_id = entry.get("id")
        if not video_id:
            continue

        title = entry.get("title") or video_id
        webpage_url = entry.get("webpage_url") or f"https://www.youtube.com/watch?v={video_id}"
        channel = entry.get("channel") or entry.get("uploader") or ""
        description = entry.get("description") or ""
        description_links = extract_description_links(description)

        results.append(
            YouTubeVideoResult(
                video_id=video_id,
                title=title,
                url=webpage_url,
                channel=channel,
                description=description,
                description_links=description_links,
            )
        )

    return results


def _clean_transcript_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " ".join(lines)


def load_youtube_transcript(
    video: YouTubeVideoResult,
    transcript_api: Any = None,
    languages: tuple[str, ...] = ("en",),
) -> ResearchDocument | None:
    if transcript_api is not None:
        api = transcript_api
    else:
        from youtube_transcript_api import YouTubeTranscriptApi

        api = YouTubeTranscriptApi()

    try:
        fetched = api.fetch(video.video_id, languages=list(languages))
    except Exception:
        return None

    if not fetched:
        return None

    text_parts: list[str] = []
    for item in fetched:
        if hasattr(item, "text"):
            text_parts.append(item.text)
        elif isinstance(item, dict) and "text" in item:
            text_parts.append(item["text"])

    transcript_text = _clean_transcript_text(" ".join(text_parts))
    if len(transcript_text) < 100:
        return None

    description_links_block = ""
    if video.description_links:
        description_links_block = "Description links: " + " | ".join(video.description_links) + "\n\n"

    raw_text = description_links_block + transcript_text

    return ResearchDocument(
        title=video.title,
        content=raw_text,
        source_uri=video.url,
        domain=KnowledgeDomain.SONG,
        source_type=SourceType.UNKNOWN,
        document_format=DocumentFormat.YOUTUBE_TRANSCRIPT,
        author=video.channel if video.channel else None,
        metadata={
            "video_id": video.video_id,
            "channel": video.channel,
            "description_links": video.description_links,
        },
    )


def search_and_load_youtube(
    query: str,
    max_results: int = 3,
    max_docs: int = 2,
    ydl_client: Any = None,
    transcript_api: Any = None,
) -> tuple[list[ResearchDocument], list[YouTubeVideoResult], list[dict[str, str]]]:
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")
    if max_results <= 0 or max_docs <= 0:
        return [], [], []

    videos = search_youtube_videos(query, max_results=max_results, ydl_client=ydl_client)

    docs: list[ResearchDocument] = []
    skipped: list[dict[str, str]] = []

    for video in videos:
        if len(docs) >= max_docs:
            break

        doc = load_youtube_transcript(video, transcript_api=transcript_api)
        if doc is not None:
            docs.append(doc)
        else:
            skipped.append({"url": video.url, "reason": "transcript_unavailable_or_too_short"})

    return docs, videos, skipped
