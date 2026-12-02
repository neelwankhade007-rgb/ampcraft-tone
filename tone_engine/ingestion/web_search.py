from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from urllib.parse import urldefrag, urlparse

from ddgs.exceptions import DDGSException
from pydantic import BaseModel

DEFAULT_BLOCKED_DOMAINS: set[str] = {
    "youtube.com",
    "youtu.be",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "pinterest.com",
}

DEFAULT_BACKENDS: tuple[str, ...] = (
    "yandex",
    "auto",
    "duckduckgo",
    "brave",
    "bing",
)


class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    domain: str


def _normalize_url(url: str) -> str:
    return urldefrag(url.strip()).url


def _extract_domain(url: str) -> str:
    netloc = urlparse(url).netloc.lower().strip()
    if ":" in netloc:
        netloc = netloc.split(":", 1)[0]
    return netloc.removeprefix("www.")


def _is_blocked(domain: str, blocked: set[str]) -> bool:
    if not domain:
        return True
    return domain in blocked or any(domain.endswith(f".{b}") for b in blocked)


def search_web(
    query: str,
    max_results: int = 5,
    blocked_domains: set[str] | None = None,
    backends: Sequence[str] = DEFAULT_BACKENDS,
    timeout: int = 15,
    ddgs_client: Any = None,
) -> list[WebSearchResult]:
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")
    if max_results <= 0:
        return []

    raw_blocked = blocked_domains if blocked_domains is not None else DEFAULT_BLOCKED_DOMAINS
    blocked = {d.lower().removeprefix("www.") for d in raw_blocked}

    cleaned_query = query.strip()
    raw_results: list[dict[str, Any]] = []

    if ddgs_client is not None:
        try:
            raw_results = ddgs_client.text(cleaned_query, max_results=max_results * 2) or []
        except DDGSException:
            return []
    else:
        from ddgs import DDGS

        client = DDGS(timeout=timeout)
        for backend in backends:
            try:
                candidate = (
                    client.text(
                        cleaned_query,
                        max_results=max_results * 2,
                        backend=backend,
                    )
                    or []
                )
            except DDGSException:
                continue
            if candidate:
                raw_results = candidate
                break

    results: list[WebSearchResult] = []
    seen_urls: set[str] = set()

    for item in raw_results:
        raw_url = (item.get("href") or "").strip()
        if not raw_url:
            continue

        url = _normalize_url(raw_url)
        domain = _extract_domain(url)
        if _is_blocked(domain, blocked):
            continue
        if url in seen_urls:
            continue

        seen_urls.add(url)
        title = (item.get("title") or url).strip()
        snippet = (item.get("body") or "").strip()

        results.append(
            WebSearchResult(
                title=title,
                url=url,
                snippet=snippet,
                domain=domain,
            )
        )
        if len(results) >= max_results:
            break

    return results
