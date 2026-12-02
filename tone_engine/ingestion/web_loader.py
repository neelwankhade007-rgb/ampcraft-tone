from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from tone_engine.ingestion.web_search import WebSearchResult
from tone_engine.schemas.document import ResearchDocument
from tone_engine.schemas.enums import DocumentFormat, KnowledgeDomain, SourceType

_MIN_TEXT_LENGTH = 100


def _get_field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def load_web_page(
    url: str,
    domain: KnowledgeDomain = KnowledgeDomain.SONG,
    source_type: SourceType = SourceType.UNKNOWN,
    fetcher: Callable[[str], str | None] | None = None,
    extractor: Callable[[str, str], Any] | None = None,
) -> ResearchDocument | None:
    if fetcher is not None:
        html = fetcher(url)
    else:
        import trafilatura

        html = trafilatura.fetch_url(url)

    if not html or not str(html).strip():
        return None

    if extractor is not None:
        extracted = extractor(html, url)
    else:
        import trafilatura

        extracted = trafilatura.bare_extraction(
            html,
            url=url,
            with_metadata=True,
            include_tables=True,
            include_comments=False,
        )

    if extracted is None:
        return None

    text = (_get_field(extracted, "text") or "").strip()
    if len(text) < _MIN_TEXT_LENGTH:
        return None

    title = (_get_field(extracted, "title") or "").strip() or url
    author = _get_field(extracted, "author")
    date = _get_field(extracted, "date")
    sitename = _get_field(extracted, "sitename")
    netloc = urlparse(url).netloc.lower().removeprefix("www.").strip()

    raw_meta = {
        "author": author,
        "date": date,
        "sitename": sitename,
        "web_domain": netloc or None,
    }
    metadata = {k: v for k, v in raw_meta.items() if v is not None and v != ""}

    return ResearchDocument(
        title=title,
        content=text,
        source_uri=url,
        domain=domain,
        source_type=source_type,
        document_format=DocumentFormat.WEB_PAGE,
        author=author if isinstance(author, str) and author.strip() else None,
        metadata=metadata,
    )


def load_web_search_results(
    results: list[WebSearchResult],
    max_docs: int = 3,
    domain: KnowledgeDomain = KnowledgeDomain.SONG,
    source_type: SourceType = SourceType.UNKNOWN,
    loader: Callable[[str], ResearchDocument | None] | None = None,
) -> list[ResearchDocument]:
    if max_docs <= 0:
        return []

    docs: list[ResearchDocument] = []
    for res in results:
        try:
            doc = (
                loader(res.url)
                if loader is not None
                else load_web_page(res.url, domain=domain, source_type=source_type)
            )
        except Exception:
            continue

        if doc is not None:
            docs.append(doc)
            if len(docs) >= max_docs:
                break

    return docs
