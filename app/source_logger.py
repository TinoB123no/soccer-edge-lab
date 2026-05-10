from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel

from app.schemas import SourceSummary


def _to_plain_data(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    return value


def _walk(value: Any) -> Iterator[Any]:
    value = _to_plain_data(value)
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def extract_source_summaries(response: Any) -> list[SourceSummary]:
    sources: list[SourceSummary] = []
    seen_urls: set[str] = set()

    # Avoid serializing the full OpenAI response object; only inspect parsed output
    # items and explicit web-search metadata where useful source URLs live.
    search_space: list[Any] = []
    output = getattr(response, "output", None)
    if output is not None:
        search_space.append(output)
    output_parsed = getattr(response, "output_parsed", None)
    if output_parsed is not None:
        parsed_sources = getattr(output_parsed, "source_summaries", None)
        if parsed_sources is not None:
            search_space.append(parsed_sources)
    if not search_space:
        search_space.append(response)

    for item in _walk(search_space):
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("uri")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        title = item.get("title") or item.get("name")
        date = item.get("date") or item.get("published_at") or item.get("published_date")
        summary = item.get("summary") or item.get("snippet") or "Returned by OpenAI web_search metadata."
        sources.append(
            SourceSummary(
                title=title if isinstance(title, str) else None,
                url=url,
                date=date if isinstance(date, str) else None,
                source_quality_score=0.5,
                recency_score=0.5,
                summary=summary if isinstance(summary, str) else "Returned by OpenAI web_search metadata.",
            )
        )

    return sources


def merge_source_summaries(
    primary: list[SourceSummary],
    supplemental: list[SourceSummary],
    limit: int = 12,
) -> list[SourceSummary]:
    merged: list[SourceSummary] = []
    seen_urls: set[str] = set()

    for source in [*primary, *supplemental]:
        key = source.url or f"{source.title}:{source.summary}"
        if key in seen_urls:
            continue
        seen_urls.add(key)
        merged.append(source)

    merged.sort(key=lambda source: (source.source_quality_score + source.recency_score) / 2, reverse=True)
    return merged[:limit]
