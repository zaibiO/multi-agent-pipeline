"""Free web search for the research workers (DuckDuckGo via the ddgs package, no API key)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str


def web_search(query: str, max_results: int = 5) -> list[SearchHit]:
    from ddgs import DDGS

    results = DDGS().text(query, max_results=max_results)
    return [SearchHit(title=r.get("title", ""), url=r.get("href", ""), snippet=r.get("body", "")) for r in results]


def format_hits(hits: list[SearchHit]) -> str:
    return "\n\n".join(
        f'<result n="{i}" url="{h.url}">\n{h.title}\n{h.snippet}\n</result>' for i, h in enumerate(hits, start=1)
    )
