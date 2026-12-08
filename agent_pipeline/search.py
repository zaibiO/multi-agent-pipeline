"""Free web search for the research workers (DuckDuckGo via the ddgs package, no API key)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str


def web_search(query: str, max_results: int = 5, attempts: int = 3, sleep: Callable[[float], None] = time.sleep) -> list[SearchHit]:
    """Search the web, retrying a few times.

    ddgs fans out to whichever search engines respond, and in practice a single
    attempt comes back empty or errors about a third of the time, so retrying is cheap insurance.
    """
    from ddgs import DDGS

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            results = DDGS().text(query, max_results=max_results)
            if results:
                return [SearchHit(title=r.get("title", ""), url=r.get("href", ""), snippet=r.get("body", "")) for r in results]
        except Exception as exc:  # noqa: BLE001 - ddgs raises its own exception types
            last_error = exc
        if attempt < attempts:
            sleep(attempt)
    raise last_error or RuntimeError(f"no search results for {query!r}")


def format_hits(hits: list[SearchHit]) -> str:
    return "\n\n".join(
        f'<result n="{i}" url="{h.url}">\n{h.title}\n{h.snippet}\n</result>' for i, h in enumerate(hits, start=1)
    )
