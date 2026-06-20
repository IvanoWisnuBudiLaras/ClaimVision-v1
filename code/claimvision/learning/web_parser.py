"""Bounded extraction of search results and readable page text."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from urllib.parse import parse_qs, unquote, urlsplit

from bs4 import BeautifulSoup

from claimvision.learning.errors import WebFetchError, WebResponseError
from claimvision.learning.web_models import FetchedKnowledge, SearchResult

_SPACE = re.compile(r"\s+")
_REMOVED_TAGS = ("script", "style", "noscript", "nav", "footer", "form", "svg")


def parse_search_results(
    html: bytes,
    validate_url: Callable[[str], str],
    limit: int,
) -> tuple[SearchResult, ...]:
    """Parse DuckDuckGo HTML while skipping malformed or unsafe targets."""
    soup = BeautifulSoup(html, "html.parser")
    results: list[SearchResult] = []
    seen: set[str] = set()
    for anchor in soup.select("a.result__a"):
        raw_url = _unwrap_search_url(str(anchor.get("href", "")))
        try:
            url = validate_url(raw_url)
        except WebFetchError:
            continue
        if url in seen:
            continue
        title = _clean(anchor.get_text(" ", strip=True))
        if not title:
            continue
        result = anchor.find_parent(class_="result")
        snippet_node = result.select_one(".result__snippet") if result else None
        snippet = _clean(snippet_node.get_text(" ", strip=True)) if snippet_node else ""
        results.append(
            SearchResult(title=title[:1000], url=url, snippet=snippet[:1000])
        )
        seen.add(url)
        if len(results) == limit:
            break
    return tuple(results)


def extract_knowledge(
    html: bytes,
    source_url: str,
    character_limit: int,
) -> FetchedKnowledge:
    """Extract readable text and label it as untrusted remote input."""
    soup = BeautifulSoup(html, "html.parser")
    for node in soup(_REMOVED_TAGS):
        node.decompose()
    title = _clean(soup.title.get_text(" ", strip=True)) if soup.title else ""
    root = soup.find("main") or soup.find("article") or soup.body
    text = _clean(root.get_text(" ", strip=True)) if root else ""
    if not text:
        raise WebResponseError("Remote page contains no readable text")
    truncated = len(text) > character_limit
    return FetchedKnowledge(
        source_url=source_url,
        title=(title or urlsplit(source_url).hostname or "Source")[:1000],
        text=text[:character_limit],
        content_sha256=hashlib.sha256(html).hexdigest(),
        truncated=truncated,
    )


def _unwrap_search_url(url: str) -> str:
    if url.startswith("//"):
        url = "https:" + url
    parts = urlsplit(url)
    if parts.hostname and parts.hostname.endswith("duckduckgo.com"):
        target = parse_qs(parts.query).get("uddg", ("",))[0]
        return unquote(target)
    return url


def _clean(value: str) -> str:
    return _SPACE.sub(" ", value).strip()
