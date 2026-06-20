"""Rate-conscious public search and knowledge extraction."""

from __future__ import annotations

import time
from collections import OrderedDict
from types import TracebackType
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from claimvision.config import MAX_WEB_QUERY_CHARS
from claimvision.learning.errors import (
    WebFetcherClosedError,
    WebInputError,
    WebNetworkError,
    WebResponseError,
    WebRobotsError,
    WebSecurityError,
)
from claimvision.learning.web_http import BoundedHttpClient, Clock, Sleeper
from claimvision.learning.web_models import (
    FetchedKnowledge,
    SearchResult,
    WebFetchPolicy,
)
from claimvision.learning.web_parser import extract_knowledge, parse_search_results
from claimvision.learning.web_security import (
    AddressResolver,
    UrlGuard,
    resolve_public_addresses,
)

_SEARCH_URL = "https://html.duckduckgo.com/html/"
_HTML_TYPES = ("text/html", "application/xhtml+xml")


class WebFetcher:
    """Search and fetch public pages with explicit resource ownership."""

    __slots__ = ("_closed", "_guard", "_http", "_policy", "_robots")

    def __init__(
        self,
        policy: WebFetchPolicy | None = None,
        *,
        resolver: AddressResolver = resolve_public_addresses,
        transport: httpx.BaseTransport | None = None,
        clock: Clock = time.monotonic,
        sleeper: Sleeper = time.sleep,
    ) -> None:
        """Own a bounded transport and robots cache until explicitly closed."""
        self._policy = policy or WebFetchPolicy()
        self._guard = UrlGuard(resolver)
        self._http = BoundedHttpClient(
            self._policy, self._guard, transport=transport, clock=clock, sleeper=sleeper
        )
        self._robots: OrderedDict[str, RobotFileParser | bool] = OrderedDict()
        self._closed = False

    def search(self, query: str) -> tuple[SearchResult, ...]:
        """Return validated public results from DuckDuckGo's HTML endpoint."""
        self._ensure_open()
        clean_query = query.strip() if isinstance(query, str) else ""
        invalid = (
            not clean_query
            or len(clean_query) > MAX_WEB_QUERY_CHARS
            or any(ord(char) < 32 for char in clean_query)
        )
        if invalid:
            raise WebInputError("Search query is invalid")
        _, body, _ = self._http.download(
            _SEARCH_URL,
            method="POST",
            data={"q": clean_query},
            accepted_types=_HTML_TYPES,
        )
        return parse_search_results(
            body, self._guard.validate, self._policy.search_result_limit
        )

    def fetch(self, url: str) -> FetchedKnowledge:
        """Fetch one robots-permitted page and extract bounded readable text."""
        self._ensure_open()
        safe_url = self._guard.validate(url)
        if not self._robots_allowed(safe_url):
            raise WebRobotsError("Remote robots policy does not permit this page")
        final_url, body, _ = self._http.download(safe_url, accepted_types=_HTML_TYPES)
        return extract_knowledge(body, final_url, self._policy.extracted_char_limit)

    def close(self) -> None:
        """Release sockets and robots state idempotently."""
        if self._closed:
            return
        self._closed = True
        self._http.close()
        self._robots.clear()

    def __enter__(self) -> WebFetcher:
        """Return this open owned fetcher."""
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release all owned network resources."""
        self.close()

    def _robots_allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"https://{parts.netloc}"
        cached = self._robots.get(origin)
        if cached is None:
            cached = self._load_robots(origin)
            self._robots[origin] = cached
            while len(self._robots) > self._policy.host_cache_limit:
                self._robots.popitem(last=False)
        else:
            self._robots.move_to_end(origin)
        return (
            cached
            if isinstance(cached, bool)
            else cached.can_fetch(self._policy.user_agent, url)
        )

    def _load_robots(self, origin: str) -> RobotFileParser | bool:
        try:
            final, body, status = self._http.download(
                origin + "/robots.txt",
                accepted_types=("text/plain", "text/html"),
                policy_status=True,
            )
        except (WebNetworkError, WebResponseError, WebSecurityError) as error:
            raise WebRobotsError(
                "Remote robots policy could not be verified"
            ) from error
        if urlsplit(final).netloc != urlsplit(origin).netloc:
            raise WebRobotsError("Cross-origin robots redirect is not trusted")
        if status == 404:
            return True
        if status in (401, 403):
            return False
        parser = RobotFileParser(origin + "/robots.txt")
        parser.parse(body.decode("utf-8", errors="replace").splitlines())
        return parser

    def _ensure_open(self) -> None:
        if self._closed:
            raise WebFetcherClosedError("Closed web fetcher cannot be reused")
