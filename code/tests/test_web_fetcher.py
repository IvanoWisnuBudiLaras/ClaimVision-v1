"""Bounded HTTP, robots, lifecycle, and rate-control tests."""

from __future__ import annotations

import httpx
import pytest

from claimvision.learning import (
    WebFetcher,
    WebFetcherClosedError,
    WebFetchPolicy,
    WebResponseError,
    WebRobotsError,
    WebSecurityError,
)

_PUBLIC_IP = ("93.184.216.34",)
_HTML_HEADERS = {"content-type": "text/html"}


def _resolver(host: str, port: int) -> tuple[str, ...]:
    assert port == 443
    return ("10.0.0.1",) if host == "private.example" else _PUBLIC_IP


def test_search_uses_post_and_returns_only_safe_results() -> None:
    """Search query encoding and result validation happen before output."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert b"q=rear+dent" in request.read()
        body = b"""
          <div class="result"><a class="result__a"
          href="https://source.example/guide">Guide</a>
          <span class="result__snippet">Evidence</span></div>
          <div class="result"><a class="result__a"
          href="https://private.example/secret">Private</a></div>
        """
        return httpx.Response(200, headers=_HTML_HEADERS, content=body)

    with WebFetcher(
        resolver=_resolver,
        transport=httpx.MockTransport(handler),
        policy=WebFetchPolicy(min_host_delay_seconds=0),
    ) as fetcher:
        results = fetcher.search("rear dent")
    assert [(item.title, item.url) for item in results] == [
        ("Guide", "https://source.example/guide")
    ]


def test_fetch_obeys_robots_extracts_page_and_caches_policy() -> None:
    """A permitted host retrieves robots once and marks extracted text untrusted."""
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/robots.txt":
            body = b"User-agent: *\nAllow: /guide\nDisallow: /private\n"
            return httpx.Response(
                200, headers={"content-type": "text/plain"}, content=body
            )
        body = b"<html><title>Guide</title><main>Inspect dent depth.</main></html>"
        return httpx.Response(200, headers=_HTML_HEADERS, content=body)

    with WebFetcher(
        resolver=_resolver,
        transport=httpx.MockTransport(handler),
        policy=WebFetchPolicy(min_host_delay_seconds=0),
    ) as fetcher:
        first = fetcher.fetch("https://source.example/guide")
        second = fetcher.fetch("https://source.example/guide?part=2")
        with pytest.raises(WebRobotsError):
            fetcher.fetch("https://source.example/private")
    assert first.text == second.text == "Inspect dent depth."
    assert first.untrusted is True
    assert paths.count("/robots.txt") == 1
    assert paths.count("/guide") == 2


@pytest.mark.parametrize("status", (401, 403))
def test_robots_authorization_errors_fail_closed(status: int) -> None:
    """Authorization failures never imply permission to crawl."""
    transport = httpx.MockTransport(lambda request: httpx.Response(status))
    with WebFetcher(resolver=_resolver, transport=transport) as fetcher:
        with pytest.raises(WebRobotsError, match="does not permit"):
            fetcher.fetch("https://source.example/guide")


def test_robots_not_found_allows_page() -> None:
    """A conventional robots 404 permits the requested public page."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, headers=_HTML_HEADERS, text="<main>Evidence</main>")

    with WebFetcher(
        resolver=_resolver, transport=httpx.MockTransport(handler)
    ) as fetcher:
        assert fetcher.fetch("https://source.example/guide").text == "Evidence"


def test_private_redirect_is_rejected_before_second_request() -> None:
    """Every redirect is SSRF-validated before the transport can follow it."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"location": "https://private.example/x"})

    with WebFetcher(
        resolver=_resolver, transport=httpx.MockTransport(handler)
    ) as fetcher:
        with pytest.raises(WebSecurityError):
            fetcher.fetch("https://source.example/guide")
    assert calls == 2


@pytest.mark.parametrize(
    ("headers", "body"),
    (
        ({"content-type": "application/json"}, b"{}"),
        ({"content-type": "text/html", "content-length": "65"}, b"small"),
        ({"content-type": "text/html"}, b"x" * 65),
    ),
)
def test_response_contract_and_stream_limit_are_enforced(
    headers: dict[str, str],
    body: bytes,
) -> None:
    """Wrong media types and declared or streamed oversize bodies fail."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, headers=headers, content=body)

    policy = WebFetchPolicy(response_limit_bytes=64, min_host_delay_seconds=0)
    with WebFetcher(
        policy,
        resolver=_resolver,
        transport=httpx.MockTransport(handler),
    ) as fetcher:
        with pytest.raises(WebResponseError):
            fetcher.fetch("https://source.example/guide")


def test_host_delay_and_closed_lifecycle_are_enforced() -> None:
    """Repeated host access sleeps and released clients reject reuse."""
    now = [10.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/html"}, text="<a></a>"
        )

    fetcher = WebFetcher(
        resolver=_resolver,
        transport=httpx.MockTransport(handler),
        clock=lambda: now[0],
        sleeper=sleep,
    )
    fetcher.search("first")
    fetcher.search("second")
    fetcher.close()
    fetcher.close()
    assert sleeps == [1.0]
    with pytest.raises(WebFetcherClosedError):
        fetcher.search("third")
