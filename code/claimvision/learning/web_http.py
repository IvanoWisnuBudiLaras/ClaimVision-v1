"""Owned streaming HTTP transport with redirect and size enforcement."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from urllib.parse import urljoin, urlsplit

import httpx

from claimvision.learning.errors import WebNetworkError, WebResponseError
from claimvision.learning.web_models import WebFetchPolicy
from claimvision.learning.web_security import UrlGuard

_REDIRECT_CODES = frozenset((301, 302, 303, 307, 308))
_SPECIAL_CODES = frozenset((401, 403, 404))
Clock = Callable[[], float]
Sleeper = Callable[[float], None]


class BoundedHttpClient:
    """Own one HTTP client and enforce all transport resource bounds."""

    __slots__ = ("_client", "_clock", "_guard", "_last_request", "_policy", "_sleep")

    def __init__(
        self,
        policy: WebFetchPolicy,
        guard: UrlGuard,
        *,
        transport: httpx.BaseTransport | None = None,
        clock: Clock = time.monotonic,
        sleeper: Sleeper = time.sleep,
    ) -> None:
        """Create a proxy-independent client with an injected test transport."""
        self._policy, self._guard = policy, guard
        self._clock, self._sleep = clock, sleeper
        self._last_request: OrderedDict[str, float] = OrderedDict()
        self._client = httpx.Client(
            timeout=policy.timeout_seconds,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            headers={"User-Agent": policy.user_agent, "Accept": "text/html"},
        )

    def download(
        self,
        url: str,
        *,
        method: str = "GET",
        data: dict[str, str] | None = None,
        accepted_types: tuple[str, ...],
        policy_status: bool = False,
    ) -> tuple[str, bytes, int]:
        """Stream a response after validating every redirect destination."""
        current = self._guard.validate(url)
        for _ in range(self._policy.redirect_limit + 1):
            response = self._send(current, method, data)
            try:
                if response.status_code in _REDIRECT_CODES:
                    current, method, data = self._redirect(response, current, method)
                    continue
                body = self._read(response, accepted_types, policy_status)
                return current, body, response.status_code
            finally:
                response.close()
        raise WebResponseError("Remote response exceeded the redirect limit")

    def close(self) -> None:
        """Release sockets and timing state idempotently."""
        self._client.close()
        self._last_request.clear()

    def _send(
        self,
        url: str,
        method: str,
        data: dict[str, str] | None,
    ) -> httpx.Response:
        self._throttle(urlsplit(url).hostname or "")
        try:
            request = self._client.build_request(method, url, data=data)
            return self._client.send(request, stream=True)
        except (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.ProtocolError,
        ) as error:
            raise WebNetworkError("Bounded remote request failed") from error

    def _read(
        self,
        response: httpx.Response,
        accepted: tuple[str, ...],
        policy_status: bool,
    ) -> bytes:
        if policy_status and response.status_code in _SPECIAL_CODES:
            return b""
        if not 200 <= response.status_code < 300:
            raise WebResponseError(
                f"Remote server returned HTTP {response.status_code}"
            )
        media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
        if media_type not in accepted:
            raise WebResponseError("Remote response has an unsupported content type")
        self._check_length(response)
        body = bytearray()
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > self._policy.response_limit_bytes:
                raise WebResponseError("Remote response exceeds the byte limit")
            body.extend(chunk)
        return bytes(body)

    def _check_length(self, response: httpx.Response) -> None:
        value = response.headers.get("content-length")
        if value is None:
            return
        try:
            length = int(value)
        except ValueError as error:
            raise WebResponseError("Remote Content-Length is invalid") from error
        if length < 0 or length > self._policy.response_limit_bytes:
            raise WebResponseError("Remote response exceeds the byte limit")

    def _redirect(
        self,
        response: httpx.Response,
        current: str,
        method: str,
    ) -> tuple[str, str, dict[str, str] | None]:
        location = response.headers.get("location")
        if not location:
            raise WebResponseError("Remote redirect has no destination")
        target = self._guard.validate(urljoin(current, location))
        should_get = response.status_code == 303 or (
            response.status_code in (301, 302) and method == "POST"
        )
        return (target, "GET", None) if should_get else (target, method, None)

    def _throttle(self, host: str) -> None:
        now = self._clock()
        previous = self._last_request.get(host)
        if previous is not None:
            wait = self._policy.min_host_delay_seconds - (now - previous)
            if wait > 0:
                self._sleep(wait)
                now = self._clock()
        self._last_request[host] = now
        self._last_request.move_to_end(host)
        while len(self._last_request) > self._policy.host_cache_limit:
            self._last_request.popitem(last=False)
