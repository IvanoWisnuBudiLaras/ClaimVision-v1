"""Outbound URL normalization and SSRF protections."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import SplitResult, urlsplit, urlunsplit

from claimvision.config import MAX_STATE_PATH_CHARS
from claimvision.learning.errors import WebNetworkError, WebSecurityError

AddressResolver = Callable[[str, int], tuple[str, ...]]


def resolve_public_addresses(host: str, port: int) -> tuple[str, ...]:
    """Resolve a host without retaining resolver-owned socket structures."""
    try:
        rows = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        raise WebNetworkError("Remote host could not be resolved") from error
    addresses = tuple(dict.fromkeys(str(row[4][0]) for row in rows))
    if not addresses:
        raise WebNetworkError("Remote host resolved to no addresses")
    return addresses


class UrlGuard:
    """Allow only normalized HTTPS URLs resolving exclusively to public IPs."""

    __slots__ = ("_resolver",)

    def __init__(self, resolver: AddressResolver = resolve_public_addresses) -> None:
        """Retain the injected resolver for deterministic validation."""
        self._resolver = resolver

    def validate(self, raw_url: str) -> str:
        """Return a canonical URL or reject unsafe syntax and destinations."""
        invalid = (
            not isinstance(raw_url, str)
            or not raw_url
            or len(raw_url) > MAX_STATE_PATH_CHARS
        )
        if invalid:
            raise WebSecurityError("Remote URL length is invalid")
        try:
            parts = urlsplit(raw_url)
            host = parts.hostname
            port = parts.port
        except ValueError as error:
            raise WebSecurityError("Remote URL syntax is invalid") from error
        self._validate_parts(parts, host, port)
        assert host is not None
        normalized_host = self._normalize_host(host)
        self._validate_addresses(normalized_host)
        netloc = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
        return urlunsplit(("https", netloc, parts.path or "/", parts.query, ""))

    @staticmethod
    def _validate_parts(parts: SplitResult, host: str | None, port: int | None) -> None:
        if parts.scheme.lower() != "https" or not host:
            raise WebSecurityError("Only absolute HTTPS URLs are allowed")
        if parts.username is not None or parts.password is not None:
            raise WebSecurityError("URL credentials are not allowed")
        if port not in (None, 443):
            raise WebSecurityError("Only HTTPS port 443 is allowed")

    @staticmethod
    def _normalize_host(host: str) -> str:
        try:
            normalized = host.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError as error:
            raise WebSecurityError("Remote hostname is invalid") from error
        if not normalized or normalized == "localhost" or normalized.endswith(".local"):
            raise WebSecurityError("Local hostnames are not allowed")
        return normalized

    def _validate_addresses(self, host: str) -> None:
        addresses = self._resolver(host, 443)
        try:
            safe = addresses and all(
                ipaddress.ip_address(value).is_global for value in addresses
            )
        except ValueError as error:
            raise WebSecurityError("Resolver returned an invalid address") from error
        if not safe:
            raise WebSecurityError(
                "Remote host does not resolve exclusively to public addresses"
            )
