"""Controlled knowledge acquisition and self-reflection."""

from claimvision.learning.errors import (
    WebFetcherClosedError,
    WebFetchError,
    WebInputError,
    WebNetworkError,
    WebResponseError,
    WebRobotsError,
    WebSecurityError,
)
from claimvision.learning.web_fetcher import WebFetcher
from claimvision.learning.web_models import (
    FetchedKnowledge,
    SearchResult,
    WebFetchPolicy,
)
from claimvision.learning.web_security import UrlGuard

__all__ = (
    "FetchedKnowledge",
    "SearchResult",
    "UrlGuard",
    "WebFetchError",
    "WebFetchPolicy",
    "WebFetcher",
    "WebFetcherClosedError",
    "WebInputError",
    "WebNetworkError",
    "WebResponseError",
    "WebRobotsError",
    "WebSecurityError",
)
