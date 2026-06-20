"""Typed failures for bounded internet knowledge acquisition."""


class WebFetchError(RuntimeError):
    """Base error for web search and page retrieval."""


class WebInputError(WebFetchError, ValueError):
    """Raised when a query or policy is invalid."""


class WebSecurityError(WebFetchError):
    """Raised when a URL violates outbound network policy."""


class WebNetworkError(WebFetchError):
    """Raised when a bounded HTTP operation fails."""


class WebResponseError(WebFetchError):
    """Raised when a remote response violates its contract."""


class WebRobotsError(WebFetchError):
    """Raised when robots policy cannot safely permit a page."""


class WebFetcherClosedError(WebFetchError):
    """Raised when a released fetcher is reused."""
