"""Immutable policies and validated outputs for web acquisition."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from claimvision.config import (
    DEFAULT_WEB_CRAWL_DELAY_SECONDS,
    DEFAULT_WEB_REDIRECTS,
    DEFAULT_WEB_RESPONSE_LIMIT_BYTES,
    DEFAULT_WEB_SEARCH_RESULTS,
    DEFAULT_WEB_TIMEOUT_SECONDS,
    MAX_STATE_ISSUE_CHARS,
    MAX_STATE_PATH_CHARS,
    MAX_WEB_EXTRACTED_CHARS,
    MAX_WEB_HOST_CACHE,
    MAX_WEB_SEARCH_RESULTS,
    WEB_USER_AGENT,
)
from claimvision.learning.errors import WebInputError


@dataclass(frozen=True, slots=True)
class WebFetchPolicy:
    """Bound memory, timing, redirects, and retained host state."""

    timeout_seconds: float = DEFAULT_WEB_TIMEOUT_SECONDS
    response_limit_bytes: int = DEFAULT_WEB_RESPONSE_LIMIT_BYTES
    search_result_limit: int = DEFAULT_WEB_SEARCH_RESULTS
    redirect_limit: int = DEFAULT_WEB_REDIRECTS
    min_host_delay_seconds: float = DEFAULT_WEB_CRAWL_DELAY_SECONDS
    extracted_char_limit: int = MAX_WEB_EXTRACTED_CHARS
    host_cache_limit: int = MAX_WEB_HOST_CACHE
    user_agent: str = WEB_USER_AGENT

    def __post_init__(self) -> None:
        """Reject policies that weaken deterministic resource limits."""
        numbers = (self.timeout_seconds, self.min_host_delay_seconds)
        if any(
            isinstance(value, bool) or not math.isfinite(value) for value in numbers
        ):
            raise WebInputError("Web timing values must be finite numbers")
        valid = (
            self.timeout_seconds > 0
            and 1 <= self.response_limit_bytes <= DEFAULT_WEB_RESPONSE_LIMIT_BYTES
            and 1 <= self.search_result_limit <= MAX_WEB_SEARCH_RESULTS
            and 0 <= self.redirect_limit <= DEFAULT_WEB_REDIRECTS
            and self.min_host_delay_seconds >= 0
            and 1 <= self.extracted_char_limit <= MAX_WEB_EXTRACTED_CHARS
            and 1 <= self.host_cache_limit <= MAX_WEB_HOST_CACHE
            and bool(self.user_agent.strip())
        )
        if not valid:
            raise WebInputError("Web policy exceeds its supported resource bounds")


class SearchResult(BaseModel):
    """One validated and normalized search result."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    title: str = Field(min_length=1, max_length=MAX_STATE_ISSUE_CHARS)
    url: str = Field(min_length=1, max_length=MAX_STATE_PATH_CHARS)
    snippet: str = Field(max_length=MAX_STATE_ISSUE_CHARS)


class FetchedKnowledge(BaseModel):
    """Extracted remote text that downstream prompts must treat as untrusted."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    source_url: str = Field(min_length=1, max_length=MAX_STATE_PATH_CHARS)
    title: str = Field(min_length=1, max_length=MAX_STATE_ISSUE_CHARS)
    text: str = Field(min_length=1, max_length=MAX_WEB_EXTRACTED_CHARS)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    truncated: bool
    untrusted: Literal[True] = True
