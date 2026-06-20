"""Immutable semantic-retrieval records retained by ClaimState."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from claimvision.agent.enums import ClaimStatus
from claimvision.agent.errors import (
    ClaimStateMergeConflictError,
    ClaimStateValidationError,
)
from claimvision.config import MAX_RETRIEVED_SUMMARY_CHARS, MAX_STATE_ID_CHARS

_IDENTIFIER_PATTERN = re.compile(rf"[A-Za-z0-9_-]{{1,{MAX_STATE_ID_CHARS}}}")


@dataclass(frozen=True, slots=True)
class RetrievedCaseRecord:
    """Bounded semantic-search result retained without source image buffers."""

    case_id: str
    similarity: float
    decision: ClaimStatus
    summary: str

    def __post_init__(self) -> None:
        """Validate identity, finite score, and compact textual context."""
        if _IDENTIFIER_PATTERN.fullmatch(self.case_id) is None:
            raise ClaimStateValidationError("Retrieved case ID is invalid")
        if not 0.0 <= self.similarity <= 1.0:
            raise ClaimStateValidationError("Retrieved similarity is invalid")
        if not self.summary.strip() or len(self.summary) > MAX_RETRIEVED_SUMMARY_CHARS:
            raise ClaimStateValidationError("Retrieved case summary length is invalid")
        if any(ord(character) < 32 for character in self.summary):
            raise ClaimStateValidationError("Retrieved summary has control characters")

    def merge(self, other: RetrievedCaseRecord) -> RetrievedCaseRecord:
        """Keep the strongest score while rejecting inconsistent case metadata."""
        if self.case_id != other.case_id:
            raise ClaimStateMergeConflictError("Retrieved case identities differ")
        if self.decision != other.decision or self.summary != other.summary:
            raise ClaimStateMergeConflictError(
                f"Conflicting metadata for retrieved case {self.case_id}"
            )
        return replace(self, similarity=max(self.similarity, other.similarity))
