"""Strict labeled-case and index-report models for local RAG."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from claimvision.agent.enums import (
    ClaimObject,
    ClaimStatus,
    IssueType,
    ObjectPart,
    RiskFlag,
    Severity,
    object_part_matches,
)
from claimvision.agent.state_models import BoundedText, Identifier
from claimvision.config import (
    MAX_RAG_DOCUMENT_CHARS,
    MAX_RETRIEVED_SUMMARY_CHARS,
    MAX_STATE_IMAGES,
)


class SampleClaimCase(BaseModel):
    """One fully validated labeled example without claimant identity."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    case_id: Identifier
    claim_object: ClaimObject
    user_claim: BoundedText
    evidence_standard_met: bool
    evidence_standard_met_reason: BoundedText
    risk_flags: tuple[RiskFlag, ...] = Field(min_length=1, max_length=len(RiskFlag))
    issue_type: IssueType
    object_part: ObjectPart
    claim_status: ClaimStatus
    claim_status_justification: BoundedText
    submitted_image_ids: tuple[Identifier, ...] = Field(
        min_length=1, max_length=MAX_STATE_IMAGES)
    supporting_image_ids: tuple[Identifier, ...] = Field(
        max_length=MAX_STATE_IMAGES)
    valid_image: bool
    severity: Severity

    @model_validator(mode="after")
    def validate_case(self) -> Self:
        """Reject cross-object parts, unknown supports, and mixed neutral risks."""
        if not object_part_matches(self.claim_object, self.object_part):
            raise ValueError("Sample case object part targets another object")
        if not set(self.supporting_image_ids) <= set(self.submitted_image_ids):
            raise ValueError("Sample case references an unknown supporting image")
        if len(set(self.supporting_image_ids)) != len(self.supporting_image_ids):
            raise ValueError("Sample case supporting image IDs contain duplicates")
        if len(set(self.risk_flags)) != len(self.risk_flags):
            raise ValueError("Sample case risk flags contain duplicates")
        if RiskFlag.NONE in self.risk_flags and len(self.risk_flags) != 1:
            raise ValueError("Sample case mixes neutral and concrete risks")
        if len(self.document()) > MAX_RAG_DOCUMENT_CHARS:
            raise ValueError("Sample case document exceeds its limit")
        self.retrieval_summary()
        return self

    def document(self) -> str:
        """Return canonical retrieval text without user IDs or image paths."""
        return json.dumps({
            "claim": self.user_claim,
            "claim_object": self.claim_object.value,
            "evidence_reason": self.evidence_standard_met_reason,
            "issue_type": self.issue_type.value,
            "object_part": self.object_part.value,
            "outcome": self.claim_status.value,
            "outcome_reason": self.claim_status_justification,
            "severity": self.severity.value,
        }, ensure_ascii=True, separators=(",", ":"), sort_keys=True)

    def retrieval_summary(self) -> str:
        """Return a compact bounded result summary retained in agent state."""
        summary = (
            f"{self.claim_object.value} {self.issue_type.value} at "
            f"{self.object_part.value}; {self.claim_status.value}. "
            f"{self.claim_status_justification}"
        )
        if len(summary) > MAX_RETRIEVED_SUMMARY_CHARS:
            raise ValueError("Sample case retrieval summary exceeds its limit")
        return summary


class RetrievalQuery(BaseModel):
    """Strict query emitted by RagTool and consumed by local retrieval."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    claim_object: ClaimObject
    user_claim: BoundedText


@dataclass(frozen=True, slots=True)
class IndexReport:
    """Immutable result of one exact source-to-collection synchronization."""

    source_cases: int
    indexed_cases: int
    deleted_stale_cases: int
    collection_cases: int
    source_sha256: str

    def __post_init__(self) -> None:
        """Reject inconsistent counts and malformed source fingerprints."""
        valid = (
            self.source_cases > 0
            and self.indexed_cases == self.source_cases
            and self.deleted_stale_cases >= 0
            and self.collection_cases == self.source_cases
            and re.fullmatch(r"[0-9a-f]{64}", self.source_sha256) is not None
        )
        if not valid:
            raise ValueError("Index report is inconsistent")
