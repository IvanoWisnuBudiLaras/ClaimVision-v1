"""Strict external and decision models stored in ClaimState."""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from claimvision.agent.enums import (
    ClaimObject,
    ClaimStatus,
    IssueType,
    ObjectPart,
    RiskFlag,
    Severity,
)
from claimvision.config import (
    MAX_INTERPRETED_PARTS,
    MAX_STATE_ID_CHARS,
    MAX_STATE_IMAGES,
    MAX_STATE_PATH_CHARS,
    MAX_STATE_TEXT_CHARS,
)

Identifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_STATE_ID_CHARS,
        pattern=r"^[A-Za-z0-9_-]+$",
    ),
]
BoundedText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1,
                      max_length=MAX_STATE_TEXT_CHARS),
]
MediaPath = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_STATE_PATH_CHARS
    ),
]


def validate_media_path(value: str) -> str:
    """Accept a normalized relative POSIX path without traversal syntax."""
    parts = value.split("/")
    invalid = (
        value.startswith("/") or "\\" in value or "\x00" in value
        or ":" in parts[0] or any(part in {"", ".", ".."} for part in parts)
    )
    if invalid or PurePosixPath(value).is_absolute():
        raise ValueError("Media path must be a normalized relative POSIX path")
    return value


class ClaimInput(BaseModel):
    """One validated row from claims.csv before any agent processing."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    user_id: Identifier
    image_paths: tuple[MediaPath, ...] = Field(
        min_length=1, max_length=MAX_STATE_IMAGES
    )
    user_claim: BoundedText
    claim_object: ClaimObject

    @field_validator("image_paths")
    @classmethod
    def validate_paths(cls, paths: tuple[str, ...]) -> tuple[str, ...]:
        """Reject traversal, duplicate files, and ambiguous output image IDs."""
        checked = tuple(validate_media_path(path) for path in paths)
        if len(set(checked)) != len(checked):
            raise ValueError("Claim image paths must be unique")
        image_ids = tuple(PurePosixPath(path).stem for path in checked)
        if any(
            re.fullmatch(rf"[A-Za-z0-9_-]{{1,{MAX_STATE_ID_CHARS}}}", image_id)
            is None for image_id in image_ids
        ):
            raise ValueError("Claim image IDs must use safe identifier characters")
        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Claim image IDs must be unique")
        return checked


class UserHistory(BaseModel):
    """Validated historical risk context for one claimant."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    user_id: Identifier
    past_claim_count: int = Field(ge=0)
    accepted_claim_count: int = Field(ge=0)
    manual_review_claim_count: int = Field(ge=0)
    rejected_claim_count: int = Field(ge=0)
    last_90_days_claim_count: int = Field(ge=0)
    history_flags: tuple[RiskFlag, ...] = Field(
        min_length=1, max_length=len(RiskFlag)
    )
    history_summary: BoundedText

    @model_validator(mode="after")
    def validate_counts_and_flags(self) -> Self:
        """Reject impossible disposition totals and contradictory neutral flags."""
        dispositions = (
            self.accepted_claim_count + self.manual_review_claim_count
            + self.rejected_claim_count
        )
        if dispositions > self.past_claim_count:
            raise ValueError("History disposition count exceeds past claims")
        if self.last_90_days_claim_count > self.past_claim_count:
            raise ValueError("Recent claim count exceeds past claims")
        _validate_flags(self.history_flags)
        return self


class EvidenceRequirement(BaseModel):
    """One minimum evidence rule loaded from the reference CSV."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    requirement_id: Identifier
    claim_object: ClaimObject | Literal["all"]
    applies_to: BoundedText
    minimum_image_evidence: BoundedText


class ClaimInterpretation(BaseModel):
    """Structured interpretation of the claimant's natural-language report."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    issue_type: IssueType
    object_parts: tuple[ObjectPart, ...] = Field(
        min_length=1, max_length=MAX_INTERPRETED_PARTS
    )
    summary: BoundedText

    @field_validator("object_parts")
    @classmethod
    def unique_parts(cls, parts: tuple[ObjectPart, ...]) -> tuple[ObjectPart, ...]:
        """Require a deterministic, duplicate-free part list."""
        if len(set(parts)) != len(parts):
            raise ValueError("Interpreted object parts must be unique")
        return parts


class ClaimDecisionDraft(BaseModel):
    """Strict decision candidate before output.csv serialization."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    evidence_standard_met: bool
    evidence_standard_met_reason: BoundedText
    risk_flags: tuple[RiskFlag, ...] = Field(
        min_length=1, max_length=len(RiskFlag)
    )
    issue_type: IssueType
    object_part: ObjectPart
    claim_status: ClaimStatus
    claim_status_justification: BoundedText
    supporting_image_ids: tuple[Identifier, ...] = Field(max_length=MAX_STATE_IMAGES)
    valid_image: bool
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        """Enforce evidence, image, support, and risk consistency."""
        _validate_flags(self.risk_flags)
        if len(set(self.supporting_image_ids)) != len(self.supporting_image_ids):
            raise ValueError("Supporting image IDs must be unique")
        if self.evidence_standard_met and not self.valid_image:
            raise ValueError("Invalid images cannot meet the evidence standard")
        if self.claim_status is not ClaimStatus.NOT_ENOUGH_INFORMATION:
            if not self.evidence_standard_met or not self.supporting_image_ids:
                raise ValueError("A conclusive decision requires supporting evidence")
        return self


def _validate_flags(flags: tuple[RiskFlag, ...]) -> None:
    """Reject duplicate flags or a neutral flag mixed with actual risks."""
    if len(set(flags)) != len(flags):
        raise ValueError("Risk flags must be unique")
    if RiskFlag.NONE in flags and len(flags) != 1:
        raise ValueError("The none risk flag cannot be combined with other flags")
