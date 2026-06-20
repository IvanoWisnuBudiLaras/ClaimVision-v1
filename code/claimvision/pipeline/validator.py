"""Strict output.csv schema and atomic serialization."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from claimvision.agent.enums import ClaimObject, ClaimStatus, IssueType, ObjectPart, Severity

RiskText = Literal[
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
]


class ClaimOutput(BaseModel):
    """One evaluator-compatible prediction row."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    COLUMNS: ClassVar[tuple[str, ...]] = (
        "user_id", "image_paths", "user_claim", "claim_object",
        "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
        "issue_type", "object_part", "claim_status", "claim_status_justification",
        "supporting_image_ids", "valid_image", "severity",
    )
    user_id: str = Field(min_length=1, max_length=128)
    image_paths: str = Field(min_length=1, max_length=10_000)
    user_claim: str = Field(min_length=1, max_length=20_000)
    claim_object: ClaimObject
    evidence_standard_met: bool
    evidence_standard_met_reason: str = Field(min_length=1, max_length=2_000)
    risk_flags: str = Field(min_length=1, max_length=1_000)
    issue_type: IssueType
    object_part: ObjectPart
    claim_status: ClaimStatus
    claim_status_justification: str = Field(min_length=1, max_length=2_000)
    supporting_image_ids: str = Field(min_length=1, max_length=1_000)
    valid_image: bool
    severity: Severity

    @field_validator("risk_flags")
    @classmethod
    def validate_flags(cls, value: str) -> str:
        """Reject unknown, duplicate, or mixed neutral risk values."""
        values = value.split(";")
        allowed = set(RiskText.__args__)
        if any(item not in allowed for item in values) or len(values) != len(set(values)):
            raise ValueError("Output contains invalid risk flags")
        if "none" in values and len(values) != 1:
            raise ValueError("Neutral risk cannot be combined")
        return value

    def csv_row(self) -> dict[str, str]:
        """Convert booleans and enums to exact evaluator strings."""
        raw = self.model_dump(mode="json")
        raw["evidence_standard_met"] = str(self.evidence_standard_met).lower()
        raw["valid_image"] = str(self.valid_image).lower()
        return {column: str(raw[column]) for column in self.COLUMNS}


def write_outputs_atomic(path: Path, rows: tuple[ClaimOutput, ...]) -> None:
    """Write a complete output file and atomically replace any prior result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=ClaimOutput.COLUMNS)
            writer.writeheader()
            writer.writerows(row.csv_row() for row in rows)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
