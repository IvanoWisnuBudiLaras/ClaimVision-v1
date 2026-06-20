"""Strict streaming parser for labeled sample claim cases."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from claimvision.agent.enums import (
    ClaimObject,
    ClaimStatus,
    IssueType,
    ObjectPart,
    RiskFlag,
    Severity,
)
from claimvision.agent.state_models import ClaimInput
from claimvision.agent.tools.csv_loader import read_csv_rows
from claimvision.agent.tools.errors import ToolDatasetError
from claimvision.rag.errors import RagDatasetError
from claimvision.rag.models import SampleClaimCase

SAMPLE_COLUMNS = (
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
    "issue_type", "object_part", "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
)


def load_sample_cases(path: Path) -> Iterator[SampleClaimCase]:
    """Yield validated labeled cases while sanitizing row-level failures."""
    try:
        for row_number, row in read_csv_rows(path, SAMPLE_COLUMNS):
            yield _parse_case(row, row_number)
    except ToolDatasetError as error:
        raise RagDatasetError("Sample claims CSV violates its file contract") from error


def _parse_case(row: dict[str, str], row_number: int) -> SampleClaimCase:
    try:
        claim_object = ClaimObject(row["claim_object"])
        paths = tuple(row["image_paths"].split(";"))
        claim = ClaimInput(
            user_id=row["user_id"], image_paths=paths,
            user_claim=row["user_claim"], claim_object=claim_object,
        )
        image_ids = tuple(PurePosixPath(path).stem for path in paths)
        case_ids = {PurePosixPath(path).parent.name for path in paths}
        if len(case_ids) != 1:
            raise ValueError("Sample images span multiple cases")
        return SampleClaimCase(
            case_id=case_ids.pop(), claim_object=claim.claim_object,
            user_claim=claim.user_claim,
            evidence_standard_met=_parse_bool(row["evidence_standard_met"]),
            evidence_standard_met_reason=row["evidence_standard_met_reason"],
            risk_flags=tuple(RiskFlag(item) for item in row["risk_flags"].split(";")),
            issue_type=IssueType(row["issue_type"]),
            object_part=ObjectPart(row["object_part"]),
            claim_status=ClaimStatus(row["claim_status"]),
            claim_status_justification=row["claim_status_justification"],
            submitted_image_ids=image_ids,
            supporting_image_ids=_support_ids(row["supporting_image_ids"]),
            valid_image=_parse_bool(row["valid_image"]),
            severity=Severity(row["severity"]),
        )
    except (KeyError, ValidationError, ValueError) as error:
        raise RagDatasetError(
            f"Sample claim row {row_number} is invalid"
        ) from error


def _parse_bool(raw: str) -> bool:
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError("Boolean value is not canonical")


def _support_ids(raw: str) -> tuple[str, ...]:
    return () if raw == "none" else tuple(raw.split(";"))
