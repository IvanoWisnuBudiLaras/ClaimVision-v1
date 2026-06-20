"""Sanitized model parsing and terminal ClaimState update builders."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from pydantic import BaseModel, ValidationError

from claimvision.agent.enums import (
    ClaimStatus,
    IssueType,
    ObjectPart,
    ProcessingStage,
    RiskFlag,
    Severity,
)
from claimvision.agent.errors import ClaimGraphModelError, ClaimGraphToolError
from claimvision.agent.state import ClaimState
from claimvision.agent.state_models import ClaimDecisionDraft
from claimvision.agent.state_records import StateIssue
from claimvision.config import MAX_STATE_TEXT_CHARS


def parse_model_response[ModelT: BaseModel](
    raw: str, model_type: type[ModelT],
) -> ModelT:
    """Parse one bounded JSON object without exposing invalid response content."""
    if not isinstance(raw, str) or not raw or len(raw) > MAX_STATE_TEXT_CHARS:
        raise ClaimGraphModelError("Model response size or type is invalid")
    try:
        return model_type.model_validate_json(raw, strict=True)
    except ValidationError as error:
        raise ClaimGraphModelError("Model response violates its JSON schema") from error


def required_update[T](update: ClaimState, key: str, expected: type[T]) -> T:
    """Read one allowed tool field while rejecting missing or forged values."""
    value = cast(Mapping[str, object], update).get(key)
    if not isinstance(value, expected):
        raise ClaimGraphToolError(f"Graph tool omitted required {key} update")
    return value


def build_finalize_update(state: ClaimState) -> ClaimState:
    """Merge deterministic risks into the reviewed model decision."""
    decision = state.get("decision")
    if decision is None:
        raise ClaimGraphToolError("Cannot finalize without a decision")
    risks = tuple(dict.fromkeys((*state.get("risk_flags", ()),
                                *decision.risk_flags)))
    concrete = tuple(flag for flag in risks if flag is not RiskFlag.NONE)
    merged = decision.model_copy(
        update={"risk_flags": concrete or (RiskFlag.NONE,)})
    return cast(ClaimState, {
        "decision": merged, "risk_flags": merged.risk_flags,
        "stage": ProcessingStage.DECIDED,
    })


def build_fallback_update(state: ClaimState) -> ClaimState:
    """Build an output-ready conservative decision and auditable issue."""
    decision = _fallback_decision(state)
    issue = StateIssue(
        code="AUTOMATED_REVIEW_FALLBACK", stage=ProcessingStage.DECIDED,
        message="Automated review could not reach a supported conclusion.",
    )
    return cast(ClaimState, {
        "decision": decision, "risk_flags": decision.risk_flags,
        "issues": (issue,), "stage": ProcessingStage.DECIDED,
    })


def _fallback_decision(state: ClaimState) -> ClaimDecisionDraft:
    risks = tuple(flag for flag in state.get("risk_flags", ())
                  if flag is not RiskFlag.NONE)
    risks = tuple(dict.fromkeys((*risks, RiskFlag.MANUAL_REVIEW_REQUIRED)))
    return ClaimDecisionDraft(
        evidence_standard_met=False,
        evidence_standard_met_reason="Evidence could not support a conclusion.",
        risk_flags=risks, issue_type=IssueType.UNKNOWN,
        object_part=ObjectPart.UNKNOWN,
        claim_status=ClaimStatus.NOT_ENOUGH_INFORMATION,
        claim_status_justification="Automated review requires additional evidence.",
        supporting_image_ids=(), valid_image=False,
        severity=Severity.UNKNOWN, confidence=0.0,
    )
