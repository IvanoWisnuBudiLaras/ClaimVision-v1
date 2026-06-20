"""Runtime validation for state restored from untrusted checkpoints."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from claimvision.agent.enums import (
    ProcessingStage,
    RiskFlag,
    object_part_matches,
)
from claimvision.agent.errors import ClaimStateValidationError
from claimvision.agent.retrieval_records import RetrievedCaseRecord
from claimvision.agent.routing_models import RouteTarget
from claimvision.agent.state_models import (
    ClaimDecisionDraft,
    ClaimInput,
    ClaimInterpretation,
    EvidenceRequirement,
    UserHistory,
)
from claimvision.agent.state_records import (
    ImageEvidenceRecord,
    StateIssue,
)
from claimvision.agent.state_reducers import reduce_messages
from claimvision.config import (
    MAX_STATE_ERRORS,
    MAX_STATE_IMAGES,
    MAX_STATE_MESSAGES,
    MAX_STATE_REQUIREMENTS,
    STATE_SCHEMA_VERSION,
)

if TYPE_CHECKING:
    from claimvision.agent.state import ClaimState

_STAGE_ORDER = tuple(
    stage for stage in ProcessingStage if stage is not ProcessingStage.FAILED
)


def validate_claim_state(state: ClaimState) -> None:
    """Validate a state restored from an untrusted checkpoint boundary."""
    version = state.get("schema_version")
    if type(version) is not int or version != STATE_SCHEMA_VERSION:
        raise ClaimStateValidationError("Claim state schema version is unsupported")
    claim = state.get("claim")
    stage = state.get("stage")
    if not isinstance(claim, ClaimInput) or not isinstance(stage, ProcessingStage):
        raise ClaimStateValidationError("Claim state is missing required typed fields")
    _validate_bounded_collections(state)
    _validate_collection_types(state)
    _validate_claim_context(state, claim)
    _validate_stage_completeness(state)
    _validate_decision_support(state, claim)


def validate_stage_transition(
    current: ProcessingStage, target: ProcessingStage
) -> None:
    """Reject backward transitions and all movement from terminal stages."""
    if current in {ProcessingStage.DECIDED, ProcessingStage.FAILED}:
        raise ClaimStateValidationError("A terminal claim state cannot transition")
    if target is ProcessingStage.FAILED:
        return
    if _STAGE_ORDER.index(target) <= _STAGE_ORDER.index(current):
        raise ClaimStateValidationError("Claim processing stage cannot move backward")


def _validate_bounded_collections(state: ClaimState) -> None:
    checks = (
        (len(state.get("messages", [])), MAX_STATE_MESSAGES, "messages"),
        (len(state.get("image_evidence", ())), MAX_STATE_IMAGES, "image evidence"),
        (len(state.get("issues", ())), MAX_STATE_ERRORS, "issues"),
        (len(state.get("requirements", ())), MAX_STATE_REQUIREMENTS,
         "requirements"),
        (len(state.get("retrieved_cases", ())), MAX_STATE_ERRORS,
         "retrieved cases"),
    )
    if any(size > limit for size, limit, _ in checks):
        label = next(label for size, limit, label in checks if size > limit)
        raise ClaimStateValidationError(f"Claim state {label} exceed their limit")
    for key in ("iteration_count", "reflection_count"):
        value = state.get(key, 0)
        if type(value) is not int or not 0 <= value <= MAX_STATE_MESSAGES:
            raise ClaimStateValidationError(f"Claim state {key} is invalid")


def _validate_collection_types(state: ClaimState) -> None:
    typed_collections = (
        (state.get("image_evidence", ()), ImageEvidenceRecord, "image evidence"),
        (state.get("issues", ()), StateIssue, "issues"),
        (state.get("requirements", ()), EvidenceRequirement, "requirements"),
        (state.get("retrieved_cases", ()), RetrievedCaseRecord,
         "retrieved cases"),
        (state.get("risk_flags", ()), RiskFlag, "risk flags"),
    )
    for values, expected_type, label in typed_collections:
        if any(not isinstance(value, expected_type) for value in values):
            raise ClaimStateValidationError(f"Claim state {label} have invalid types")
    _validate_scalar_types(state)


def _validate_scalar_types(state: ClaimState) -> None:
    optional_models = (
        (state.get("history"), UserHistory, "history"),
        (state.get("interpretation"), ClaimInterpretation, "interpretation"),
        (state.get("decision"), ClaimDecisionDraft, "decision"),
    )
    if any(value is not None and not isinstance(value, expected)
           for value, expected, _ in optional_models):
        label = next(label for value, expected, label in optional_models
                     if value is not None and not isinstance(value, expected))
        raise ClaimStateValidationError(f"Claim state {label} has an invalid type")
    next_node = state.get("next_node")
    if next_node is not None and not isinstance(next_node, RouteTarget):
        raise ClaimStateValidationError("Claim state next node is invalid")
    reduce_messages([], state.get("messages", []))


def _validate_claim_context(state: ClaimState, claim: ClaimInput) -> None:
    expected = {(PurePosixPath(path).stem, path) for path in claim.image_paths}
    records = state.get("image_evidence", ())
    actual = {record.identity for record in records}
    if actual != expected or len(records) != len(actual):
        raise ClaimStateValidationError("Image evidence does not match claim input")
    history = state.get("history")
    if history is not None and history.user_id != claim.user_id:
        raise ClaimStateValidationError("User history belongs to another claimant")
    requirements = state.get("requirements", ())
    if any(rule.claim_object not in {"all", claim.claim_object}
           for rule in requirements):
        raise ClaimStateValidationError("Evidence requirement targets another object")
    if len({rule.requirement_id for rule in requirements}) != len(requirements):
        raise ClaimStateValidationError("Evidence requirements contain duplicates")
    _validate_risk_flags(state.get("risk_flags", ()))


def _validate_risk_flags(flags: tuple[RiskFlag, ...]) -> None:
    if not flags or len(set(flags)) != len(flags):
        raise ClaimStateValidationError("Claim state risk flags are not canonical")
    if RiskFlag.NONE in flags and len(flags) != 1:
        raise ClaimStateValidationError("Neutral and concrete risks cannot be mixed")


def _validate_decision_support(state: ClaimState, claim: ClaimInput) -> None:
    interpretation = state.get("interpretation")
    if interpretation is not None and any(
        not object_part_matches(claim.claim_object, part)
        for part in interpretation.object_parts
    ):
        raise ClaimStateValidationError(
            "Claim interpretation targets another object type"
        )
    decision = state.get("decision")
    if decision is None:
        return
    image_ids = {PurePosixPath(path).stem for path in claim.image_paths}
    if not set(decision.supporting_image_ids) <= image_ids:
        raise ClaimStateValidationError("Decision references an unknown image ID")
    if not object_part_matches(claim.claim_object, decision.object_part):
        raise ClaimStateValidationError("Decision part targets another object type")


def _validate_stage_completeness(state: ClaimState) -> None:
    """Require artifacts owned by every completed checkpoint stage."""
    stage = state["stage"]
    if stage is ProcessingStage.FAILED:
        return
    position = _STAGE_ORDER.index(stage)
    context_position = _STAGE_ORDER.index(ProcessingStage.CONTEXT_LOADED)
    evidence_position = _STAGE_ORDER.index(ProcessingStage.EVIDENCE_CHECKED)
    if position >= context_position and state.get("interpretation") is None:
        raise ClaimStateValidationError("Completed context stage lacks interpretation")
    if position >= evidence_position and not state.get("requirements"):
        raise ClaimStateValidationError("Completed evidence stage lacks requirements")
    if stage is ProcessingStage.DECIDED and state.get("decision") is None:
        raise ClaimStateValidationError("Decided stage lacks a decision")
