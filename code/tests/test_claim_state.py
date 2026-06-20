"""ClaimState schema, domain invariant, and checkpoint-boundary tests."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import cast, is_typeddict

import pytest
from pydantic import ValidationError

from claimvision.agent import (
    ClaimDecisionDraft,
    ClaimInput,
    ClaimObject,
    ClaimState,
    ClaimStateValidationError,
    ClaimStatus,
    ImageEvidenceRecord,
    IssueType,
    ObjectPart,
    ProcessingStage,
    RiskFlag,
    Severity,
    UserHistory,
    create_claim_state,
    validate_claim_state,
    validate_stage_transition,
)
from claimvision.config import STATE_SCHEMA_VERSION


def _claim() -> ClaimInput:
    return ClaimInput(
        user_id="user_001",
        image_paths=("images/test/case_001/img_1.jpg",),
        user_claim="The rear bumper was dented overnight.",
        claim_object=ClaimObject.CAR,
    )


def _decision(
    *, part: ObjectPart = ObjectPart.REAR_BUMPER,
    image_ids: tuple[str, ...] = ("img_1",),
) -> ClaimDecisionDraft:
    return ClaimDecisionDraft(
        evidence_standard_met=True,
        evidence_standard_met_reason="The relevant panel is visible.",
        risk_flags=(RiskFlag.NONE,),
        issue_type=IssueType.DENT,
        object_part=part,
        claim_status=ClaimStatus.SUPPORTED,
        claim_status_justification="Image img_1 shows aligned dent evidence.",
        supporting_image_ids=image_ids,
        valid_image=True,
        severity=Severity.MEDIUM,
        confidence=0.9,
    )


def test_claim_state_is_typed_dict_with_fresh_owned_containers() -> None:
    """Each initial state must own its mutable message list independently."""
    assert is_typeddict(ClaimState)
    first = create_claim_state(_claim())
    second = create_claim_state(_claim())
    assert first["schema_version"] == STATE_SCHEMA_VERSION
    assert first["stage"] is ProcessingStage.INGESTED
    assert first["messages"] is not second["messages"]
    assert first["image_evidence"][0].image_id == "img_1"
    validate_claim_state(first)


@pytest.mark.parametrize(
    "path",
    (
        "../secret.jpg",
        "/etc/passwd",
        "images//img.jpg",
        "images/./img.jpg",
        "C:/secret.jpg",
        "images\\img.jpg",
        "images/img.jpg\x00.txt",
    ),
)
def test_claim_input_rejects_unsafe_media_paths(path: str) -> None:
    """CSV-controlled media paths must never escape the configured image root."""
    with pytest.raises(ValidationError, match="relative POSIX path"):
        ClaimInput(
            user_id="user_001",
            image_paths=(path,),
            user_claim="Damage is visible.",
            claim_object=ClaimObject.CAR,
        )


def test_claim_input_rejects_duplicate_paths_and_image_ids() -> None:
    """Supporting-image references must map to exactly one submitted file."""
    base: dict[str, object] = {
        "user_id": "user_001",
        "user_claim": "Damage is visible.",
        "claim_object": ClaimObject.CAR,
    }
    with pytest.raises(ValidationError, match="paths must be unique"):
        ClaimInput.model_validate(
            {**base, "image_paths": ("a/img.jpg", "a/img.jpg")}
        )
    with pytest.raises(ValidationError, match="IDs must be unique"):
        ClaimInput.model_validate(
            {**base, "image_paths": ("a/img.jpg", "b/img.png")}
        )
    with pytest.raises(ValidationError, match="safe identifier"):
        ClaimInput.model_validate(
            {**base, "image_paths": ("a/image with spaces.jpg",)}
        )


def test_external_models_are_strict_frozen_and_forbid_extra_data() -> None:
    """Untrusted checkpoint or CSV coercion cannot alter schema semantics."""
    with pytest.raises(ValidationError):
        ClaimInput.model_validate(
            {
                "user_id": "user_001", "image_paths": ("images/img.jpg",),
                "user_claim": "Damage", "claim_object": "car",
                "extra_field": True,
            }
        )
    claim = _claim()
    with pytest.raises(ValidationError, match="frozen"):
        claim.user_id = "attacker"


def test_history_rejects_impossible_counts_and_neutral_flag_mixture() -> None:
    """Risk context must be internally consistent before routing uses it."""
    values = {
        "user_id": "user_001", "past_claim_count": 1,
        "accepted_claim_count": 2, "manual_review_claim_count": 0,
        "rejected_claim_count": 0, "last_90_days_claim_count": 0,
        "history_flags": (RiskFlag.NONE,), "history_summary": "Low risk.",
    }
    with pytest.raises(ValidationError, match="exceeds past claims"):
        UserHistory.model_validate(values)
    values["accepted_claim_count"] = 1
    values["history_flags"] = (RiskFlag.NONE, RiskFlag.USER_HISTORY_RISK)
    with pytest.raises(ValidationError, match="cannot be combined"):
        UserHistory.model_validate(values)


def test_conclusive_decision_requires_valid_supporting_evidence() -> None:
    """Supported or contradicted outcomes cannot exist without usable evidence."""
    values = _decision().model_dump()
    values["supporting_image_ids"] = ()
    with pytest.raises(ValidationError, match="supporting evidence"):
        ClaimDecisionDraft.model_validate(values)
    values = _decision().model_dump()
    values["valid_image"] = False
    with pytest.raises(ValidationError, match="Invalid images"):
        ClaimDecisionDraft.model_validate(values)


def test_checkpoint_validation_rejects_cross_record_references() -> None:
    """Restored state cannot attach another user or unsubmitted image."""
    state = create_claim_state(_claim())
    state["decision"] = _decision(image_ids=("unknown",))
    with pytest.raises(ClaimStateValidationError, match="unknown image"):
        validate_claim_state(state)
    state["decision"] = _decision(part=ObjectPart.SCREEN)
    with pytest.raises(ClaimStateValidationError, match="another object"):
        validate_claim_state(state)
    invalid = cast(ClaimState, {**state, "schema_version": 999})
    with pytest.raises(ClaimStateValidationError, match="schema version"):
        validate_claim_state(invalid)


def test_stage_transitions_are_forward_only_and_terminal() -> None:
    """Routing must not reopen completed claims or regress a checkpoint."""
    validate_stage_transition(ProcessingStage.INGESTED,
                              ProcessingStage.MEDIA_ANALYZED)
    validate_stage_transition(ProcessingStage.REASONED, ProcessingStage.FAILED)
    with pytest.raises(ClaimStateValidationError, match="backward"):
        validate_stage_transition(ProcessingStage.REASONED,
                                  ProcessingStage.HISTORY_CHECKED)
    with pytest.raises(ClaimStateValidationError, match="terminal"):
        validate_stage_transition(ProcessingStage.DECIDED,
                                  ProcessingStage.FAILED)


def test_runtime_evidence_is_slotted_and_frozen() -> None:
    """Concrete runtime records cannot gain attributes or mutate after merging."""
    record = ImageEvidenceRecord("img_1", "images/img_1.jpg")
    assert not hasattr(record, "__dict__")
    with pytest.raises(FrozenInstanceError):
        _set_image_id(record)


def _set_image_id(record: object) -> None:
    setattr(record, "image_id", "changed")  # noqa: B010
