"""Stage, confidence, risk, loop, and route-injection router tests."""

from __future__ import annotations

from typing import cast

import pytest

from claimvision.agent import (
    AgentRouter,
    ClaimDecisionDraft,
    ClaimInput,
    ClaimInterpretation,
    ClaimObject,
    ClaimState,
    ClaimStateValidationError,
    ClaimStatus,
    EvidenceRequirement,
    IssueType,
    ObjectPart,
    ProcessingStage,
    RiskFlag,
    RouteDecision,
    RouteReason,
    RouterPolicy,
    RouteTarget,
    Severity,
    create_claim_state,
)


def _decision(
    confidence: float = 0.9,
    risks: tuple[RiskFlag, ...] = (RiskFlag.NONE,),
) -> ClaimDecisionDraft:
    return ClaimDecisionDraft(
        evidence_standard_met=True,
        evidence_standard_met_reason="The bumper is visible.",
        risk_flags=risks,
        issue_type=IssueType.DENT,
        object_part=ObjectPart.REAR_BUMPER,
        claim_status=ClaimStatus.SUPPORTED,
        claim_status_justification="Image img_1 supports the reported dent.",
        supporting_image_ids=("img_1",),
        valid_image=True,
        severity=Severity.MEDIUM,
        confidence=confidence,
    )


def _state(
    stage: ProcessingStage,
    decision: ClaimDecisionDraft | None = None,
    *,
    iterations: int = 0,
    reflections: int = 0,
    risks: tuple[RiskFlag, ...] = (RiskFlag.NONE,),
) -> ClaimState:
    claim = ClaimInput(
        user_id="user_001",
        image_paths=("images/img_1.jpg",),
        user_claim="The rear bumper has a dent.",
        claim_object=ClaimObject.CAR,
    )
    state = create_claim_state(claim)
    state["interpretation"] = ClaimInterpretation(
        issue_type=IssueType.DENT,
        object_parts=(ObjectPart.REAR_BUMPER,),
        summary="Reported bumper dent.",
    )
    state["requirements"] = (EvidenceRequirement(
        requirement_id="car_damage", claim_object=ClaimObject.CAR,
        applies_to="dent", minimum_image_evidence="One clear image.",
    ),)
    state["stage"] = stage
    state["decision"] = decision
    state["iteration_count"] = iterations
    state["reflection_count"] = reflections
    state["risk_flags"] = risks
    return state


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        (ProcessingStage.INGESTED, RouteTarget.LOAD_CONTEXT),
        (ProcessingStage.CONTEXT_LOADED, RouteTarget.ANALYZE_MEDIA),
        (ProcessingStage.MEDIA_ANALYZED, RouteTarget.CHECK_EVIDENCE),
        (ProcessingStage.EVIDENCE_CHECKED, RouteTarget.CHECK_HISTORY),
        (ProcessingStage.HISTORY_CHECKED, RouteTarget.RETRIEVE_CASES),
        (ProcessingStage.CASES_RETRIEVED, RouteTarget.REASON),
    ],
)
def test_stage_resume_routes_are_complete_and_monotonic(
    stage: ProcessingStage, expected: RouteTarget
) -> None:
    """Every non-decision checkpoint stage should resume at its next owner."""
    result = AgentRouter().decide(_state(stage))
    assert result.target is expected
    assert result.reason is RouteReason.STAGE_PROGRESS


@pytest.mark.parametrize(
    "stage", (ProcessingStage.DECIDED, ProcessingStage.FAILED)
)
def test_terminal_stages_route_to_langgraph_end(stage: ProcessingStage) -> None:
    """Completed and failed checkpoints must never reopen processing."""
    decision = _decision() if stage is ProcessingStage.DECIDED else None
    result = AgentRouter().decide(_state(stage, decision))
    assert result.target is RouteTarget.END
    assert AgentRouter().route(_state(stage, decision)) == "__end__"


def test_high_confidence_finalizes_and_low_confidence_reflects() -> None:
    """Confidence threshold should produce deterministic divergent routes."""
    router = AgentRouter(RouterPolicy(confidence_threshold=0.75))
    high = router.decide(_state(ProcessingStage.REASONED, _decision(0.75)))
    low = router.decide(_state(ProcessingStage.REASONED, _decision(0.74)))
    assert (high.target, high.reason) == (
        RouteTarget.FINALIZE, RouteReason.CONFIDENT_DECISION,
    )
    assert (low.target, low.reason) == (
        RouteTarget.REFLECT, RouteReason.LOW_CONFIDENCE,
    )


def test_critical_risk_requires_one_review_but_can_still_finalize() -> None:
    """Risk flags trigger scrutiny without silently replacing the model decision."""
    decision = _decision(0.95, (RiskFlag.MANUAL_REVIEW_REQUIRED,))
    first = AgentRouter().decide(_state(ProcessingStage.REASONED, decision))
    reviewed = AgentRouter().decide(
        _state(ProcessingStage.REFLECTED, decision, reflections=1)
    )
    assert first.target is RouteTarget.REFLECT
    assert first.reason is RouteReason.RISK_REVIEW_REQUIRED
    assert reviewed.target is RouteTarget.FINALIZE


def test_state_level_critical_risk_also_forces_review() -> None:
    """A reasoning draft cannot erase a risk found by deterministic tools."""
    state = _state(
        ProcessingStage.REASONED,
        _decision(),
        risks=(RiskFlag.POSSIBLE_MANIPULATION,),
    )
    assert AgentRouter().decide(state).target is RouteTarget.REFLECT


def test_missing_or_invalid_decision_fails_closed_to_fallback() -> None:
    """Missing and forged confidence values must never reach finalization."""
    missing = AgentRouter().decide(_state(ProcessingStage.REASONED))
    forged = _decision().model_copy(update={"confidence": float("nan")})
    invalid = AgentRouter().decide(_state(ProcessingStage.REASONED, forged))
    assert missing.reason is RouteReason.MISSING_DECISION
    assert invalid.reason is RouteReason.INVALID_CONFIDENCE
    assert missing.target is invalid.target is RouteTarget.FALLBACK


def test_loop_limits_force_fallback_without_infinite_reflection() -> None:
    """Iteration and reflection budgets independently terminate uncertain loops."""
    router = AgentRouter(RouterPolicy(max_iterations=4, max_reflections=2))
    iteration = router.decide(_state(
        ProcessingStage.REASONED, _decision(0.1), iterations=4,
    ))
    reflection = router.decide(_state(
        ProcessingStage.REFLECTED, _decision(0.1), reflections=2,
    ))
    pre_reason = router.decide(_state(ProcessingStage.MEDIA_ANALYZED, iterations=4))
    assert iteration.reason is pre_reason.reason is RouteReason.ITERATION_LIMIT
    assert reflection.reason is RouteReason.REFLECTION_EXHAUSTED
    assert {iteration.target, reflection.target, pre_reason.target} == {
        RouteTarget.FALLBACK
    }


def test_route_injection_and_invalid_policy_are_rejected() -> None:
    """Checkpoint strings and mutable policy sets cannot become graph targets."""
    state = cast(ClaimState, {
        **_state(ProcessingStage.INGESTED), "next_node": "attacker_node",
    })
    with pytest.raises(ClaimStateValidationError, match="next node"):
        AgentRouter().decide(state)
    with pytest.raises(ValueError, match="policy"):
        RouterPolicy(confidence_threshold=float("nan"))
    with pytest.raises(ValueError, match="policy"):
        RouterPolicy(critical_risks=cast(frozenset[RiskFlag], {RiskFlag.WRONG_OBJECT}))
    with pytest.raises(TypeError, match="RouterPolicy"):
        AgentRouter(cast(RouterPolicy, object()))
    with pytest.raises(ValueError, match="decision"):
        RouteDecision(cast(RouteTarget, "attacker"), RouteReason.STAGE_PROGRESS)


def test_router_is_pure_and_does_not_mutate_state() -> None:
    """Repeated routing must return equal decisions without changing graph state."""
    state = _state(ProcessingStage.REASONED, _decision())
    before = dict(state)
    router = AgentRouter()
    assert router.decide(state) == router.decide(state)
    assert state == before
