"""LangGraph conditional-edge integration for AgentRouter."""

from __future__ import annotations

from typing import cast

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from claimvision.agent import (
    AgentRouter,
    ClaimDecisionDraft,
    ClaimInput,
    ClaimInterpretation,
    ClaimObject,
    ClaimState,
    ClaimStatus,
    EvidenceRequirement,
    IssueType,
    ObjectPart,
    ProcessingStage,
    RiskFlag,
    RouteTarget,
    Severity,
    create_claim_state,
)


def _passthrough(_: ClaimState) -> ClaimState:
    return cast(ClaimState, {})


def _finalize(_: ClaimState) -> ClaimState:
    return cast(ClaimState, {"stage": ProcessingStage.DECIDED})


def _fallback(_: ClaimState) -> ClaimState:
    return cast(ClaimState, {"stage": ProcessingStage.FAILED})


def test_router_drives_real_conditional_edge_to_finalize() -> None:
    """The returned string should match closed LangGraph path-map keys."""
    router = AgentRouter()
    builder = StateGraph(ClaimState)
    builder.add_node("dispatch", RunnableLambda(_passthrough))
    builder.add_node(RouteTarget.FINALIZE.value, RunnableLambda(_finalize))
    builder.add_node(RouteTarget.FALLBACK.value, RunnableLambda(_fallback))
    builder.add_edge(START, "dispatch")
    builder.add_conditional_edges(
        "dispatch",
        router.route,
        {
            RouteTarget.FINALIZE.value: RouteTarget.FINALIZE.value,
            RouteTarget.FALLBACK.value: RouteTarget.FALLBACK.value,
        },
    )
    builder.add_edge(RouteTarget.FINALIZE.value, END)
    builder.add_edge(RouteTarget.FALLBACK.value, END)
    state = _reasoned_state()
    result = cast(ClaimState, builder.compile().invoke(state))
    assert result["stage"] is ProcessingStage.DECIDED


def _reasoned_state() -> ClaimState:
    claim = ClaimInput(
        user_id="user_001", image_paths=("images/img_1.jpg",),
        user_claim="Rear bumper dent.", claim_object=ClaimObject.CAR,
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
    state["stage"] = ProcessingStage.REASONED
    state["decision"] = ClaimDecisionDraft(
        evidence_standard_met=True,
        evidence_standard_met_reason="The panel is visible.",
        risk_flags=(RiskFlag.NONE,),
        issue_type=IssueType.DENT,
        object_part=ObjectPart.REAR_BUMPER,
        claim_status=ClaimStatus.SUPPORTED,
        claim_status_justification="Image img_1 supports the dent.",
        supporting_image_ids=("img_1",),
        valid_image=True,
        severity=Severity.MEDIUM,
        confidence=0.9,
    )
    return state
