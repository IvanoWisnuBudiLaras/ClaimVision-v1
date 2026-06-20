"""Typed fake dependencies shared by ClaimVision graph tests."""

from __future__ import annotations

from typing import cast

from claimvision.agent import (
    ClaimDecisionDraft,
    ClaimInput,
    ClaimInterpretation,
    ClaimObject,
    ClaimState,
    ClaimStatus,
    EvidenceRequirement,
    GraphDependencies,
    IssueType,
    ObjectPart,
    ProcessingStage,
    PromptKind,
    RenderedPrompt,
    RetrievedCaseRecord,
    RiskFlag,
    Severity,
    UserHistory,
    create_claim_state,
)


class FakeModel:
    """Return queued strict JSON responses and retain only prompt kinds."""

    __slots__ = ("calls", "responses")

    def __init__(self, responses: dict[PromptKind, list[str]]) -> None:
        """Copy response queues so tests cannot mutate them externally."""
        self.responses = {kind: list(values) for kind, values in responses.items()}
        self.calls: list[PromptKind] = []

    def generate(self, prompt: RenderedPrompt) -> str:
        """Return the next response associated with the prompt kind."""
        self.calls.append(prompt.kind)
        values = self.responses.get(prompt.kind, [])
        if not values:
            raise AssertionError(f"Unexpected model call: {prompt.kind.value}")
        return values.pop(0)


class StaticTool:
    """Return one fixed partial update and count invocations."""

    __slots__ = ("calls", "update")

    def __init__(self, update: ClaimState) -> None:
        """Borrow one immutable-style update used by the current test."""
        self.update, self.calls = update, 0

    def __call__(self, state: ClaimState) -> ClaimState:
        """Return the configured partial update."""
        assert state["claim"].user_id == "user_001"
        self.calls += 1
        return self.update


class VisionPassthrough:
    """Return current evidence while counting calls and never owning pixels."""

    __slots__ = ("calls",)

    def __init__(self) -> None:
        """Initialize an invocation counter without owning resources."""
        self.calls = 0

    def __call__(self, state: ClaimState) -> ClaimState:
        """Return current immutable image records unchanged."""
        self.calls += 1
        return cast(ClaimState, {"image_evidence": state["image_evidence"]})


def initial_state() -> ClaimState:
    """Return one valid car claim state for graph tests."""
    return create_claim_state(ClaimInput(
        user_id="user_001",
        image_paths=("images/test/case_001/img_1.jpg",),
        user_claim="The rear bumper is dented.",
        claim_object=ClaimObject.CAR,
    ))


def history_checkpoint() -> ClaimState:
    """Return a minimally complete checkpoint after history processing."""
    state = initial_state()
    state["interpretation"] = ClaimInterpretation.model_validate_json(
        interpretation_json(), strict=True)
    state["requirements"] = (
        EvidenceRequirement(
            requirement_id="car_damage", claim_object=ClaimObject.CAR,
            applies_to="dent", minimum_image_evidence="One clear image.",
        ),
    )
    state["stage"] = ProcessingStage.HISTORY_CHECKED
    return state


def interpretation_json() -> str:
    """Return a valid structured claim interpretation response."""
    return ClaimInterpretation(
        issue_type=IssueType.DENT,
        object_parts=(ObjectPart.REAR_BUMPER,),
        summary="Reported rear bumper dent.",
    ).model_dump_json()


def decision_json(
    confidence: float = 0.9,
    risks: tuple[RiskFlag, ...] = (RiskFlag.NONE,),
) -> str:
    """Return one valid model decision response."""
    return ClaimDecisionDraft(
        evidence_standard_met=True,
        evidence_standard_met_reason="The bumper is visible.",
        risk_flags=risks, issue_type=IssueType.DENT,
        object_part=ObjectPart.REAR_BUMPER,
        claim_status=ClaimStatus.SUPPORTED,
        claim_status_justification="Image img_1 supports the dent.",
        supporting_image_ids=("img_1",), valid_image=True,
        severity=Severity.MEDIUM, confidence=confidence,
    ).model_dump_json()


def graph_dependencies(
    model: FakeModel, *, history_risks: tuple[RiskFlag, ...] = (RiskFlag.NONE,),
) -> tuple[
    GraphDependencies,
    tuple[VisionPassthrough, StaticTool, StaticTool, StaticTool],
]:
    """Build a complete borrowed fake dependency set."""
    vision = VisionPassthrough()
    evidence = StaticTool(cast(ClaimState, {"requirements": (
        EvidenceRequirement(
            requirement_id="car_damage", claim_object=ClaimObject.CAR,
            applies_to="dent", minimum_image_evidence="One clear image.",
        ),
    )}))
    history = StaticTool(cast(ClaimState, {
        "history": UserHistory(
            user_id="user_001", past_claim_count=1, accepted_claim_count=1,
            manual_review_claim_count=0, rejected_claim_count=0,
            last_90_days_claim_count=0, history_flags=history_risks,
            history_summary="Stable history.",
        ), "risk_flags": history_risks,
    }))
    rag = StaticTool(cast(ClaimState, {"retrieved_cases": (
        RetrievedCaseRecord(
            "case_001", 0.8, ClaimStatus.SUPPORTED, "Similar bumper dent."),
    )}))
    dependencies = GraphDependencies(model, vision, evidence, history, rag)
    return dependencies, (vision, evidence, history, rag)
