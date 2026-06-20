"""Complete graph workflow, resume, reflection, and fallback tests."""

from __future__ import annotations

from typing import cast

from claimvision.agent import (
    AgentRouter,
    ClaimState,
    ClaimStatus,
    ProcessingStage,
    PromptKind,
    RiskFlag,
    RouterPolicy,
    create_claim_graph,
    validate_claim_state,
)
from tests.graph_fixtures import (
    FakeModel,
    decision_json,
    graph_dependencies,
    history_checkpoint,
    initial_state,
    interpretation_json,
)


def test_complete_graph_reaches_supported_decision() -> None:
    """A confident claim should traverse every stage and terminate once."""
    model = FakeModel({
        PromptKind.INTERPRET: [interpretation_json()],
        PromptKind.REASON: [decision_json()],
    })
    dependencies, tools = graph_dependencies(model)
    result = cast(ClaimState, create_claim_graph(dependencies).invoke(initial_state()))
    assert result["stage"] is ProcessingStage.DECIDED
    assert result["decision"] is not None
    assert result["decision"].claim_status is ClaimStatus.SUPPORTED
    assert result["iteration_count"] == 1
    assert model.calls == [PromptKind.INTERPRET, PromptKind.REASON]
    assert all(tool.calls == 1 for tool in tools)
    validate_claim_state(result)


def test_graph_resumes_from_history_checkpoint_without_replaying_prior_nodes() -> None:
    """Dispatch should continue after the restored stage, not restart ingestion."""
    model = FakeModel({PromptKind.REASON: [decision_json()]})
    dependencies, tools = graph_dependencies(model)
    state = history_checkpoint()
    result = cast(ClaimState, create_claim_graph(dependencies).invoke(state))
    assert result["stage"] is ProcessingStage.DECIDED
    assert model.calls == [PromptKind.REASON]
    assert [tool.calls for tool in tools] == [0, 0, 0, 1]


def test_low_confidence_decision_reflects_then_finalizes() -> None:
    """One corrected reflection should increment both bounded counters."""
    model = FakeModel({
        PromptKind.INTERPRET: [interpretation_json()],
        PromptKind.REASON: [decision_json(0.2)],
        PromptKind.REFLECT: [decision_json(0.9)],
    })
    dependencies, _ = graph_dependencies(model)
    result = cast(ClaimState, create_claim_graph(dependencies).invoke(initial_state()))
    assert result["stage"] is ProcessingStage.DECIDED
    assert result["iteration_count"] == 2
    assert result["reflection_count"] == 1
    assert model.calls[-1] is PromptKind.REFLECT


def test_exhausted_reflection_emits_output_ready_fallback() -> None:
    """Uncertainty must terminate as conservative output instead of looping."""
    model = FakeModel({
        PromptKind.INTERPRET: [interpretation_json()],
        PromptKind.REASON: [decision_json(0.2)],
    })
    dependencies, _ = graph_dependencies(model)
    dependencies = dependencies.__class__(
        dependencies.model, dependencies.vision, dependencies.evidence,
        dependencies.history, dependencies.rag,
        router=AgentRouter(RouterPolicy(
            max_reflections=0, required_risk_reflections=0)),
    )
    result = cast(ClaimState, create_claim_graph(dependencies).invoke(initial_state()))
    decision = result["decision"]
    assert result["stage"] is ProcessingStage.DECIDED
    assert decision is not None
    assert decision.claim_status is ClaimStatus.NOT_ENOUGH_INFORMATION
    assert RiskFlag.MANUAL_REVIEW_REQUIRED in decision.risk_flags
    assert result["issues"][-1].code == "AUTOMATED_REVIEW_FALLBACK"


def test_deterministic_risk_survives_model_reasoning_and_reflection() -> None:
    """A model cannot erase manipulation risk found outside its response."""
    model = FakeModel({
        PromptKind.INTERPRET: [interpretation_json()],
        PromptKind.REASON: [decision_json()],
        PromptKind.REFLECT: [decision_json()],
    })
    dependencies, _ = graph_dependencies(
        model, history_risks=(RiskFlag.POSSIBLE_MANIPULATION,))
    result = cast(ClaimState, create_claim_graph(dependencies).invoke(initial_state()))
    assert result["decision"] is not None
    assert RiskFlag.POSSIBLE_MANIPULATION in result["decision"].risk_flags
    assert result["reflection_count"] == 1
