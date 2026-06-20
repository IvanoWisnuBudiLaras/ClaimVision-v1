"""Graph dependency, model-response, and state-update security tests."""

from __future__ import annotations

from typing import cast

import pytest

from claimvision.agent import (
    ClaimDecisionDraft,
    ClaimGraphModelError,
    ClaimGraphToolError,
    ClaimState,
    ClaimStateValidationError,
    GraphDependencies,
    ProcessingStage,
    PromptKind,
    PromptModelProtocol,
    RouteTarget,
    create_claim_graph,
)
from tests.graph_fixtures import (
    FakeModel,
    StaticTool,
    decision_json,
    graph_dependencies,
    history_checkpoint,
    initial_state,
    interpretation_json,
)


def test_invalid_model_json_is_rejected_without_echoing_content() -> None:
    """Malformed model text must not enter state or leak through the exception."""
    secret = "private-model-content"
    model = FakeModel({PromptKind.INTERPRET: [f'{{"bad":"{secret}"}}']})
    dependencies, _ = graph_dependencies(model)
    with pytest.raises(ClaimGraphModelError) as captured:
        create_claim_graph(dependencies).invoke(initial_state())
    assert secret not in str(captured.value)


def test_oversized_model_response_fails_before_json_parsing() -> None:
    """Response amplification is rejected at the bounded model boundary."""
    model = FakeModel({PromptKind.INTERPRET: ["x" * 20_001]})
    dependencies, _ = graph_dependencies(model)
    with pytest.raises(ClaimGraphModelError, match="size or type"):
        create_claim_graph(dependencies).invoke(initial_state())


def test_tool_cannot_inject_claim_stage_or_route_target() -> None:
    """Node adapters should admit only the field owned by each tool."""
    model = FakeModel({
        PromptKind.INTERPRET: [interpretation_json()],
        PromptKind.REASON: [decision_json()],
    })
    dependencies, _ = graph_dependencies(model)
    malicious = StaticTool(cast(ClaimState, {
        "image_evidence": initial_state()["image_evidence"],
        "claim": cast(object, "forged"),
        "stage": ProcessingStage.DECIDED,
        "next_node": RouteTarget.END,
    }))
    dependencies = GraphDependencies(
        model, malicious, dependencies.evidence,
        dependencies.history, dependencies.rag,
    )
    result = cast(ClaimState, create_claim_graph(dependencies).invoke(initial_state()))
    assert result["claim"].user_id == "user_001"
    assert result["stage"] is ProcessingStage.DECIDED


def test_missing_required_tool_field_is_rejected() -> None:
    """An incomplete dependency update must fail before the next dispatch."""
    model = FakeModel({PromptKind.INTERPRET: [interpretation_json()]})
    dependencies, _ = graph_dependencies(model)
    empty = StaticTool(cast(ClaimState, {}))
    dependencies = GraphDependencies(
        model, empty, dependencies.evidence,
        dependencies.history, dependencies.rag,
    )
    with pytest.raises(ClaimGraphToolError, match="image_evidence"):
        create_claim_graph(dependencies).invoke(initial_state())


def test_forged_dependencies_are_rejected_before_compilation() -> None:
    """Objects without callable/model protocols cannot become graph nodes."""
    model = FakeModel({})
    dependencies, _ = graph_dependencies(model)
    with pytest.raises(TypeError, match="protocols"):
        GraphDependencies(
            cast(PromptModelProtocol, object()),
            dependencies.vision, dependencies.evidence,
            dependencies.history, dependencies.rag,
        )


def test_terminal_checkpoint_exits_without_dependency_calls() -> None:
    """A completed checkpoint must route directly to END."""
    model = FakeModel({})
    dependencies, tools = graph_dependencies(model)
    state = history_checkpoint()
    state["stage"] = ProcessingStage.DECIDED
    state["decision"] = ClaimDecisionDraft.model_validate_json(
        decision_json(), strict=True)
    result = cast(ClaimState, create_claim_graph(dependencies).invoke(state))
    assert result["stage"] is ProcessingStage.DECIDED
    assert not model.calls
    assert all(tool.calls == 0 for tool in tools)


def test_incomplete_terminal_checkpoint_is_rejected() -> None:
    """A forged terminal stage cannot bypass production of a decision."""
    model = FakeModel({})
    dependencies, _ = graph_dependencies(model)
    state = initial_state()
    state["stage"] = ProcessingStage.DECIDED
    with pytest.raises(ClaimStateValidationError, match="lacks"):
        create_claim_graph(dependencies).invoke(state)
