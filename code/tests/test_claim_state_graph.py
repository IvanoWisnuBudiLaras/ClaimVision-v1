"""Runtime LangGraph integration and hostile checkpoint validation tests."""

from __future__ import annotations

from typing import cast

import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from claimvision.agent import (
    ClaimInput,
    ClaimObject,
    ClaimState,
    ClaimStateLimitError,
    ClaimStateValidationError,
    ProcessingStage,
    StateIssue,
    create_claim_state,
    validate_claim_state,
)


def _claim() -> ClaimInput:
    return ClaimInput(
        user_id="user_001",
        image_paths=("images/img_1.jpg",),
        user_claim="The bumper has a dent.",
        claim_object=ClaimObject.CAR,
    )


def _left(_: ClaimState) -> ClaimState:
    return cast(ClaimState, {
        "issues": (
            StateIssue(
                "LEFT_BRANCH", ProcessingStage.MEDIA_ANALYZED, "Left complete"
            ),
        )
    })


def _right(_: ClaimState) -> ClaimState:
    return cast(ClaimState, {
        "issues": (
            StateIssue(
                "RIGHT_BRANCH", ProcessingStage.MEDIA_ANALYZED, "Right complete"
            ),
        )
    })


def test_state_graph_applies_parallel_annotated_reducer() -> None:
    """LangGraph must discover and apply the ClaimState issue reducer."""
    builder = StateGraph(ClaimState)
    builder.add_node("left", RunnableLambda(_left))
    builder.add_node("right", RunnableLambda(_right))
    builder.add_edge(START, "left")
    builder.add_edge(START, "right")
    builder.add_edge("left", END)
    builder.add_edge("right", END)
    result = cast(ClaimState, builder.compile().invoke(create_claim_state(_claim())))
    assert {issue.code for issue in result["issues"]} == {
        "LEFT_BRANCH", "RIGHT_BRANCH",
    }
    validate_claim_state(result)


def test_checkpoint_rejects_forged_collection_item_types() -> None:
    """TypedDict annotations must not be trusted after JSON deserialization."""
    state = create_claim_state(_claim())
    forged = cast(ClaimState, {**state, "image_evidence": ({"image_id": "x"},)})
    with pytest.raises(ClaimStateValidationError, match="invalid types"):
        validate_claim_state(forged)
    forged = cast(ClaimState, {**state, "messages": [{"content": "fake"}]})
    with pytest.raises(ClaimStateLimitError, match="Only text LangChain messages"):
        validate_claim_state(forged)


def test_checkpoint_rejects_duplicate_evidence_and_boolean_version() -> None:
    """Set comparison cannot mask duplicate records or bool-as-int versions."""
    state = create_claim_state(_claim())
    record = state["image_evidence"][0]
    duplicate = cast(
        ClaimState, {**state, "image_evidence": (record, record)}
    )
    with pytest.raises(ClaimStateValidationError, match="does not match"):
        validate_claim_state(duplicate)
    forged_version = cast(ClaimState, {**state, "schema_version": True})
    with pytest.raises(ClaimStateValidationError, match="schema version"):
        validate_claim_state(forged_version)
