"""LangGraph integration test for parallel context and retrieval tools."""

from __future__ import annotations

from typing import cast

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from claimvision.agent import (
    ClaimInput,
    ClaimObject,
    ClaimState,
    ClaimStatus,
    RetrievedCaseRecord,
    create_claim_state,
    validate_claim_state,
)
from claimvision.agent.tools import EvidenceTool, HistoryTool, RagTool
from claimvision.config import PROJECT_ROOT


class _Retriever:
    __slots__ = ()

    def retrieve(
        self, query: str, limit: int
    ) -> tuple[RetrievedCaseRecord, ...]:
        assert query and limit > 0
        return (
            RetrievedCaseRecord(
                "case_001", 0.8, ClaimStatus.SUPPORTED, "Similar bumper dent"
            ),
        )


def test_parallel_tools_merge_into_valid_claim_state() -> None:
    """Callable tools should plug into LangGraph and merge independent updates."""
    evidence = EvidenceTool(PROJECT_ROOT / "dataset/evidence_requirements.csv")
    history = HistoryTool(PROJECT_ROOT / "dataset/user_history.csv")
    rag = RagTool(_Retriever())
    builder = StateGraph(ClaimState)
    builder.add_node("evidence", RunnableLambda(evidence))
    builder.add_node("history", RunnableLambda(history))
    builder.add_node("rag", RunnableLambda(rag))
    for node in ("evidence", "history", "rag"):
        builder.add_edge(START, node)
        builder.add_edge(node, END)
    claim = ClaimInput(
        user_id="user_001",
        image_paths=("images/sample/case_001/img_1.jpg",),
        user_claim="The rear bumper has a dent.",
        claim_object=ClaimObject.CAR,
    )
    result = cast(
        ClaimState, builder.compile().invoke(create_claim_state(claim))
    )
    assert result["history"] is not None
    assert result["requirements"]
    assert result["retrieved_cases"][0].case_id == "case_001"
    validate_claim_state(result)
