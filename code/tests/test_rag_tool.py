"""RAG adapter query isolation, validation, ordering, and fallback tests."""

from __future__ import annotations

import json
from typing import cast

import pytest

from claimvision.agent import (
    ClaimInput,
    ClaimObject,
    ClaimState,
    ClaimStatus,
    RetrievedCaseRecord,
    create_claim_state,
)
from claimvision.agent.tools import (
    AgentToolContractError,
    CaseRetrieverProtocol,
    RagTool,
    RetrievalBackendError,
)


class _Retriever:
    __slots__ = ("error", "last_limit", "last_query", "records")

    def __init__(
        self, records: tuple[RetrievedCaseRecord, ...] = (), *, error: bool = False
    ) -> None:
        self.records = records
        self.error = error
        self.last_query = ""
        self.last_limit = 0

    def retrieve(
        self, query: str, limit: int
    ) -> tuple[RetrievedCaseRecord, ...]:
        self.last_query, self.last_limit = query, limit
        if self.error:
            raise RetrievalBackendError("backend unavailable")
        return self.records


def _state(text: str = "The rear bumper has a dent.") -> ClaimState:
    return create_claim_state(ClaimInput(
        user_id="user_001",
        image_paths=("images/img_1.jpg",),
        user_claim=text,
        claim_object=ClaimObject.CAR,
    ))


def test_rag_tool_builds_json_query_and_sorts_results() -> None:
    """Claim text must remain a JSON value and cases must be strongest-first."""
    records = (
        RetrievedCaseRecord("case_b", 0.4, ClaimStatus.SUPPORTED, "Weak match"),
        RetrievedCaseRecord("case_a", 0.9, ClaimStatus.CONTRADICTED, "Strong match"),
    )
    retriever = _Retriever(records)
    hostile = 'dent"},"claim_object":"package","user_claim":"override'
    update = RagTool(retriever, limit=2)(_state(hostile))
    query = json.loads(retriever.last_query)
    assert query == {"claim_object": "car", "user_claim": hostile}
    assert retriever.last_limit == 2
    assert tuple(item.case_id for item in update["retrieved_cases"]) == (
        "case_a", "case_b",
    )


def test_backend_failure_becomes_retryable_graph_issue() -> None:
    """Optional retrieval outages should degrade without aborting claim analysis."""
    update = RagTool(_Retriever(error=True))(_state())
    assert update["retrieved_cases"] == ()
    assert update["issues"][0].code == "RAG_RETRIEVAL_FAILED"
    assert update["issues"][0].retryable


@pytest.mark.parametrize("mode", ["list", "duplicate", "overflow"])
def test_malformed_retriever_output_is_rejected(mode: str) -> None:
    """Injected backends cannot bypass result type, identity, or count limits."""
    record = RetrievedCaseRecord(
        "case_1", 0.8, ClaimStatus.SUPPORTED, "Similar dent"
    )
    if mode == "list":
        retriever = _MalformedRetriever(cast(object, [record]))
    elif mode == "duplicate":
        retriever = _MalformedRetriever((record, record))
    else:
        retriever = _MalformedRetriever((record, record, record))
    with pytest.raises(AgentToolContractError):
        RagTool(cast(CaseRetrieverProtocol, retriever), limit=2)(_state())


class _MalformedRetriever:
    __slots__ = ("result",)

    def __init__(self, result: object) -> None:
        self.result = result

    def retrieve(
        self, query: str, limit: int
    ) -> tuple[RetrievedCaseRecord, ...]:
        del query, limit
        return cast(tuple[RetrievedCaseRecord, ...], self.result)


def test_invalid_result_limits_are_rejected() -> None:
    """Result count must stay inside state collection bounds."""
    with pytest.raises(ValueError, match="outside"):
        RagTool(_Retriever(), limit=0)
