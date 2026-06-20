"""Callable graph adapter for bounded semantic case retrieval."""

from __future__ import annotations

import json
from typing import cast

from claimvision.agent.enums import ProcessingStage
from claimvision.agent.retrieval_records import RetrievedCaseRecord
from claimvision.agent.state import ClaimState
from claimvision.agent.state_records import StateIssue
from claimvision.agent.tools.errors import (
    AgentToolContractError,
    RetrievalBackendError,
)
from claimvision.agent.tools.protocols import CaseRetrieverProtocol
from claimvision.config import DEFAULT_RAG_RESULT_LIMIT, MAX_STATE_ERRORS


class RagTool:
    """Adapt an injected retriever to deterministic partial state updates."""

    __slots__ = ("_limit", "_retriever")

    def __init__(
        self,
        retriever: CaseRetrieverProtocol,
        limit: int = DEFAULT_RAG_RESULT_LIMIT,
    ) -> None:
        """Adopt a retriever dependency and bound its requested result count."""
        if not 1 <= limit <= MAX_STATE_ERRORS:
            raise ValueError("RAG result limit is outside the supported range")
        self._retriever = retriever
        self._limit = limit

    def __call__(self, state: ClaimState) -> ClaimState:
        """Retrieve similar cases or return a recoverable availability issue."""
        query = _build_query(state)
        try:
            records = self._retriever.retrieve(query, self._limit)
        except RetrievalBackendError:
            issue = StateIssue(
                code="RAG_RETRIEVAL_FAILED",
                stage=ProcessingStage.CASES_RETRIEVED,
                message="Similar-case retrieval is temporarily unavailable.",
                retryable=True,
            )
            return cast(ClaimState, {"retrieved_cases": (), "issues": (issue,)})
        validated = _validate_records(records, self._limit)
        return cast(ClaimState, {"retrieved_cases": validated})


def _build_query(state: ClaimState) -> str:
    claim = state["claim"]
    return json.dumps(
        {"claim_object": claim.claim_object.value, "user_claim": claim.user_claim},
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _validate_records(
    records: tuple[RetrievedCaseRecord, ...], limit: int
) -> tuple[RetrievedCaseRecord, ...]:
    if not isinstance(records, tuple) or len(records) > limit:
        raise AgentToolContractError("Retriever returned an invalid result container")
    if any(not isinstance(record, RetrievedCaseRecord) for record in records):
        raise AgentToolContractError("Retriever returned an invalid case record")
    identities = {record.case_id for record in records}
    if len(identities) != len(records):
        raise AgentToolContractError("Retriever returned duplicate case IDs")
    return tuple(
        sorted(records, key=lambda record: (-record.similarity, record.case_id))
    )
