"""LangGraph-compatible ClaimState and its validated construction boundary."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Annotated, Required, TypedDict

from langchain_core.messages import AnyMessage

from claimvision.agent.enums import ProcessingStage, RiskFlag
from claimvision.agent.retrieval_records import RetrievedCaseRecord
from claimvision.agent.routing_models import RouteTarget
from claimvision.agent.state_models import (
    ClaimDecisionDraft,
    ClaimInput,
    ClaimInterpretation,
    EvidenceRequirement,
    UserHistory,
)
from claimvision.agent.state_records import (
    ImageEvidenceRecord,
    StateIssue,
)
from claimvision.agent.state_reducers import (
    add_bounded_counter,
    merge_image_evidence,
    merge_retrieved_cases,
    merge_risk_flags,
    merge_state_issues,
    reduce_messages,
)
from claimvision.config import STATE_SCHEMA_VERSION


class ClaimState(TypedDict, total=False):
    """Bounded shared graph state; node returns may contain partial updates."""

    schema_version: Required[int]
    claim: Required[ClaimInput]
    stage: Required[ProcessingStage]
    messages: Annotated[list[AnyMessage], reduce_messages]
    image_evidence: Annotated[
        tuple[ImageEvidenceRecord, ...], merge_image_evidence
    ]
    history: UserHistory | None
    requirements: tuple[EvidenceRequirement, ...]
    retrieved_cases: Annotated[
        tuple[RetrievedCaseRecord, ...], merge_retrieved_cases
    ]
    interpretation: ClaimInterpretation | None
    risk_flags: Annotated[tuple[RiskFlag, ...], merge_risk_flags]
    decision: ClaimDecisionDraft | None
    issues: Annotated[tuple[StateIssue, ...], merge_state_issues]
    next_node: RouteTarget | None
    iteration_count: Annotated[int, add_bounded_counter]
    reflection_count: Annotated[int, add_bounded_counter]


def create_claim_state(claim: ClaimInput) -> ClaimState:
    """Create a complete independent state with no shared mutable containers."""
    evidence = tuple(
        ImageEvidenceRecord(
            image_id=PurePosixPath(path).stem,
            relative_path=path,
        )
        for path in claim.image_paths
    )
    return ClaimState(
        schema_version=STATE_SCHEMA_VERSION,
        claim=claim,
        stage=ProcessingStage.INGESTED,
        messages=[],
        image_evidence=evidence,
        history=None,
        requirements=(),
        retrieved_cases=(),
        interpretation=None,
        risk_flags=(RiskFlag.NONE,),
        decision=None,
        issues=(),
        next_node=None,
        iteration_count=0,
        reflection_count=0,
    )
