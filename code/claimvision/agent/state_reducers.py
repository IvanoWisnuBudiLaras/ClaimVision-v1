"""Deterministic bounded reducers for parallel LangGraph updates."""

from __future__ import annotations

from typing import cast

from langchain_core.messages import AnyMessage, BaseMessage
from langgraph.graph.message import Messages, add_messages

from claimvision.agent.enums import RiskFlag
from claimvision.agent.errors import ClaimStateLimitError
from claimvision.agent.retrieval_records import RetrievedCaseRecord
from claimvision.agent.state_records import (
    ImageEvidenceRecord,
    StateIssue,
)
from claimvision.config import (
    MAX_STATE_ERRORS,
    MAX_STATE_IMAGES,
    MAX_STATE_MESSAGES,
    MAX_STATE_TEXT_CHARS,
)


def merge_image_evidence(
    left: tuple[ImageEvidenceRecord, ...],
    right: tuple[ImageEvidenceRecord, ...],
) -> tuple[ImageEvidenceRecord, ...]:
    """Merge evidence by stable identity while preserving first-seen ordering."""
    _check_input_bounds(len(left), len(right), MAX_STATE_IMAGES, "image evidence")
    merged = list(left)
    positions = {record.identity: index for index, record in enumerate(merged)}
    for record in right:
        position = positions.get(record.identity)
        if position is None:
            positions[record.identity] = len(merged)
            merged.append(record)
        else:
            merged[position] = merged[position].merge(record)
    if len(merged) > MAX_STATE_IMAGES:
        raise ClaimStateLimitError("Merged image evidence exceeds its limit")
    return tuple(merged)


def merge_state_issues(
    left: tuple[StateIssue, ...], right: tuple[StateIssue, ...]
) -> tuple[StateIssue, ...]:
    """Deduplicate identical issues and enforce a predictable memory bound."""
    return _merge_unique(left, right, MAX_STATE_ERRORS, "state issues")


def merge_risk_flags(
    left: tuple[RiskFlag, ...], right: tuple[RiskFlag, ...]
) -> tuple[RiskFlag, ...]:
    """Merge risks in stable order and remove neutral when a risk is present."""
    merged = tuple(dict.fromkeys((*left, *right)))
    if len(merged) > len(RiskFlag):
        raise ClaimStateLimitError("Merged risk flags exceed their vocabulary")
    if len(merged) > 1:
        merged = tuple(flag for flag in merged if flag is not RiskFlag.NONE)
    return merged or (RiskFlag.NONE,)


def merge_retrieved_cases(
    left: tuple[RetrievedCaseRecord, ...],
    right: tuple[RetrievedCaseRecord, ...],
) -> tuple[RetrievedCaseRecord, ...]:
    """Merge cases by ID and return a deterministic strongest-first shortlist."""
    _check_input_bounds(len(left), len(right), MAX_STATE_ERRORS, "retrieved cases")
    cases = {record.case_id: record for record in left}
    for record in right:
        current = cases.get(record.case_id)
        cases[record.case_id] = record if current is None else current.merge(record)
    if len(cases) > MAX_STATE_ERRORS:
        raise ClaimStateLimitError("Merged retrieved cases exceed their limit")
    return tuple(sorted(cases.values(), key=lambda item: (-item.similarity,
                                                           item.case_id)))


def reduce_messages(
    left: list[AnyMessage], right: list[AnyMessage]
) -> list[AnyMessage]:
    """Apply LangGraph ID semantics and retain one system message plus a tail."""
    _validate_messages(left)
    _validate_messages(right)
    merged = cast(
        list[AnyMessage],
        add_messages(cast(Messages, left), cast(Messages, right)),
    )
    if len(merged) <= MAX_STATE_MESSAGES:
        return merged
    system = next((message for message in merged if message.type == "system"), None)
    tail_size = MAX_STATE_MESSAGES - int(system is not None)
    tail = merged[-tail_size:]
    if system is not None and all(message.id != system.id for message in tail):
        return [system, *tail]
    return merged[-MAX_STATE_MESSAGES:]


def add_bounded_counter(left: int, right: int) -> int:
    """Add non-negative node increments without allowing runaway loops."""
    if left < 0 or right < 0 or left + right > MAX_STATE_MESSAGES:
        raise ClaimStateLimitError("Agent counter update is outside its limit")
    return left + right


def _validate_messages(messages: list[AnyMessage]) -> None:
    if len(messages) > MAX_STATE_MESSAGES:
        raise ClaimStateLimitError("Message update exceeds its count limit")
    for message in messages:
        if not isinstance(message, BaseMessage) or not isinstance(message.content, str):
            raise ClaimStateLimitError("Only text LangChain messages may enter state")
        if len(message.content) > MAX_STATE_TEXT_CHARS:
            raise ClaimStateLimitError("Message content exceeds its size limit")


def _merge_unique(
    left: tuple[StateIssue, ...], right: tuple[StateIssue, ...],
    limit: int, label: str,
) -> tuple[StateIssue, ...]:
    _check_input_bounds(len(left), len(right), limit, label)
    merged = tuple(dict.fromkeys((*left, *right)))
    if len(merged) > limit:
        raise ClaimStateLimitError(f"Merged {label} exceed their limit")
    return merged


def _check_input_bounds(left: int, right: int, limit: int, label: str) -> None:
    if left > limit or right > limit:
        raise ClaimStateLimitError(f"A {label} update exceeds its limit")
