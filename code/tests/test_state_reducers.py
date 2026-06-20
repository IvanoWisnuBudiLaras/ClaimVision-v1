"""Parallel ClaimState reducer determinism, conflict, and bound tests."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage

from claimvision.agent import (
    ClaimStateLimitError,
    ClaimStateMergeConflictError,
    ClaimStateValidationError,
    ClaimStatus,
    EvidenceStage,
    ImageEvidenceRecord,
    ProcessingStage,
    RetrievedCaseRecord,
    RiskFlag,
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
from claimvision.config import MAX_STATE_ERRORS, MAX_STATE_MESSAGES
from claimvision.preprocessor import DetectedFile, MediaFormat


def _detected(media_format: MediaFormat) -> ImageEvidenceRecord:
    path = Path("/safe/images/img_1.jpg")
    return ImageEvidenceRecord(
        image_id="img_1",
        relative_path="images/img_1.jpg",
        completed_stages=frozenset({EvidenceStage.DETECTED}),
        detected_file=DetectedFile.create(path, media_format, 100),
    )


def test_image_reducer_merges_disjoint_results_in_first_seen_order() -> None:
    """Parallel evidence updates should merge without mutating either input."""
    empty = ImageEvidenceRecord("img_1", "images/img_1.jpg")
    other = ImageEvidenceRecord("img_2", "images/img_2.jpg")
    detected = _detected(MediaFormat.JPEG)
    result = merge_image_evidence((empty, other), (detected,))
    assert tuple(record.image_id for record in result) == ("img_1", "img_2")
    assert result[0].detected_file == detected.detected_file
    assert empty.detected_file is None


def test_image_reducer_rejects_conflicting_duplicate_analysis() -> None:
    """Two incompatible node results must not resolve by scheduling order."""
    jpeg = _detected(MediaFormat.JPEG)
    png = _detected(MediaFormat.PNG)
    with pytest.raises(ClaimStateMergeConflictError, match="detected_file"):
        merge_image_evidence((jpeg,), (png,))


def test_image_record_requires_stage_and_analysis_to_match() -> None:
    """A completed marker can never claim work whose result is absent."""
    with pytest.raises(ClaimStateValidationError, match="stages"):
        ImageEvidenceRecord(
            "img_1", "images/img_1.jpg",
            completed_stages=frozenset({EvidenceStage.DETECTED}),
        )


def test_issue_reducer_is_stable_unique_and_bounded() -> None:
    """Repeated errors remain one record and oversized updates fail early."""
    issue = StateIssue(
        code="IMAGE_DECODE_FAILED",
        stage=ProcessingStage.MEDIA_ANALYZED,
        message="Image decoder rejected the file.",
    )
    assert merge_state_issues((issue,), (issue,)) == (issue,)
    oversized = tuple(
        StateIssue(f"ERROR_{index}", ProcessingStage.MEDIA_ANALYZED, "Failure")
        for index in range(MAX_STATE_ERRORS + 1)
    )
    with pytest.raises(ClaimStateLimitError, match="exceeds"):
        merge_state_issues((), oversized)


def test_risk_reducer_removes_neutral_and_preserves_order() -> None:
    """The neutral output token must disappear when a concrete risk is found."""
    result = merge_risk_flags(
        (RiskFlag.NONE, RiskFlag.BLURRY_IMAGE),
        (RiskFlag.CLAIM_MISMATCH, RiskFlag.BLURRY_IMAGE),
    )
    assert result == (RiskFlag.BLURRY_IMAGE, RiskFlag.CLAIM_MISMATCH)
    assert merge_risk_flags((), ()) == (RiskFlag.NONE,)


def test_case_reducer_merges_score_and_sorts_deterministically() -> None:
    """Duplicate cases retain strongest similarity and stable tie ordering."""
    weak = RetrievedCaseRecord("case_b", 0.4, ClaimStatus.SUPPORTED, "Dent")
    strong = RetrievedCaseRecord("case_b", 0.9, ClaimStatus.SUPPORTED, "Dent")
    tied = RetrievedCaseRecord("case_a", 0.9, ClaimStatus.CONTRADICTED, "No dent")
    result = merge_retrieved_cases((weak,), (strong, tied))
    assert tuple(item.case_id for item in result) == ("case_a", "case_b")
    assert result[1].similarity == 0.9
    conflict = RetrievedCaseRecord(
        "case_b", 0.9, ClaimStatus.CONTRADICTED, "Different"
    )
    with pytest.raises(ClaimStateMergeConflictError, match="metadata"):
        merge_retrieved_cases(result, (conflict,))


def test_message_reducer_applies_ids_and_keeps_system_plus_bounded_tail() -> None:
    """Long agent loops retain system policy and only the newest conversation."""
    messages: list[AnyMessage] = [SystemMessage(content="policy", id="system")]
    for index in range(MAX_STATE_MESSAGES + 5):
        update: list[AnyMessage] = [
            HumanMessage(content=f"message {index}", id=f"human-{index}")
        ]
        messages = reduce_messages(messages, update)
    assert len(messages) == MAX_STATE_MESSAGES
    assert messages[0].id == "system"
    replacement: list[AnyMessage] = [
        HumanMessage(content="replaced", id=messages[-1].id)
    ]
    replaced = reduce_messages(messages, replacement)
    assert replaced[-1].content == "replaced"
    assert len(replaced) == MAX_STATE_MESSAGES


def test_message_reducer_rejects_rich_or_oversized_payloads() -> None:
    """State cannot retain binary-rich blocks or attacker-controlled huge text."""
    rich = cast(
        AnyMessage,
        HumanMessage(content=[{"type": "text", "text": "not plain text"}]),
    )
    with pytest.raises(ClaimStateLimitError, match="Only text"):
        reduce_messages([], [rich])
    oversized = tuple(
        HumanMessage(content="x", id=str(index))
        for index in range(MAX_STATE_MESSAGES + 1)
    )
    with pytest.raises(ClaimStateLimitError, match="count limit"):
        reduce_messages([], list(cast(tuple[AnyMessage, ...], oversized)))


def test_counter_reducer_rejects_negative_and_runaway_updates() -> None:
    """A malformed or looping graph cannot grow iteration counters forever."""
    assert add_bounded_counter(1, 2) == 3
    with pytest.raises(ClaimStateLimitError):
        add_bounded_counter(MAX_STATE_MESSAGES, 1)
    with pytest.raises(ClaimStateLimitError):
        add_bounded_counter(0, -1)
