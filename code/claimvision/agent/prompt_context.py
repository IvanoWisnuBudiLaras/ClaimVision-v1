"""Compact deterministic projection of ClaimState for model prompts."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel

from claimvision.agent.retrieval_records import RetrievedCaseRecord
from claimvision.agent.state import ClaimState
from claimvision.agent.state_records import ImageEvidenceRecord, StateIssue


class _AnomalyAnalysis(Protocol):
    @property
    def anomalous_cell_count(self) -> int: ...


def build_prompt_context(state: ClaimState) -> dict[str, Any]:
    """Project validated state without message history or decoded image data."""
    return {
        "claim": state["claim"].model_dump(mode="json"),
        "stage": state["stage"].value,
        "image_evidence": [_image_context(item) for item in
                           state.get("image_evidence", ())],
        "requirements": [item.model_dump(mode="json") for item in
                         state.get("requirements", ())],
        "history": _model_context(state.get("history")),
        "retrieved_cases": [_case_context(item) for item in
                            state.get("retrieved_cases", ())],
        "interpretation": _model_context(state.get("interpretation")),
        "risk_flags": [item.value for item in state.get("risk_flags", ())],
        "decision": _model_context(state.get("decision")),
        "issues": [_issue_context(item) for item in state.get("issues", ())],
    }


def _image_context(record: ImageEvidenceRecord) -> dict[str, Any]:
    correlation = record.correlation
    return {
        "image_id": record.image_id,
        "relative_path": record.relative_path,
        "completed_stages": sorted(stage.value for stage in record.completed_stages),
        "detected": _detected_context(record),
        "metadata": _metadata_context(record),
        "signals": {
            "color_anomalous_cells": _count(record.color),
            "depth_anomalous_cells": _count(record.depth),
            "texture_anomalous_cells": _count(record.texture),
            "edge_anomalous_cells": _count(record.edge),
            "damage_score": None if correlation is None
            else correlation.overall_damage_score,
            "patterns": [] if correlation is None else
            [region.pattern.value for region in correlation.regions],
        },
        "issues": [_issue_context(item) for item in record.issues],
    }


def _detected_context(record: ImageEvidenceRecord) -> dict[str, Any] | None:
    detected = record.detected_file
    if detected is None:
        return None
    return {
        "format": detected.media_format.value,
        "kind": detected.kind.value,
        "mime_type": detected.mime_type,
        "size_bytes": detected.size_bytes,
        "extension_matches": detected.extension_matches,
    }


def _metadata_context(record: ImageEvidenceRecord) -> dict[str, Any] | None:
    report = record.exif
    if report is None:
        return None
    return {
        "metadata_present": report.metadata_present,
        "dimensions": [report.width, report.height],
        "manipulation_signals": [item.value for item in
                                 report.manipulation_signals],
    }


def _case_context(record: RetrievedCaseRecord) -> dict[str, Any]:
    return {
        "case_id": record.case_id,
        "similarity": record.similarity,
        "decision": record.decision.value,
        "summary": record.summary,
    }


def _issue_context(issue: StateIssue) -> dict[str, Any]:
    return {
        "code": issue.code, "stage": issue.stage.value,
        "message": issue.message, "retryable": issue.retryable,
        "image_id": issue.image_id,
    }


def _model_context(value: BaseModel | None) -> dict[str, Any] | None:
    return None if value is None else value.model_dump(mode="json")


def _count(value: _AnomalyAnalysis | None) -> int | None:
    return None if value is None else value.anomalous_cell_count
