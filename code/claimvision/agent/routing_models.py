"""Immutable routing policy, targets, reasons, and audit decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Final

from langgraph.graph import END as LANGGRAPH_END

from claimvision.agent.enums import RiskFlag
from claimvision.config import (
    DEFAULT_MAX_AGENT_ITERATIONS,
    DEFAULT_MAX_REFLECTIONS,
    DEFAULT_RISK_REFLECTIONS,
    DEFAULT_ROUTER_CONFIDENCE,
    MAX_STATE_MESSAGES,
)


class RouteTarget(StrEnum):
    """Closed node vocabulary accepted by conditional graph edges."""

    LOAD_CONTEXT = "load_context"
    ANALYZE_MEDIA = "analyze_media"
    CHECK_EVIDENCE = "check_evidence"
    CHECK_HISTORY = "check_history"
    RETRIEVE_CASES = "retrieve_cases"
    REASON = "reason"
    REFLECT = "reflect"
    FINALIZE = "finalize"
    FALLBACK = "fallback"
    END = LANGGRAPH_END


class RouteReason(StrEnum):
    """Stable machine-readable explanation for each routing choice."""

    STAGE_PROGRESS = "stage_progress"
    TERMINAL_STATE = "terminal_state"
    ITERATION_LIMIT = "iteration_limit"
    MISSING_DECISION = "missing_decision"
    INVALID_CONFIDENCE = "invalid_confidence"
    CONFIDENT_DECISION = "confident_decision"
    RISK_REVIEW_REQUIRED = "risk_review_required"
    LOW_CONFIDENCE = "low_confidence"
    REFLECTION_EXHAUSTED = "reflection_exhausted"


CRITICAL_REVIEW_RISKS: Final = frozenset(
    {
        RiskFlag.WRONG_OBJECT,
        RiskFlag.WRONG_OBJECT_PART,
        RiskFlag.CLAIM_MISMATCH,
        RiskFlag.POSSIBLE_MANIPULATION,
        RiskFlag.NON_ORIGINAL_IMAGE,
        RiskFlag.TEXT_INSTRUCTION_PRESENT,
        RiskFlag.MANUAL_REVIEW_REQUIRED,
    }
)


@dataclass(frozen=True, slots=True)
class RouterPolicy:
    """Validated confidence and loop limits for deterministic routing."""

    confidence_threshold: float = DEFAULT_ROUTER_CONFIDENCE
    max_iterations: int = DEFAULT_MAX_AGENT_ITERATIONS
    max_reflections: int = DEFAULT_MAX_REFLECTIONS
    required_risk_reflections: int = DEFAULT_RISK_REFLECTIONS
    critical_risks: frozenset[RiskFlag] = CRITICAL_REVIEW_RISKS

    def __post_init__(self) -> None:
        """Reject unsafe thresholds, loop limits, and neutral critical risks."""
        valid_counts = (
            type(self.max_iterations) is int
            and type(self.max_reflections) is int
            and type(self.required_risk_reflections) is int
            and 1 <= self.max_iterations <= MAX_STATE_MESSAGES
            and 0 <= self.required_risk_reflections <= self.max_reflections
            and 0 <= self.max_reflections <= self.max_iterations
        )
        valid_threshold = (
            type(self.confidence_threshold) is float
            and isfinite(self.confidence_threshold)
            and 0.0 <= self.confidence_threshold <= 1.0
        )
        valid_risks = (
            isinstance(self.critical_risks, frozenset)
            and bool(self.critical_risks)
            and RiskFlag.NONE not in self.critical_risks
            and all(isinstance(flag, RiskFlag) for flag in self.critical_risks)
        )
        if not valid_counts or not valid_threshold or not valid_risks:
            raise ValueError("Router policy is invalid")


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Auditable closed routing result without free-form model-controlled text."""

    target: RouteTarget
    reason: RouteReason

    def __post_init__(self) -> None:
        """Reject untyped route values at serialization boundaries."""
        if not isinstance(self.target, RouteTarget) or not isinstance(
            self.reason, RouteReason
        ):
            raise ValueError("Route decision is invalid")
