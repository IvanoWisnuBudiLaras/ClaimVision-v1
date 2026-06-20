"""Deterministic stage, confidence, risk, and reflection routing."""

from __future__ import annotations

from math import isfinite
from types import MappingProxyType
from typing import Final

from claimvision.agent.enums import ProcessingStage
from claimvision.agent.errors import ClaimRoutingError
from claimvision.agent.routing_models import (
    RouteDecision,
    RouteReason,
    RouterPolicy,
    RouteTarget,
)
from claimvision.agent.state import ClaimState
from claimvision.agent.state_validation import validate_claim_state

_STAGE_TARGETS: Final = MappingProxyType(
    {
        ProcessingStage.INGESTED: RouteTarget.LOAD_CONTEXT,
        ProcessingStage.CONTEXT_LOADED: RouteTarget.ANALYZE_MEDIA,
        ProcessingStage.MEDIA_ANALYZED: RouteTarget.CHECK_EVIDENCE,
        ProcessingStage.EVIDENCE_CHECKED: RouteTarget.CHECK_HISTORY,
        ProcessingStage.HISTORY_CHECKED: RouteTarget.RETRIEVE_CASES,
        ProcessingStage.CASES_RETRIEVED: RouteTarget.REASON,
    }
)
_TERMINAL_STAGES: Final = frozenset(
    {ProcessingStage.DECIDED, ProcessingStage.FAILED}
)
_DECISION_STAGES: Final = frozenset(
    {ProcessingStage.REASONED, ProcessingStage.REFLECTED}
)


class AgentRouter:
    """Choose only closed graph targets from fully validated ClaimState."""

    __slots__ = ("_policy",)

    def __init__(self, policy: RouterPolicy | None = None) -> None:
        """Adopt an immutable validated routing policy."""
        if policy is not None and not isinstance(policy, RouterPolicy):
            raise TypeError("Router policy must be a RouterPolicy")
        self._policy = RouterPolicy() if policy is None else policy

    @property
    def policy(self) -> RouterPolicy:
        """Return the immutable policy used for routing decisions."""
        return self._policy

    def route(self, state: ClaimState) -> str:
        """Return a LangGraph conditional-edge target string."""
        return self.decide(state).target.value

    def decide(self, state: ClaimState) -> RouteDecision:
        """Validate state and return one auditable deterministic route."""
        validate_claim_state(state)
        stage = state["stage"]
        if stage in _TERMINAL_STAGES:
            return RouteDecision(RouteTarget.END, RouteReason.TERMINAL_STATE)
        if stage in _DECISION_STAGES:
            return self._route_decision(state)
        if state.get("iteration_count", 0) >= self._policy.max_iterations:
            return RouteDecision(RouteTarget.FALLBACK, RouteReason.ITERATION_LIMIT)
        try:
            target = _STAGE_TARGETS[stage]
        except KeyError as error:
            raise ClaimRoutingError("Processing stage has no safe route") from error
        return RouteDecision(target, RouteReason.STAGE_PROGRESS)

    def _route_decision(self, state: ClaimState) -> RouteDecision:
        decision = state.get("decision")
        if decision is None:
            return RouteDecision(RouteTarget.FALLBACK, RouteReason.MISSING_DECISION)
        confidence = decision.confidence
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, int | float)
            or not isfinite(confidence)
        ):
            return RouteDecision(RouteTarget.FALLBACK, RouteReason.INVALID_CONFIDENCE)
        if confidence >= self._policy.confidence_threshold:
            return self._route_confident(state)
        return self._route_uncertain(state)

    def _route_confident(self, state: ClaimState) -> RouteDecision:
        decision = state["decision"]
        if decision is None:
            raise ClaimRoutingError("Confident route requires a decision")
        risks = frozenset((*state.get("risk_flags", ()), *decision.risk_flags))
        requires_review = bool(risks & self._policy.critical_risks)
        reflections = state.get("reflection_count", 0)
        if requires_review and reflections < self._policy.required_risk_reflections:
            if not self._can_reflect(state):
                return RouteDecision(
                    RouteTarget.FALLBACK, RouteReason.REFLECTION_EXHAUSTED
                )
            return RouteDecision(
                RouteTarget.REFLECT, RouteReason.RISK_REVIEW_REQUIRED
            )
        return RouteDecision(RouteTarget.FINALIZE, RouteReason.CONFIDENT_DECISION)

    def _route_uncertain(self, state: ClaimState) -> RouteDecision:
        if state.get("iteration_count", 0) >= self._policy.max_iterations:
            return RouteDecision(RouteTarget.FALLBACK, RouteReason.ITERATION_LIMIT)
        if state.get("reflection_count", 0) >= self._policy.max_reflections:
            return RouteDecision(
                RouteTarget.FALLBACK, RouteReason.REFLECTION_EXHAUSTED
            )
        return RouteDecision(RouteTarget.REFLECT, RouteReason.LOW_CONFIDENCE)

    def _can_reflect(self, state: ClaimState) -> bool:
        return (
            state.get("iteration_count", 0) < self._policy.max_iterations
            and state.get("reflection_count", 0) < self._policy.max_reflections
        )
