"""Stage-owning graph nodes with strict model and tool update boundaries."""

from __future__ import annotations

from typing import cast

from claimvision.agent.enums import ProcessingStage
from claimvision.agent.errors import ClaimGraphToolError
from claimvision.agent.graph_models import GraphDependencies
from claimvision.agent.graph_updates import (
    build_fallback_update,
    build_finalize_update,
    parse_model_response,
    required_update,
)
from claimvision.agent.prompt_models import PromptKind
from claimvision.agent.state import ClaimState
from claimvision.agent.state_models import ClaimDecisionDraft, ClaimInterpretation
from claimvision.agent.state_validation import (
    validate_claim_state,
    validate_stage_transition,
)


class GraphNodes:
    """Pure state-update adapters over caller-owned graph dependencies."""

    __slots__ = ("_dependencies",)

    def __init__(self, dependencies: GraphDependencies) -> None:
        """Borrow one validated immutable dependency container."""
        if not isinstance(dependencies, GraphDependencies):
            raise TypeError("GraphNodes requires GraphDependencies")
        self._dependencies = dependencies

    def dispatch(self, state: ClaimState) -> ClaimState:
        """Validate the checkpoint before conditional routing."""
        validate_claim_state(state)
        return cast(ClaimState, {})

    def load_context(self, state: ClaimState) -> ClaimState:
        """Interpret the claim conversation into a strict closed schema."""
        self._require_stage(
            state, ProcessingStage.INGESTED, ProcessingStage.CONTEXT_LOADED)
        prompt = self._dependencies.prompts.render(PromptKind.INTERPRET, state)
        raw = self._dependencies.model.generate(prompt)
        interpretation = parse_model_response(raw, ClaimInterpretation)
        return cast(ClaimState, {
            "interpretation": interpretation,
            "stage": ProcessingStage.CONTEXT_LOADED,
        })

    def analyze_media(self, state: ClaimState) -> ClaimState:
        """Run vision and admit only immutable evidence records."""
        self._require_stage(
            state, ProcessingStage.CONTEXT_LOADED,
            ProcessingStage.MEDIA_ANALYZED,
        )
        update = self._dependencies.vision(state)
        evidence = required_update(update, "image_evidence", tuple)
        return cast(ClaimState, {
            "image_evidence": evidence,
            "stage": ProcessingStage.MEDIA_ANALYZED,
        })

    def check_evidence(self, state: ClaimState) -> ClaimState:
        """Load applicable evidence rules through a sanitized tool update."""
        self._require_stage(
            state, ProcessingStage.MEDIA_ANALYZED,
            ProcessingStage.EVIDENCE_CHECKED,
        )
        update = self._dependencies.evidence(state)
        requirements = required_update(update, "requirements", tuple)
        return cast(ClaimState, {
            "requirements": requirements,
            "stage": ProcessingStage.EVIDENCE_CHECKED,
        })

    def check_history(self, state: ClaimState) -> ClaimState:
        """Attach claimant history, risks, and static tool issues only."""
        self._require_stage(
            state, ProcessingStage.EVIDENCE_CHECKED,
            ProcessingStage.HISTORY_CHECKED,
        )
        update = self._dependencies.history(state)
        result = cast(ClaimState, {
            "history": update.get("history"),
            "risk_flags": required_update(update, "risk_flags", tuple),
            "stage": ProcessingStage.HISTORY_CHECKED,
        })
        if "issues" in update:
            result["issues"] = required_update(update, "issues", tuple)
        return result

    def retrieve_cases(self, state: ClaimState) -> ClaimState:
        """Attach bounded similar cases without accepting arbitrary fields."""
        self._require_stage(
            state, ProcessingStage.HISTORY_CHECKED,
            ProcessingStage.CASES_RETRIEVED,
        )
        update = self._dependencies.rag(state)
        result = cast(ClaimState, {
            "retrieved_cases": required_update(
                update, "retrieved_cases", tuple),
            "stage": ProcessingStage.CASES_RETRIEVED,
        })
        if "issues" in update:
            result["issues"] = required_update(update, "issues", tuple)
        return result

    def reason(self, state: ClaimState) -> ClaimState:
        """Generate the first strict decision candidate."""
        self._require_stage(
            state, ProcessingStage.CASES_RETRIEVED, ProcessingStage.REASONED)
        return self._decision_update(
            state, PromptKind.REASON, ProcessingStage.REASONED, reflection=False)

    def reflect(self, state: ClaimState) -> ClaimState:
        """Review and replace a decision candidate under bounded counters."""
        if state["stage"] not in {
            ProcessingStage.REASONED, ProcessingStage.REFLECTED,
        }:
            raise ClaimGraphToolError("Reflect node received an invalid stage")
        validate_claim_state(state)
        if state["stage"] is ProcessingStage.REASONED:
            validate_stage_transition(state["stage"], ProcessingStage.REFLECTED)
        return self._decision_update(
            state, PromptKind.REFLECT, ProcessingStage.REFLECTED,
            reflection=True,
        )

    def finalize(self, state: ClaimState) -> ClaimState:
        """Preserve deterministic risks and mark a reviewed decision complete."""
        if state["stage"] not in {
            ProcessingStage.REASONED, ProcessingStage.REFLECTED,
        } or state.get("decision") is None:
            raise ClaimGraphToolError("Finalize node requires a decision stage")
        validate_stage_transition(state["stage"], ProcessingStage.DECIDED)
        return build_finalize_update(state)

    def fallback(self, state: ClaimState) -> ClaimState:
        """Emit a conservative output-ready decision for exhausted uncertainty."""
        if state["stage"] in {ProcessingStage.DECIDED, ProcessingStage.FAILED}:
            raise ClaimGraphToolError("Fallback cannot reopen a terminal state")
        validate_claim_state(state)
        validate_stage_transition(state["stage"], ProcessingStage.DECIDED)
        return build_fallback_update(state)

    def _decision_update(
        self, state: ClaimState, kind: PromptKind, target: ProcessingStage,
        *, reflection: bool,
    ) -> ClaimState:
        prompt = self._dependencies.prompts.render(kind, state)
        decision = parse_model_response(
            self._dependencies.model.generate(prompt), ClaimDecisionDraft,
        )
        update = cast(ClaimState, {
            "decision": decision, "stage": target, "iteration_count": 1,
        })
        if reflection:
            update["reflection_count"] = 1
        return update

    @staticmethod
    def _require_stage(
        state: ClaimState, expected: ProcessingStage, target: ProcessingStage,
    ) -> None:
        validate_claim_state(state)
        if state["stage"] is not expected:
            raise ClaimGraphToolError("Graph node received an invalid stage")
        validate_stage_transition(state["stage"], target)
