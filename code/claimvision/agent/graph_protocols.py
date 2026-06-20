"""Structural dependency boundaries borrowed by the ClaimVision graph."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from claimvision.agent.prompt_models import RenderedPrompt
from claimvision.agent.state import ClaimState


@runtime_checkable
class PromptModelProtocol(Protocol):
    """Bounded model adapter implemented by the later Gemini client."""

    def generate(self, prompt: RenderedPrompt) -> str:
        """Return exactly one JSON object as text."""


@runtime_checkable
class StateToolProtocol(Protocol):
    """Callable tool returning a partial ClaimState update."""

    def __call__(self, state: ClaimState) -> ClaimState:
        """Process validated state without mutating it."""
