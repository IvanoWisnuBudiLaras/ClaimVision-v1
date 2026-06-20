"""Immutable prompt identities, policy, and rendered message records."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from claimvision.agent.errors import PromptRenderError
from claimvision.config import MAX_AGENT_PROMPT_CHARS


class PromptKind(StrEnum):
    """Closed prompt tasks supported by the ClaimVision graph."""

    INTERPRET = "interpret"
    REASON = "reason"
    REFLECT = "reflect"


@dataclass(frozen=True, slots=True)
class PromptPolicy:
    """Resource policy applied before any prompt reaches a model client."""

    max_characters: int = MAX_AGENT_PROMPT_CHARS

    def __post_init__(self) -> None:
        """Reject booleans and impractical prompt character limits."""
        if type(self.max_characters) is not int or self.max_characters < 1_024:
            raise ValueError("Prompt policy character limit is invalid")


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    """Owned system and user messages ready for a model invocation."""

    kind: PromptKind
    system: str
    user: str

    def __post_init__(self) -> None:
        """Require typed, non-empty messages without NUL characters."""
        valid = (
            isinstance(self.kind, PromptKind)
            and isinstance(self.system, str) and bool(self.system.strip())
            and isinstance(self.user, str) and bool(self.user.strip())
            and "\x00" not in self.system and "\x00" not in self.user
        )
        if not valid:
            raise PromptRenderError("Rendered prompt is invalid")

    @property
    def character_count(self) -> int:
        """Return the exact combined character count sent to the model."""
        return len(self.system) + len(self.user)
