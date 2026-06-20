"""Immutable dependency container for graph assembly and node execution."""

from __future__ import annotations

from dataclasses import dataclass, field

from claimvision.agent.graph_protocols import PromptModelProtocol, StateToolProtocol
from claimvision.agent.prompt_models import PromptPolicy
from claimvision.agent.prompts import PromptRenderer
from claimvision.agent.router import AgentRouter


@dataclass(frozen=True, slots=True)
class GraphDependencies:
    """Borrow graph collaborators; their lifecycle remains caller-owned."""

    model: PromptModelProtocol
    vision: StateToolProtocol
    evidence: StateToolProtocol
    history: StateToolProtocol
    rag: StateToolProtocol
    router: AgentRouter = field(default_factory=AgentRouter)
    prompts: PromptRenderer = field(
        default_factory=lambda: PromptRenderer(PromptPolicy())
    )

    def __post_init__(self) -> None:
        """Reject forged collaborators before they can become graph nodes."""
        tools = (self.vision, self.evidence, self.history, self.rag)
        valid = (
            isinstance(self.model, PromptModelProtocol)
            and all(isinstance(tool, StateToolProtocol) for tool in tools)
            and isinstance(self.router, AgentRouter)
            and isinstance(self.prompts, PromptRenderer)
        )
        if not valid:
            raise TypeError("Graph dependencies violate their protocols")
