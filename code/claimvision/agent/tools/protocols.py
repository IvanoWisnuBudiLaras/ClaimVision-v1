"""Dependency protocols that decouple tools from later skill implementations."""

from typing import Protocol

from claimvision.agent.retrieval_records import RetrievedCaseRecord
from claimvision.memory import ImageView
from claimvision.vision import DepthAnalysis


class DepthAnalyzerProtocol(Protocol):
    """Owned depth inference dependency consumed by VisionTool."""

    def analyze(self, view: ImageView) -> DepthAnalysis:
        """Analyze one borrowed image without retaining its pixels."""

    def close(self) -> None:
        """Release the owned model session exactly once."""


class CaseRetrieverProtocol(Protocol):
    """Semantic retrieval boundary implemented by SKILL_21."""

    def retrieve(
        self, query: str, limit: int
    ) -> tuple[RetrievedCaseRecord, ...]:
        """Return at most limit validated cases for a bounded query."""
