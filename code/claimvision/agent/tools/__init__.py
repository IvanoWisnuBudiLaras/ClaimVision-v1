"""Callable, bounded tools exposed to the ClaimVision agent graph."""

from claimvision.agent.tools.errors import (
    AgentToolClosedError,
    AgentToolContractError,
    AgentToolError,
    AgentToolInputError,
    RetrievalBackendError,
    ToolDatasetError,
)
from claimvision.agent.tools.evidence import EvidenceTool
from claimvision.agent.tools.history import HistoryTool
from claimvision.agent.tools.protocols import (
    CaseRetrieverProtocol,
    DepthAnalyzerProtocol,
)
from claimvision.agent.tools.rag import RagTool
from claimvision.agent.tools.vision import VisionTool
from claimvision.agent.tools.vision_factory import create_vision_tool

__all__ = [
    "AgentToolClosedError",
    "AgentToolContractError",
    "AgentToolError",
    "AgentToolInputError",
    "CaseRetrieverProtocol",
    "DepthAnalyzerProtocol",
    "EvidenceTool",
    "HistoryTool",
    "RagTool",
    "RetrievalBackendError",
    "ToolDatasetError",
    "VisionTool",
    "create_vision_tool",
]
