"""Typed failures raised by callable ClaimVision agent tools."""


class AgentToolError(RuntimeError):
    """Base class for all agent tool failures."""


class AgentToolClosedError(AgentToolError):
    """Raised when a resource-owning tool is used after closure."""


class AgentToolInputError(AgentToolError, ValueError):
    """Raised when state input cannot satisfy a tool contract."""


class AgentToolContractError(AgentToolError):
    """Raised when an injected dependency violates its protocol."""


class ToolDatasetError(AgentToolError):
    """Raised when a bounded reference CSV is missing or malformed."""


class RetrievalBackendError(AgentToolError):
    """Typed failure that a retriever uses for recoverable backend errors."""
