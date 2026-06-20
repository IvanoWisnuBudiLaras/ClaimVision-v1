"""Typed failures raised by agent state validation and reduction."""


class ClaimStateError(RuntimeError):
    """Base class for all agent state failures."""


class ClaimStateValidationError(ClaimStateError, ValueError):
    """Raised when concrete internal state violates its contract."""


class ClaimStateMergeConflictError(ClaimStateError):
    """Raised when parallel nodes produce incompatible evidence."""


class ClaimStateLimitError(ClaimStateError):
    """Raised when a state update exceeds a bounded resource limit."""


class ClaimRoutingError(ClaimStateError):
    """Raised when no safe route exists for a validated processing stage."""


class PromptRenderError(ClaimStateError):
    """Raised when validated state cannot fit the model prompt contract."""


class ClaimGraphError(ClaimStateError):
    """Base class for graph assembly and node contract failures."""


class ClaimGraphModelError(ClaimGraphError):
    """Raised when a model response violates its bounded JSON schema."""


class ClaimGraphToolError(ClaimGraphError):
    """Raised when an injected graph tool violates its update contract."""
