"""Typed, sanitized failures for local retrieval persistence."""

from claimvision.agent.tools.errors import RetrievalBackendError


class RagIndexError(RuntimeError):
    """Base class for deterministic case-index failures."""


class RagDatasetError(RagIndexError, ValueError):
    """Raised when labeled sample data violates the indexing contract."""


class RagStoreError(RagIndexError):
    """Raised when the local Chroma store is unavailable or incompatible."""


class RagIndexerClosedError(RagIndexError):
    """Raised when an index operation uses a released Chroma client."""


class RagQueryError(RagIndexError, ValueError):
    """Raised when a retrieval query violates its strict JSON contract."""


class RagRetrievalError(RetrievalBackendError):
    """Raised for recoverable Chroma query and result-contract failures."""


class RagRetrieverClosedError(RagRetrievalError):
    """Raised when retrieval uses a released Chroma client."""
