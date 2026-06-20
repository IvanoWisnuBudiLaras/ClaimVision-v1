"""Typed ownership errors shared by ClaimVision memory primitives."""


class ResourceOwnershipError(RuntimeError):
    """Base exception for invalid resource ownership operations."""


class ResourceClosedError(ResourceOwnershipError):
    """Raised when a caller accesses a resource after ownership ended."""


class ActiveImageViewError(ResourceOwnershipError):
    """Raised when an image owner closes while borrowed views remain active."""


class InvalidImageBufferError(ValueError):
    """Raised when an adopted array is not a bounded RGB uint8 image."""


class BufferPoolError(RuntimeError):
    """Base exception for invalid buffer-pool operations."""


class BufferPoolClosedError(BufferPoolError):
    """Raised when a caller uses a closed pool or registry."""


class ActiveBufferLeaseError(BufferPoolError):
    """Raised when a pool closes while leases remain active."""


class BufferLimitError(BufferPoolError):
    """Raised when a requested buffer exceeds configured limits."""


class DuplicatePoolError(BufferPoolError):
    """Raised when a registry name already owns a pool."""


class UnknownPoolError(BufferPoolError):
    """Raised when a requested registry name does not exist."""


class ProfilerStateError(RuntimeError):
    """Raised when memory profiler methods are called out of order."""


class MemoryBudgetExceededError(MemoryError):
    """Raised when process RSS exceeds its configured hard limit."""

    __slots__ = ("limit_bytes", "rss_bytes")

    def __init__(self, rss_bytes: int, limit_bytes: int) -> None:
        """Store measured and allowed RSS values."""
        self.rss_bytes = rss_bytes
        self.limit_bytes = limit_bytes
        super().__init__(f"Process RSS {rss_bytes} exceeds limit {limit_bytes}")


class MemoryLeakDetectedError(MemoryError):
    """Raised when a completed profile exceeds leak tolerances."""

    __slots__ = ("active_leases", "traced_delta_bytes")

    def __init__(self, traced_delta_bytes: int, active_leases: int) -> None:
        """Store the leak signals used to reject a profile."""
        self.traced_delta_bytes = traced_delta_bytes
        self.active_leases = active_leases
        message = (
            f"Memory leak suspected: {traced_delta_bytes} traced bytes, "
            f"{active_leases} active lease(s)"
        )
        super().__init__(message)


class RssSamplingError(RuntimeError):
    """Raised when the background sampler cannot read process RSS."""
