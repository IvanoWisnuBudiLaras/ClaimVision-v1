"""Owned resources, bounded buffers, and memory profiling."""

from claimvision.memory.errors import (
    ActiveBufferLeaseError,
    ActiveImageViewError,
    BufferLimitError,
    BufferPoolClosedError,
    DuplicatePoolError,
    InvalidImageBufferError,
    MemoryBudgetExceededError,
    MemoryLeakDetectedError,
    ProfilerStateError,
    ResourceClosedError,
    ResourceOwnershipError,
    RssSamplingError,
    UnknownPoolError,
)
from claimvision.memory.lease import BufferLease
from claimvision.memory.manager import ImageHandle, ImageView, OwnedResource
from claimvision.memory.pool import NumpyBufferPool, PoolStats
from claimvision.memory.profile_models import (
    AllocationDelta,
    LeakReport,
    MemorySnapshot,
)
from claimvision.memory.profiler import MemoryProfiler
from claimvision.memory.registry import BufferPoolRegistry
from claimvision.memory.rss_sampler import RssSampler

__all__ = [
    "ActiveImageViewError",
    "ActiveBufferLeaseError",
    "BufferLease",
    "BufferLimitError",
    "BufferPoolClosedError",
    "BufferPoolRegistry",
    "DuplicatePoolError",
    "ImageHandle",
    "ImageView",
    "InvalidImageBufferError",
    "LeakReport",
    "MemoryBudgetExceededError",
    "MemoryLeakDetectedError",
    "MemoryProfiler",
    "MemorySnapshot",
    "OwnedResource",
    "NumpyBufferPool",
    "PoolStats",
    "ProfilerStateError",
    "RssSampler",
    "RssSamplingError",
    "ResourceClosedError",
    "ResourceOwnershipError",
    "UnknownPoolError",
    "AllocationDelta",
]
