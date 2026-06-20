"""Bounded, thread-safe NumPy buffer pooling and application registry."""

from __future__ import annotations

import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from threading import Lock
from types import TracebackType
from typing import Self

import numpy as np
from numpy.typing import DTypeLike

from claimvision.config import Settings
from claimvision.memory.cache import BufferCache
from claimvision.memory.errors import (
    ActiveBufferLeaseError,
    BufferLimitError,
    BufferPoolClosedError,
)
from claimvision.memory.lease import BufferArray, BufferLease

SUPPORTED_BUFFER_DTYPES = frozenset((np.dtype(np.uint8), np.dtype(np.float32)))


@dataclass(frozen=True, slots=True)
class BufferSpec:
    """Hashable buffer identity used to partition cached arrays."""

    shape: tuple[int, ...]
    dtype: str
    nbytes: int

    @classmethod
    def create(cls, shape: Sequence[int], dtype: DTypeLike) -> BufferSpec:
        """Validate a shape and dtype without allocating pixel storage."""
        normalized_shape = tuple(shape)
        normalized_dtype = np.dtype(dtype)
        if not normalized_shape or any(size <= 0 for size in normalized_shape):
            raise BufferLimitError("Buffer dimensions must be positive")
        if normalized_dtype not in SUPPORTED_BUFFER_DTYPES:
            raise BufferLimitError(f"Unsupported buffer dtype: {normalized_dtype}")
        nbytes = prod(normalized_shape) * normalized_dtype.itemsize
        return cls(normalized_shape, normalized_dtype.str, nbytes)


@dataclass(frozen=True, slots=True)
class PoolStats:
    """Immutable snapshot of pool allocation and reuse state."""

    allocations: int
    reuses: int
    active_leases: int
    cached_buffers: int
    cached_bytes: int


class NumpyBufferPool:
    """Own and reuse bounded NumPy buffers without retaining active views."""

    __slots__ = (
        "_active_ids",
        "_allocations",
        "_cache",
        "_closed",
        "_finalizer",
        "_lock",
        "_max_buffer_bytes",
        "_max_cached_bytes",
        "_reuses",
        "__weakref__",
    )

    def __init__(self, max_buffer_bytes: int, max_cached_bytes: int) -> None:
        """Create an empty pool with per-buffer and aggregate cache limits."""
        if max_buffer_bytes <= 0 or max_cached_bytes < 0:
            raise BufferLimitError("Pool byte limits must be non-negative")
        self._max_buffer_bytes = max_buffer_bytes
        self._max_cached_bytes = max_cached_bytes
        self._cache: BufferCache[BufferSpec] = BufferCache()
        self._active_ids: set[int] = set()
        self._allocations = 0
        self._reuses = 0
        self._closed = False
        self._lock = Lock()
        self._finalizer = weakref.finalize(self, self._cache.clear)

    @classmethod
    def from_settings(cls, settings: Settings) -> NumpyBufferPool:
        """Build a pool from validated application memory limits."""
        return cls(
            settings.max_transient_buffer_bytes,
            settings.max_pool_cache_bytes,
        )

    def acquire(
        self, shape: Sequence[int], dtype: DTypeLike = np.uint8
    ) -> BufferLease:
        """Lease a zeroed writable buffer matching the requested specification."""
        spec = BufferSpec.create(shape, dtype)
        if spec.nbytes > self._max_buffer_bytes:
            raise BufferLimitError(
                f"Requested {spec.nbytes} bytes exceeds per-buffer limit"
            )
        with self._lock:
            if self._closed:
                raise BufferPoolClosedError("Buffer pool is closed")
            base = self._take_or_allocate(spec)
            self._active_ids.add(id(base))
        base.setflags(write=True)
        view = base.view()
        return BufferLease(self, base, view)

    def _take_or_allocate(self, spec: BufferSpec) -> BufferArray:
        base = self._cache.take(spec)
        if base is not None:
            self._reuses += 1
            return base
        self._allocations += 1
        return np.zeros(spec.shape, dtype=np.dtype(spec.dtype))

    def return_buffer(self, base: BufferArray, view: BufferArray) -> None:
        """Invalidate a lease view, clear storage, and cache within budget."""
        view.setflags(write=False)
        base.fill(0)
        base.setflags(write=False)
        spec = BufferSpec.create(base.shape, base.dtype)
        with self._lock:
            if id(base) not in self._active_ids:
                raise BufferPoolClosedError("Buffer is not leased by this pool")
            self._active_ids.remove(id(base))
            if not self._closed:
                self._cache.put(spec, base, self._max_cached_bytes)

    @property
    def stats(self) -> PoolStats:
        """Return an atomic snapshot without exposing mutable pool internals."""
        with self._lock:
            return PoolStats(
                self._allocations,
                self._reuses,
                len(self._active_ids),
                self._cache.count,
                self._cache.bytes,
            )

    @property
    def closed(self) -> bool:
        """Return whether this pool has permanently released its cache."""
        with self._lock:
            return self._closed

    def close(self) -> None:
        """Drop all cached buffers when no leases remain active."""
        with self._lock:
            if self._active_ids:
                raise ActiveBufferLeaseError("Cannot close a pool with active leases")
            if self._closed:
                return
            self._closed = True
            self._cache.clear()
            self._finalizer.detach()

    def __enter__(self) -> Self:
        """Return this open pool for deterministic scoped use."""
        with self._lock:
            if self._closed:
                raise BufferPoolClosedError("Closed pools cannot be re-entered")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close this pool at context exit."""
        self.close()
