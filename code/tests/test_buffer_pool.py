"""Tests for bounded NumPy buffer pooling and explicit registry ownership."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from claimvision.memory import (
    ActiveBufferLeaseError,
    BufferLimitError,
    BufferPoolClosedError,
    BufferPoolRegistry,
    DuplicatePoolError,
    NumpyBufferPool,
    ResourceClosedError,
    UnknownPoolError,
)

BUFFER_LIMIT = 1024
CACHE_LIMIT = 2048
BUFFER_SHAPE = (8, 8, 3)


@pytest.fixture
def pool() -> NumpyBufferPool:
    """Return one small isolated pool for deterministic tests."""
    return NumpyBufferPool(BUFFER_LIMIT, CACHE_LIMIT)


def test_pool_reuses_and_clears_returned_storage(pool: NumpyBufferPool) -> None:
    """A matching lease should reuse zeroed storage without another allocation."""
    first = pool.acquire(BUFFER_SHAPE)
    retained_view = first.array
    retained_view.fill(7)
    first.close()
    assert not retained_view.flags.writeable
    with pool.acquire(BUFFER_SHAPE) as second:
        assert np.shares_memory(retained_view, second.array)
        assert np.count_nonzero(second.array) == 0
    assert pool.stats.allocations == 1
    assert pool.stats.reuses == 1


def test_pool_evicts_least_recently_used_shape() -> None:
    """Cache pressure should preserve recently reused shapes over stale ones."""
    pool = NumpyBufferPool(BUFFER_LIMIT, 6)
    pool.acquire((2,)).close()
    pool.acquire((3,)).close()
    pool.acquire((2,)).close()
    pool.acquire((4,)).close()
    allocations_before = pool.stats.allocations
    pool.acquire((3,)).close()
    assert pool.stats.allocations == allocations_before + 1


def test_pool_rejects_unsupported_or_oversized_buffers(
    pool: NumpyBufferPool,
) -> None:
    """Invalid dtypes and allocations above the byte cap should fail early."""
    with pytest.raises(BufferLimitError, match="Unsupported"):
        pool.acquire(BUFFER_SHAPE, np.float64)
    with pytest.raises(BufferLimitError, match="exceeds"):
        pool.acquire((BUFFER_LIMIT + 1,), np.uint8)


def test_pool_cannot_close_with_active_lease(pool: NumpyBufferPool) -> None:
    """Pool storage ownership should outlive every active lease."""
    lease = pool.acquire(BUFFER_SHAPE)
    with pytest.raises(ActiveBufferLeaseError):
        pool.close()
    lease.close()
    pool.close()
    with pytest.raises(ResourceClosedError):
        _ = lease.array


def test_abandoned_lease_returns_buffer(pool: NumpyBufferPool) -> None:
    """Collection should return an abandoned lease through its finalizer."""
    lease = pool.acquire(BUFFER_SHAPE)
    lease_reference = weakref.ref(lease)
    del lease
    gc.collect()
    assert lease_reference() is None
    assert pool.stats.active_leases == 0
    assert pool.stats.cached_buffers == 1


def test_registry_owns_named_pools(pool: NumpyBufferPool) -> None:
    """Registry names should be unique, retrievable, and closed together."""
    registry = BufferPoolRegistry()
    registry.register("images", pool)
    assert registry.get("images") is pool
    with pytest.raises(DuplicatePoolError):
        registry.register("images", NumpyBufferPool(BUFFER_LIMIT, CACHE_LIMIT))
    with pytest.raises(UnknownPoolError):
        registry.get("missing")
    registry.close()
    with pytest.raises(BufferPoolClosedError):
        registry.get("images")


def test_registry_rejects_closed_pool(pool: NumpyBufferPool) -> None:
    """A registry must not adopt a pool whose lifecycle already ended."""
    pool.close()
    registry = BufferPoolRegistry()
    with pytest.raises(BufferPoolClosedError):
        registry.register("closed", pool)
    registry.close()
