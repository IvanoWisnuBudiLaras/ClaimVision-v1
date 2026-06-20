"""Tests for RSS guardrails and pool-aware tracemalloc leak reporting."""

from __future__ import annotations

import tracemalloc
from collections.abc import Iterator

import pytest

from claimvision.memory import (
    MemoryBudgetExceededError,
    MemoryLeakDetectedError,
    MemoryProfiler,
    NumpyBufferPool,
)

MAX_RSS_BYTES = 8 * 1024 * 1024 * 1024
LARGE_LEAK_THRESHOLD = 64 * 1024 * 1024


@pytest.fixture(autouse=True)
def isolated_tracemalloc() -> Iterator[None]:
    """Ensure each profiler test owns a clean process-global tracer state."""
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    yield
    if tracemalloc.is_tracing():
        tracemalloc.stop()


def test_context_profile_finishes_and_releases_tracer() -> None:
    """A clean scoped profile should produce a report and stop its tracer."""
    profiler = MemoryProfiler(MAX_RSS_BYTES, LARGE_LEAK_THRESHOLD, 5, 5)
    with profiler:
        snapshot = profiler.snapshot("middle")
        assert snapshot.rss_bytes > 0
    assert not profiler.last_report.suspected_leak
    assert profiler.last_report.peak_rss_bytes >= snapshot.rss_bytes
    assert not tracemalloc.is_tracing()


def test_python_allocation_growth_is_reported() -> None:
    """Retained Python allocations above tolerance should fail leak assertion."""
    profiler = MemoryProfiler(MAX_RSS_BYTES, 0, 5, 5)
    profiler.start()
    retained = [bytearray(64 * 1024)]
    report = profiler.finish()
    assert retained
    assert report.suspected_leak
    assert report.traced_delta_bytes > 0
    assert report.top_allocations
    with pytest.raises(MemoryLeakDetectedError):
        profiler.assert_no_leak(report)
    profiler.close()


def test_active_pool_lease_is_reported() -> None:
    """A lease retained past final sampling should count as a leak signal."""
    pool = NumpyBufferPool(1024, 2048)
    profiler = MemoryProfiler(
        MAX_RSS_BYTES, LARGE_LEAK_THRESHOLD, 5, 5, pools=(pool,)
    )
    profiler.start()
    lease = pool.acquire((8, 8, 3))
    report = profiler.finish()
    assert report.active_lease_delta == 1
    assert report.suspected_leak
    lease.close()
    profiler.close()
    pool.close()


def test_rss_budget_failure_releases_owned_tracer() -> None:
    """A failed baseline must not leave process-global tracing enabled."""
    profiler = MemoryProfiler(1, LARGE_LEAK_THRESHOLD, 5, 5)
    with pytest.raises(MemoryBudgetExceededError):
        profiler.start()
    assert not tracemalloc.is_tracing()


def test_external_tracer_is_not_stopped() -> None:
    """A profiler borrowing an existing tracer must not stop its owner."""
    tracemalloc.start(5)
    profiler = MemoryProfiler(MAX_RSS_BYTES, LARGE_LEAK_THRESHOLD, 5, 5)
    profiler.start()
    profiler.finish()
    profiler.close()
    assert tracemalloc.is_tracing()
