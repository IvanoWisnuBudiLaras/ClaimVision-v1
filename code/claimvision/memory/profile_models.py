"""Immutable measurements and reports produced by memory profiling."""

import tracemalloc
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    """Immutable process, Python heap, and pool memory measurement."""

    label: str
    timestamp_ns: int
    rss_bytes: int
    traced_current_bytes: int
    traced_peak_bytes: int
    pool_cached_bytes: int
    active_pool_leases: int


@dataclass(frozen=True, slots=True)
class AllocationDelta:
    """Positive Python allocation growth at one source location."""

    filename: str
    line_number: int
    size_bytes: int
    allocation_count: int


@dataclass(frozen=True, slots=True)
class LeakReport:
    """Comparison between baseline and final memory measurements."""

    baseline: MemorySnapshot
    final: MemorySnapshot
    traced_delta_bytes: int
    rss_delta_bytes: int
    peak_rss_bytes: int
    active_lease_delta: int
    suspected_leak: bool
    top_allocations: tuple[AllocationDelta, ...]


def build_allocation_deltas(
    baseline: tracemalloc.Snapshot,
    final: tracemalloc.Snapshot,
    limit: int,
) -> tuple[AllocationDelta, ...]:
    """Return the largest positive Python allocation changes."""
    positive = (
        stat for stat in final.compare_to(baseline, "lineno") if stat.size_diff > 0
    )
    return tuple(
        AllocationDelta(
            stat.traceback[0].filename,
            stat.traceback[0].lineno,
            stat.size_diff,
            stat.count_diff,
        )
        for stat in list(positive)[:limit]
    )
