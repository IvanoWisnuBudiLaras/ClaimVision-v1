"""RSS guardrails, tracemalloc snapshots, and pool-aware leak detection."""

from __future__ import annotations

import time
import tracemalloc
import weakref
from collections.abc import Iterable
from types import TracebackType
from typing import Self

import psutil

from claimvision.config import Settings
from claimvision.memory.errors import (
    MemoryBudgetExceededError,
    MemoryLeakDetectedError,
    ProfilerStateError,
)
from claimvision.memory.pool import NumpyBufferPool
from claimvision.memory.profile_models import (
    LeakReport,
    MemorySnapshot,
    build_allocation_deltas,
)
from claimvision.memory.rss_sampler import RssSampler


class MemoryProfiler:
    """Own one bounded tracemalloc profiling session."""

    __slots__ = (
        "_baseline", "_baseline_trace", "_closed", "_finalizer",
        "_last_report", "_leak_threshold_bytes", "_max_rss_bytes", "_pools",
        "_rss_sampler", "_started", "_top_allocation_count", "_traceback_frames",
        "__weakref__",
    )

    def __init__(
        self,
        max_rss_bytes: int,
        leak_threshold_bytes: int,
        traceback_frames: int,
        top_allocation_count: int,
        pools: Iterable[NumpyBufferPool] = (),
        rss_sample_interval_seconds: float = 0.05,
    ) -> None:
        """Configure one reusable-once profiler without starting global tracing."""
        self._max_rss_bytes = max_rss_bytes
        self._leak_threshold_bytes = leak_threshold_bytes
        self._traceback_frames = traceback_frames
        self._top_allocation_count = top_allocation_count
        self._pools = tuple(pools)
        self._rss_sampler = RssSampler(
            rss_sample_interval_seconds, max_rss_bytes
        )
        self._baseline: MemorySnapshot | None = None
        self._baseline_trace: tracemalloc.Snapshot | None = None
        self._last_report: LeakReport | None = None
        self._finalizer: weakref.finalize[[], MemoryProfiler] | None = None
        self._started = False
        self._closed = False

    @classmethod
    def from_settings(
        cls, settings: Settings, pools: Iterable[NumpyBufferPool] = ()
    ) -> MemoryProfiler:
        """Build a profiler from validated memory settings."""
        return cls(
            settings.max_process_rss_bytes,
            settings.memory_leak_threshold_bytes,
            settings.tracemalloc_frames,
            settings.memory_top_allocation_count,
            pools,
            settings.rss_sample_interval_seconds,
        )

    def start(self) -> MemorySnapshot:
        """Start tracing if needed and capture the baseline measurement."""
        if self._closed or self._started:
            raise ProfilerStateError("Profiler cannot be started in its current state")
        try:
            self._rss_sampler.start()
            if not tracemalloc.is_tracing():
                tracemalloc.start(self._traceback_frames)
                self._finalizer = weakref.finalize(self, tracemalloc.stop)
            self._started = True
            self._baseline_trace = tracemalloc.take_snapshot()
            self._baseline = self._capture_snapshot("baseline")
        except (MemoryBudgetExceededError, RuntimeError, psutil.Error):
            self.close()
            raise
        return self._baseline

    def snapshot(self, label: str) -> MemorySnapshot:
        """Capture current RSS, traced heap, and aggregate pool state."""
        if not self._started:
            raise ProfilerStateError("Profiler session has not started")
        return self._capture_snapshot(label)

    def _capture_snapshot(self, label: str) -> MemorySnapshot:
        traced_current, traced_peak = tracemalloc.get_traced_memory()
        rss_bytes = self._rss_sampler.sample_now()
        pool_stats = tuple(pool.stats for pool in self._pools)
        snapshot = MemorySnapshot(
            label,
            time.monotonic_ns(),
            rss_bytes,
            traced_current,
            traced_peak,
            sum(stats.cached_bytes for stats in pool_stats),
            sum(stats.active_leases for stats in pool_stats),
        )
        if rss_bytes > self._max_rss_bytes:
            raise MemoryBudgetExceededError(rss_bytes, self._max_rss_bytes)
        return snapshot

    def finish(self) -> LeakReport:
        """Capture final state and calculate deterministic leak signals."""
        baseline = self._require_baseline()
        if self._last_report is not None or self._baseline_trace is None:
            raise ProfilerStateError("Profiler session is already finished")
        final_trace = tracemalloc.take_snapshot()
        final = self.snapshot("final")
        traced_delta = final.traced_current_bytes - baseline.traced_current_bytes
        active_delta = final.active_pool_leases - baseline.active_pool_leases
        report = LeakReport(
            baseline,
            final,
            traced_delta,
            final.rss_bytes - baseline.rss_bytes,
            self._rss_sampler.peak_rss_bytes,
            active_delta,
            traced_delta > self._leak_threshold_bytes or active_delta > 0,
            build_allocation_deltas(
                self._baseline_trace, final_trace, self._top_allocation_count
            ),
        )
        self._last_report = report
        return report

    @property
    def last_report(self) -> LeakReport:
        """Return the completed report or reject premature access."""
        if self._last_report is None:
            raise ProfilerStateError("Profiler has no completed report")
        return self._last_report

    def assert_no_leak(self, report: LeakReport | None = None) -> None:
        """Raise a typed failure when a report indicates retained memory."""
        selected = self.last_report if report is None else report
        if selected.suspected_leak:
            raise MemoryLeakDetectedError(
                selected.traced_delta_bytes, selected.active_lease_delta
            )

    def close(self) -> None:
        """Stop tracing only when this profiler started the global tracer."""
        if self._closed:
            return
        self._closed = True
        self._started = False
        if self._finalizer is not None:
            self._finalizer()
        self._rss_sampler.close()

    def _require_baseline(self) -> MemorySnapshot:
        if not self._started or self._baseline is None:
            raise ProfilerStateError("Profiler baseline is unavailable")
        return self._baseline

    def __enter__(self) -> Self:
        """Start this profiler and return it for scoped measurement."""
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Finish successful sessions and always release tracer ownership."""
        try:
            if exc_type is None and self._last_report is None:
                self.finish()
        finally:
            self.close()
