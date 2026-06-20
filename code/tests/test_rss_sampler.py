"""Tests for owned periodic RSS sampling and deterministic shutdown."""

from __future__ import annotations

import gc
import time
import weakref

import pytest

from claimvision.memory import MemoryBudgetExceededError, RssSampler

SAMPLE_INTERVAL_SECONDS = 0.005
RSS_LIMIT_BYTES = 1000


def test_periodic_sampler_captures_transient_peak() -> None:
    """Worker sampling should retain a peak that later readings no longer show."""
    current_rss = [100]
    sampler = RssSampler(
        SAMPLE_INTERVAL_SECONDS, RSS_LIMIT_BYTES, lambda: current_rss[0]
    )
    sampler.start()
    current_rss[0] = 700
    time.sleep(SAMPLE_INTERVAL_SECONDS * 3)
    current_rss[0] = 150
    sampler.close()
    assert sampler.peak_rss_bytes == 700


def test_background_budget_failure_is_raised_on_close() -> None:
    """A worker-observed RSS breach should reach the owning caller."""
    current_rss = [100]
    sampler = RssSampler(
        SAMPLE_INTERVAL_SECONDS, RSS_LIMIT_BYTES, lambda: current_rss[0]
    )
    sampler.start()
    current_rss[0] = RSS_LIMIT_BYTES + 1
    time.sleep(SAMPLE_INTERVAL_SECONDS * 3)
    with pytest.raises(MemoryBudgetExceededError):
        sampler.close()


def test_abandoned_sampler_signals_worker_shutdown() -> None:
    """Collection should signal an abandoned sampler thread to exit."""
    sampler = RssSampler(SAMPLE_INTERVAL_SECONDS, RSS_LIMIT_BYTES, lambda: 100)
    sampler.start()
    sampler_reference = weakref.ref(sampler)
    del sampler
    gc.collect()
    assert sampler_reference() is None
