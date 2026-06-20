"""Owned periodic RSS sampling with deterministic thread shutdown."""

from __future__ import annotations

import weakref
from _thread import LockType
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event, Lock, Thread

import psutil

from claimvision.memory.errors import (
    MemoryBudgetExceededError,
    ProfilerStateError,
    RssSamplingError,
)

RssReader = Callable[[], int]


@dataclass(slots=True)
class _SamplerState:
    lock: LockType = field(default_factory=Lock)
    peak_rss_bytes: int = 0
    failure: BaseException | None = None

    def record(self, rss_bytes: int, limit_bytes: int) -> None:
        with self.lock:
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss_bytes)
            if rss_bytes > limit_bytes and self.failure is None:
                self.failure = MemoryBudgetExceededError(rss_bytes, limit_bytes)

    def record_failure(self, error: BaseException) -> None:
        with self.lock:
            if self.failure is None:
                self.failure = error

    def snapshot(self) -> tuple[int, BaseException | None]:
        with self.lock:
            return self.peak_rss_bytes, self.failure


def _default_rss_reader() -> RssReader:
    process = psutil.Process()
    return lambda: int(process.memory_info().rss)


def _sampling_loop(
    stop_event: Event,
    state: _SamplerState,
    interval_seconds: float,
    limit_bytes: int,
    rss_reader: RssReader,
) -> None:
    while not stop_event.wait(interval_seconds):
        try:
            state.record(rss_reader(), limit_bytes)
        except psutil.Error as error:
            state.record_failure(RssSamplingError(str(error)))
        _, failure = state.snapshot()
        if failure is not None:
            stop_event.set()


class RssSampler:
    """Own a daemon sampler thread and retain the session's peak RSS."""

    __slots__ = (
        "_closed", "_finalizer", "_interval_seconds", "_limit_bytes",
        "_reader", "_state", "_stop_event", "_thread", "__weakref__",
    )

    def __init__(
        self,
        interval_seconds: float,
        limit_bytes: int,
        rss_reader: RssReader | None = None,
    ) -> None:
        """Configure sampling without starting a background thread."""
        if interval_seconds <= 0 or limit_bytes <= 0:
            raise ValueError("RSS sampler limits must be positive")
        self._interval_seconds = interval_seconds
        self._limit_bytes = limit_bytes
        self._reader = _default_rss_reader() if rss_reader is None else rss_reader
        self._state = _SamplerState()
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._closed = False
        self._finalizer = weakref.finalize(self, self._stop_event.set)

    def start(self) -> int:
        """Capture initial RSS and start periodic background sampling."""
        if self._closed or self._thread is not None:
            raise ProfilerStateError("RSS sampler cannot be started")
        current = self.sample_now()
        self._thread = Thread(
            target=_sampling_loop,
            args=(
                self._stop_event,
                self._state,
                self._interval_seconds,
                self._limit_bytes,
                self._reader,
            ),
            name="claimvision-rss-sampler",
            daemon=True,
        )
        self._thread.start()
        return current

    def sample_now(self) -> int:
        """Record synchronous RSS and raise any stored sampler failure."""
        self.raise_if_failed()
        try:
            rss_bytes = self._reader()
        except psutil.Error as error:
            wrapped = RssSamplingError(str(error))
            self._state.record_failure(wrapped)
            raise wrapped from error
        self._state.record(rss_bytes, self._limit_bytes)
        self.raise_if_failed()
        return rss_bytes

    @property
    def peak_rss_bytes(self) -> int:
        """Return the highest RSS observed during this sampler session."""
        peak, _ = self._state.snapshot()
        return peak

    def raise_if_failed(self) -> None:
        """Raise a failure captured by either synchronous or worker sampling."""
        _, failure = self._state.snapshot()
        if failure is not None:
            raise failure

    def close(self) -> None:
        """Signal, join, and permanently close this sampler."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join()
            self._thread = None
        self._finalizer.detach()
        self.raise_if_failed()
