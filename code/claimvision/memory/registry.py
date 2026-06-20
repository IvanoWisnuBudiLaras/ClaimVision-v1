"""Injectable application-wide ownership for named NumPy buffer pools."""

from __future__ import annotations

from threading import Lock
from types import TracebackType
from typing import Self

from claimvision.memory.errors import (
    ActiveBufferLeaseError,
    BufferPoolClosedError,
    DuplicatePoolError,
    UnknownPoolError,
)
from claimvision.memory.pool import NumpyBufferPool


class BufferPoolRegistry:
    """Application-wide owner for explicitly named buffer pools."""

    __slots__ = ("_closed", "_lock", "_pools")

    def __init__(self) -> None:
        """Create an empty injectable registry without module-global state."""
        self._pools: dict[str, NumpyBufferPool] = {}
        self._closed = False
        self._lock = Lock()

    def register(self, name: str, pool: NumpyBufferPool) -> None:
        """Transfer ownership of one uniquely named pool to this registry."""
        with self._lock:
            if self._closed:
                raise BufferPoolClosedError("Buffer pool registry is closed")
            if not name or name in self._pools:
                raise DuplicatePoolError(f"Pool name is unavailable: {name!r}")
            if pool.closed:
                raise BufferPoolClosedError("Closed pools cannot be registered")
            self._pools[name] = pool

    def get(self, name: str) -> NumpyBufferPool:
        """Return a registered pool without transferring its ownership."""
        with self._lock:
            if self._closed:
                raise BufferPoolClosedError("Buffer pool registry is closed")
            try:
                return self._pools[name]
            except KeyError as error:
                raise UnknownPoolError(f"Unknown pool: {name!r}") from error

    def close(self) -> None:
        """Close every owned pool and make the registry unusable."""
        with self._lock:
            if self._closed:
                return
            if any(pool.stats.active_leases for pool in self._pools.values()):
                raise ActiveBufferLeaseError("Registry contains active leases")
            for pool in self._pools.values():
                pool.close()
            self._pools.clear()
            self._closed = True

    def __enter__(self) -> Self:
        """Return this open registry for application-scoped use."""
        with self._lock:
            if self._closed:
                raise BufferPoolClosedError("Closed registries cannot be re-entered")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close all registered pools at context exit."""
        self.close()
