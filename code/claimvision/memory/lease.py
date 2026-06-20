"""Context-managed leases for pooled NumPy buffers."""

from __future__ import annotations

import weakref
from types import TracebackType
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

from claimvision.memory.errors import ResourceClosedError

BufferArray = NDArray[np.generic]


class BufferReturner(Protocol):
    """Return leased buffer storage to its owning pool."""

    def return_buffer(self, base: BufferArray, view: BufferArray) -> None:
        """Return one base buffer and invalidate its exposed view."""


class BufferLease:
    """Own a temporary writable view over pool-managed storage."""

    __slots__ = ("_base", "_finalizer", "_view", "__weakref__")

    def __init__(
        self,
        owner: BufferReturner,
        base: BufferArray,
        view: BufferArray,
    ) -> None:
        """Adopt a pool borrow and register a collection safety net."""
        self._base: BufferArray | None = base
        self._view: BufferArray | None = view
        self._finalizer = weakref.finalize(
            self, owner.return_buffer, base, view
        )

    @property
    def closed(self) -> bool:
        """Return whether this lease has returned its buffer."""
        return self._view is None

    @property
    def array(self) -> BufferArray:
        """Return the writable buffer view while the lease is active."""
        if self._view is None:
            raise ResourceClosedError("Buffer lease is closed")
        return self._view

    def close(self) -> None:
        """Return the buffer once and invalidate this lease."""
        if self._view is None:
            return
        self._view = None
        self._base = None
        self._finalizer()

    def __enter__(self) -> Self:
        """Return this active lease for scoped use."""
        if self.closed:
            raise ResourceClosedError("Closed leases cannot be re-entered")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Return the buffer regardless of body success or failure."""
        self.close()
