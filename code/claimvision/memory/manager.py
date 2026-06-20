"""Deterministic ownership primitives for resources and image buffers."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from threading import Lock
from types import TracebackType
from typing import Self

import numpy as np
from numpy.typing import NDArray

from claimvision.config import DEFAULT_BUFFER_LIMIT_BYTES
from claimvision.memory.errors import (
    ActiveImageViewError,
    InvalidImageBufferError,
    ResourceClosedError,
    ResourceOwnershipError,
)

UInt8Image = NDArray[np.uint8]


class OwnedResource[ResourceT]:
    """Own one resource and release it exactly once."""

    __slots__ = ("_closed", "_finalizer", "_lock", "_resource", "__weakref__")

    def __init__(
        self, resource: ResourceT, closer: Callable[[ResourceT], None]
    ) -> None:
        """Adopt a resource and register its deterministic close callback."""
        if resource is None:
            raise ResourceOwnershipError("Owned resources cannot be None")
        self._resource: ResourceT | None = resource
        self._closed = False
        self._lock = Lock()
        # REASON: Capturing the resource instead of this owner prevents a
        # self-cycle while retaining a GC safety net.
        self._finalizer = weakref.finalize(self, closer, resource)

    @property
    def closed(self) -> bool:
        """Return whether this owner has relinquished its resource."""
        with self._lock:
            return self._closed

    @property
    def resource(self) -> ResourceT:
        """Return a borrowed resource reference while this owner is open."""
        with self._lock:
            if self._closed or self._resource is None:
                raise ResourceClosedError("Resource owner is closed")
            return self._resource

    def close(self) -> None:
        """Release the owned resource once; repeated calls are harmless."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._resource = None
        self._finalizer()

    def __enter__(self) -> Self:
        """Return this open owner for deterministic context-managed use."""
        if self.closed:
            raise ResourceClosedError("Closed owners cannot be re-entered")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release ownership regardless of body success or failure."""
        self.close()


def _release_image_buffer(_image: UInt8Image) -> None:
    """Allow the owner's reference removal to release an adopted image."""


class ImageHandle(OwnedResource[UInt8Image]):
    """Own one contiguous RGB uint8 image and coordinate immutable borrows."""

    __slots__ = ("_borrow_count", "_borrow_lock", "channels", "height", "width")

    def __init__(
        self,
        image: UInt8Image,
        max_buffer_bytes: int = DEFAULT_BUFFER_LIMIT_BYTES,
    ) -> None:
        """Adopt a validated image without copying its pixel buffer."""
        self._validate_image(image, max_buffer_bytes)
        self.height, self.width, self.channels = image.shape
        self._borrow_count = 0
        self._borrow_lock = Lock()
        super().__init__(image, _release_image_buffer)

    @staticmethod
    def _validate_image(image: UInt8Image, max_buffer_bytes: int) -> None:
        if image.dtype != np.uint8:
            raise InvalidImageBufferError("Image dtype must be uint8")
        if image.ndim != 3 or image.shape[2] != 3:
            raise InvalidImageBufferError("Image shape must be height x width x 3")
        if not image.flags.c_contiguous:
            raise InvalidImageBufferError("Image buffer must be C-contiguous")
        if image.nbytes > max_buffer_bytes:
            raise InvalidImageBufferError(
                f"Image buffer exceeds {max_buffer_bytes} bytes"
            )

    @property
    def nbytes(self) -> int:
        """Return the number of owned pixel bytes while the handle is open."""
        return int(self.resource.nbytes)

    @property
    def active_views(self) -> int:
        """Return the number of live borrowed image views."""
        with self._borrow_lock:
            return self._borrow_count

    def view(self) -> ImageView:
        """Create a context-managed, read-only, zero-copy image borrow."""
        return ImageView(self)

    def close(self) -> None:
        """Release the image only when no borrowed views remain active."""
        with self._borrow_lock:
            if self._borrow_count:
                raise ActiveImageViewError(
                    f"Cannot close image with {self._borrow_count} active view(s)"
                )
            super().close()

    def _acquire_view(self) -> UInt8Image:
        # REASON: Stable lock ordering prevents a close/view race from
        # orphaning a live borrow.
        with self._borrow_lock:
            image = self.resource
            self._borrow_count += 1
            view = image.view()
            view.setflags(write=False)
            return view

    def _release_view(self) -> None:
        with self._borrow_lock:
            if self._borrow_count <= 0:
                raise ResourceOwnershipError("Image view count underflow")
            self._borrow_count -= 1


class ImageView:
    """Borrow a read-only ndarray while keeping its image owner alive."""

    __slots__ = ("_finalizer", "_view", "__weakref__")

    def __init__(self, owner: ImageHandle) -> None:
        """Acquire one immutable view from an open image owner."""
        self._view: UInt8Image | None = owner._acquire_view()
        self._finalizer = weakref.finalize(self, owner._release_view)

    @property
    def closed(self) -> bool:
        """Return whether this borrowed view has been released."""
        return self._view is None

    @property
    def array(self) -> UInt8Image:
        """Return the read-only borrowed array while this view is open."""
        if self._view is None:
            raise ResourceClosedError("Image view is closed")
        return self._view

    def close(self) -> None:
        """Release this borrow once and drop its ndarray view."""
        if self._view is None:
            return
        self._view = None
        self._finalizer()

    def __enter__(self) -> Self:
        """Return this open borrowed view."""
        if self.closed:
            raise ResourceClosedError("Closed image views cannot be re-entered")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the borrow regardless of body success or failure."""
        self.close()
