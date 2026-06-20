"""Lifecycle and ownership tests for ClaimVision memory primitives."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Iterator

import numpy as np
import pytest

from claimvision.memory import (
    ActiveImageViewError,
    ImageHandle,
    InvalidImageBufferError,
    OwnedResource,
    ResourceClosedError,
)


@pytest.fixture
def rgb_image() -> Iterator[np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]]:
    """Yield one small contiguous RGB test image."""
    yield np.zeros((8, 12, 3), dtype=np.uint8)


def test_owned_resource_closes_once() -> None:
    """Explicit and context cleanup should invoke a closer only once."""
    released: list[str] = []
    owner = OwnedResource("resource", released.append)
    with owner as entered:
        assert entered.resource == "resource"
    owner.close()
    assert owner.closed
    assert released == ["resource"]
    with pytest.raises(ResourceClosedError):
        _ = owner.resource


def test_owned_resource_finalizer_is_cycle_free() -> None:
    """An abandoned owner should release its resource during collection."""
    released: list[str] = []
    owner = OwnedResource("resource", released.append)
    owner_reference = weakref.ref(owner)
    del owner
    gc.collect()
    assert owner_reference() is None
    assert released == ["resource"]


def test_image_view_is_read_only_and_zero_copy(
    rgb_image: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
) -> None:
    """A borrowed image should share storage without permitting writes."""
    with ImageHandle(rgb_image) as handle:
        with handle.view() as borrowed:
            assert np.shares_memory(rgb_image, borrowed.array)
            assert not borrowed.array.flags.writeable
            assert handle.active_views == 1
            with pytest.raises(ValueError):
                borrowed.array[0, 0, 0] = 1
        assert handle.active_views == 0


def test_owner_rejects_close_with_active_view(
    rgb_image: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
) -> None:
    """An owner must remain open until every borrow is returned."""
    handle = ImageHandle(rgb_image)
    borrowed = handle.view()
    with pytest.raises(ActiveImageViewError):
        handle.close()
    borrowed.close()
    handle.close()
    assert handle.closed


def test_abandoned_view_returns_its_borrow(
    rgb_image: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
) -> None:
    """A collected view should return its borrow through its finalizer."""
    handle = ImageHandle(rgb_image)
    borrowed = handle.view()
    borrowed_reference = weakref.ref(borrowed)
    del borrowed
    gc.collect()
    assert borrowed_reference() is None
    assert handle.active_views == 0
    handle.close()


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((8, 8, 3), dtype=np.float32),
        np.zeros((8, 8), dtype=np.uint8),
        np.zeros((8, 8, 4), dtype=np.uint8),
        np.zeros((8, 8, 3), dtype=np.uint8)[:, ::2],
    ],
)
def test_invalid_image_buffers_are_rejected(image: np.ndarray) -> None:
    """Only contiguous RGB uint8 buffers can transfer ownership."""
    with pytest.raises(InvalidImageBufferError):
        ImageHandle(image)


def test_image_buffer_limit_is_enforced(
    rgb_image: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
) -> None:
    """The configured byte limit should reject oversized image adoption."""
    with pytest.raises(InvalidImageBufferError, match="exceeds"):
        ImageHandle(rgb_image, max_buffer_bytes=rgb_image.nbytes - 1)


def test_closed_view_rejects_array_access(
    rgb_image: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
) -> None:
    """A released borrow must not expose its ndarray reference again."""
    handle = ImageHandle(rgb_image)
    borrowed = handle.view()
    borrowed.close()
    with pytest.raises(ResourceClosedError):
        _ = borrowed.array
    handle.close()
