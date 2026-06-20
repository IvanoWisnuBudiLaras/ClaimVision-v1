"""Pure image dimension and decoder-memory budget calculations."""

from claimvision.config import IMAGE_CODEC_OVERHEAD_BYTES, RGB_CHANNEL_COUNT
from claimvision.preprocessor.errors import (
    ImageDecodeError,
    ImageMemoryBudgetError,
)


def target_size(size: tuple[int, int], max_edge: int) -> tuple[int, int]:
    """Scale dimensions proportionally without exceeding an edge limit."""
    width, height = size
    if width <= 0 or height <= 0:
        raise ImageDecodeError("Image dimensions must be positive")
    scale = min(1.0, max_edge / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def enforce_raster_budget(
    source: tuple[int, int],
    reduction: int,
    target: tuple[int, int],
    file_size: int,
    max_buffer_bytes: int,
) -> None:
    """Bound compressed, reduced BGR, resized BGR, and RGB buffers."""
    reduced_width = (source[0] + reduction - 1) // reduction
    reduced_height = (source[1] + reduction - 1) // reduction
    decoded_bytes = reduced_width * reduced_height * RGB_CHANNEL_COUNT
    target_pixels = target[0] * target[1]
    target_bytes = target_pixels * RGB_CHANNEL_COUNT
    _enforce(file_size + decoded_bytes + (2 * target_bytes), max_buffer_bytes)


def enforce_iso_budget(
    source: tuple[int, int],
    target: tuple[int, int],
    file_size: int,
    max_buffer_bytes: int,
) -> None:
    """Bound single-thread YUV420 decode, RGB frame, and ndarray copy."""
    source_pixels = source[0] * source[1]
    yuv420_bytes = (source_pixels * 3) // 2
    rgb_bytes = target[0] * target[1] * RGB_CHANNEL_COUNT
    projected = file_size + yuv420_bytes + (2 * rgb_bytes)
    _enforce(projected + IMAGE_CODEC_OVERHEAD_BYTES, max_buffer_bytes)


def _enforce(projected_bytes: int, max_buffer_bytes: int) -> None:
    if projected_bytes > max_buffer_bytes:
        raise ImageMemoryBudgetError(
            f"Image decode exceeds {max_buffer_bytes} bytes"
        )
