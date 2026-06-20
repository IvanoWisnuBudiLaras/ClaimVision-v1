"""Bounded RGB preprocessing and robust relative-depth normalization."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from claimvision.config import (
    DEFAULT_BUFFER_LIMIT_BYTES,
    DEPTH_IMAGE_MEAN,
    DEPTH_IMAGE_STD,
    DEPTH_INPUT_SIZE,
    DEPTH_SIZE_MULTIPLE,
)
from claimvision.vision.errors import DepthInferenceError

UInt8Image = NDArray[np.uint8]
FloatMap = NDArray[np.float32]


def prepare_depth_input(
    image: UInt8Image,
    max_buffer_bytes: int = DEFAULT_BUFFER_LIMIT_BYTES,
) -> FloatMap:
    """Resize and ImageNet-normalize one RGB image into NCHW float32."""
    target = depth_input_size(image.shape[1], image.shape[0])
    resized = cv2.resize(image, target, interpolation=cv2.INTER_CUBIC)
    tensor = resized.astype(np.float32)
    tensor *= np.float32(1.0 / 255.0)
    mean = np.asarray(DEPTH_IMAGE_MEAN, dtype=np.float32)
    std = np.asarray(DEPTH_IMAGE_STD, dtype=np.float32)
    tensor = (tensor - mean) / std
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
    if tensor.nbytes > max_buffer_bytes:
        raise DepthInferenceError("Depth input tensor exceeds buffer budget")
    return tensor


def depth_input_size(width: int, height: int) -> tuple[int, int]:
    """Fit the long edge and round the short edge to the model patch size."""
    if width <= 0 or height <= 0:
        raise DepthInferenceError("Depth input dimensions must be positive")
    scale = DEPTH_INPUT_SIZE / max(width, height)
    target_width = _nearest_multiple(width * scale)
    target_height = _nearest_multiple(height * scale)
    return target_width, target_height


def normalize_depth(
    raw_depth: FloatMap, low_percentile: float, high_percentile: float
) -> tuple[FloatMap, float, float]:
    """Clip outliers and normalize model-relative depth into zero-to-one."""
    if raw_depth.ndim != 2 or raw_depth.size == 0:
        raise DepthInferenceError("Depth output must be a nonempty 2D map")
    if raw_depth.dtype != np.float32 or not np.isfinite(raw_depth).all():
        raise DepthInferenceError("Depth output contains invalid numeric values")
    low, high = np.percentile(raw_depth, (low_percentile, high_percentile))
    low_value, high_value = float(low), float(high)
    if high_value - low_value <= float(np.finfo(np.float32).eps):
        return np.zeros_like(raw_depth), low_value, high_value
    normalized = (raw_depth - np.float32(low_value)) / np.float32(
        high_value - low_value
    )
    return np.clip(normalized, 0.0, 1.0).astype(np.float32), low_value, high_value


def _nearest_multiple(value: float) -> int:
    rounded = round(value / DEPTH_SIZE_MULTIPLE) * DEPTH_SIZE_MULTIPLE
    return min(DEPTH_INPUT_SIZE, max(DEPTH_SIZE_MULTIPLE, rounded))
