"""Bounded adaptive Canny preprocessing and local edge-density features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from claimvision.config import (
    DEFAULT_EDGE_CANNY_APERTURE,
    EDGE_WORST_CASE_BYTES_PER_PIXEL,
)
from claimvision.vision.errors import EdgeAnalysisError

UInt8Image = NDArray[np.uint8]
FloatArray = NDArray[np.float32]
Bounds = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class EdgeWorkspace:
    """Function-scoped owned arrays for one adaptive Canny operation."""

    width: int
    height: int
    lower_threshold: int
    upper_threshold: int
    edges: UInt8Image
    closed_edges: UInt8Image


def prepare_edge_workspace(
    image: UInt8Image,
    max_edge: int,
    max_buffer_bytes: int,
    blur_kernel: int,
    close_kernel: int,
    canny_sigma: float,
) -> EdgeWorkspace:
    """Resize, blur, threshold, and close edges under a fixed byte budget."""
    working = _resize(image, max_edge)
    _enforce_budget(working, max_buffer_bytes)
    gray = cast(UInt8Image, cv2.cvtColor(working, cv2.COLOR_RGB2GRAY))
    blurred = cast(
        UInt8Image,
        cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), sigmaX=0),
    )
    lower, upper = _adaptive_thresholds(blurred, canny_sigma)
    edges = cast(
        UInt8Image,
        cv2.Canny(
            blurred, lower, upper,
            apertureSize=DEFAULT_EDGE_CANNY_APERTURE, L2gradient=True,
        ),
    )
    kernel = np.ones((close_kernel, close_kernel), dtype=np.uint8)
    closed = cast(UInt8Image, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel))
    return EdgeWorkspace(
        working.shape[1], working.shape[0], lower, upper, edges, closed
    )


def edge_cell_densities(edges: UInt8Image, rows: int, columns: int) -> FloatArray:
    """Return row-major nonzero edge fractions for a bounded spatial grid."""
    y_edges = np.linspace(0, edges.shape[0], rows + 1, dtype=np.int32)
    x_edges = np.linspace(0, edges.shape[1], columns + 1, dtype=np.int32)
    densities = np.empty(rows * columns, dtype=np.float32)
    for index in range(rows * columns):
        row, column = divmod(index, columns)
        x0, x1 = int(x_edges[column]), int(x_edges[column + 1])
        y0, y1 = int(y_edges[row]), int(y_edges[row + 1])
        cell = edges[y0:y1, x0:x1]
        densities[index] = np.count_nonzero(cell) / cell.size
    return densities


def edge_anomaly_scores(
    densities: FloatArray, mad_floor: float, anomaly_scale: float
) -> FloatArray:
    """Score only positive robust deviations from median local edge density."""
    baseline = np.float32(np.median(densities))
    absolute = np.abs(densities - baseline)
    mad = max(float(np.median(absolute)), mad_floor)
    positive = np.maximum(densities - baseline, np.float32(0.0))
    normalized = positive / np.float32(mad * anomaly_scale)
    scores = np.float32(1.0) - np.exp(-normalized)
    return cast(
        FloatArray,
        np.clip(scores, np.float32(0.0), np.float32(1.0)).astype(np.float32),
    )


def source_bounds(
    width: int, height: int, rows: int, columns: int
) -> tuple[Bounds, ...]:
    """Return row-major grid bounds expressed in original source pixels."""
    x_edges = np.linspace(0, width, columns + 1, dtype=np.int32)
    y_edges = np.linspace(0, height, rows + 1, dtype=np.int32)
    return tuple(
        (
            int(x_edges[column]), int(y_edges[row]),
            int(x_edges[column + 1]), int(y_edges[row + 1]),
        )
        for row in range(rows)
        for column in range(columns)
    )


def _resize(image: UInt8Image, max_edge: int) -> UInt8Image:
    height, width = image.shape[:2]
    if max(height, width) <= max_edge:
        return image
    scale = max_edge / max(height, width)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cast(UInt8Image, cv2.resize(image, size, interpolation=cv2.INTER_AREA))


def _enforce_budget(image: UInt8Image, limit: int) -> None:
    # REASON: Peak ownership includes RGB, gray, blur, Canny, and closed maps.
    required = image.shape[0] * image.shape[1] * EDGE_WORST_CASE_BYTES_PER_PIXEL
    if required > limit:
        raise EdgeAnalysisError("Edge working buffers exceed memory budget")


def _adaptive_thresholds(gray: UInt8Image, sigma: float) -> tuple[int, int]:
    median = float(np.median(gray))
    lower = int(max(0.0, (1.0 - sigma) * median))
    upper = int(min(255.0, (1.0 + sigma) * median))
    if upper <= lower:
        lower, upper = min(lower, 254), min(255, lower + 1)
    return lower, upper
