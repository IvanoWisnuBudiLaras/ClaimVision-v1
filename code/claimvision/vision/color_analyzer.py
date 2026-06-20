"""Deterministic, bounded dominant-color and RGB grid analysis."""

from __future__ import annotations

from math import ceil, sqrt
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from claimvision.config import (
    DEFAULT_COLOR_ANOMALY_SCALE,
    DEFAULT_COLOR_ANOMALY_THRESHOLD,
    DEFAULT_COLOR_GRID_SIZE,
    DEFAULT_COLOR_MAD_FLOOR,
    DEFAULT_COLOR_QUANTIZATION_BITS,
    DEFAULT_COLOR_SAMPLE_PIXELS,
    DEFAULT_DOMINANT_COLOR_COUNT,
    MAX_COLOR_GRID_SIZE,
    MAX_COLOR_QUANTIZATION_BITS,
    MAX_COLOR_SAMPLE_PIXELS,
    MAX_DOMINANT_COLOR_COUNT,
)
from claimvision.memory import ImageView
from claimvision.vision.color_models import (
    ColorAnalysis,
    ColorAnomalyCell,
    DominantColor,
)

UInt8Image = NDArray[np.uint8]
FloatGrid = NDArray[np.float32]
IntBounds = tuple[int, int, int, int]


class ColorAnalyzer:
    """Analyze borrowed RGB pixels without retaining or mutating the image."""

    __slots__ = (
        "_anomaly_scale", "_anomaly_threshold", "_color_count", "_grid_size",
        "_mad_floor", "_quantization_bits", "_sample_pixels",
    )

    def __init__(
        self,
        color_count: int = DEFAULT_DOMINANT_COLOR_COUNT,
        quantization_bits: int = DEFAULT_COLOR_QUANTIZATION_BITS,
        sample_pixels: int = DEFAULT_COLOR_SAMPLE_PIXELS,
        grid_size: int = DEFAULT_COLOR_GRID_SIZE,
        anomaly_threshold: float = DEFAULT_COLOR_ANOMALY_THRESHOLD,
        mad_floor: float = DEFAULT_COLOR_MAD_FLOOR,
        anomaly_scale: float = DEFAULT_COLOR_ANOMALY_SCALE,
    ) -> None:
        """Configure bounded histogram, grid, and robust anomaly scoring."""
        if not 1 <= color_count <= MAX_DOMINANT_COLOR_COUNT:
            raise ValueError("Dominant color count is outside the supported range")
        if not 1 <= quantization_bits <= MAX_COLOR_QUANTIZATION_BITS:
            raise ValueError("Color quantization bits are outside the supported range")
        if not 1 <= sample_pixels <= MAX_COLOR_SAMPLE_PIXELS:
            raise ValueError("Color sample count is outside the supported range")
        if not 1 <= grid_size <= MAX_COLOR_GRID_SIZE:
            raise ValueError("Color grid size is outside the supported range")
        if not 0.0 <= anomaly_threshold <= 1.0:
            raise ValueError("Color anomaly threshold must be within zero and one")
        if min(mad_floor, anomaly_scale) <= 0.0:
            raise ValueError("Color anomaly scales must be positive")
        self._color_count = color_count
        self._quantization_bits = quantization_bits
        self._sample_pixels = sample_pixels
        self._grid_size = grid_size
        self._anomaly_threshold = anomaly_threshold
        self._mad_floor = mad_floor
        self._anomaly_scale = anomaly_scale

    def analyze(self, view: ImageView) -> ColorAnalysis:
        """Return serializable color features for one live borrowed image."""
        image = view.array
        height, width, _ = image.shape
        sample = _sample_image(image, self._sample_pixels)
        dominant = _dominant_colors(
            sample, self._color_count, self._quantization_bits
        )
        rows, columns = min(self._grid_size, height), min(self._grid_size, width)
        means, bounds = _grid_means(image, rows, columns)
        scores = _anomaly_scores(means, self._mad_floor, self._anomaly_scale)
        cells = _build_cells(
            means, scores, bounds, columns, self._anomaly_threshold
        )
        global_mean = cv2.mean(image)[:3]
        return ColorAnalysis(
            width=width,
            height=height,
            sampled_pixels=int(sample.shape[0]),
            grid_rows=rows,
            grid_columns=columns,
            global_mean_red=global_mean[0],
            global_mean_green=global_mean[1],
            global_mean_blue=global_mean[2],
            dominant_colors=dominant,
            anomaly_grid=cells,
        )


def _sample_image(image: UInt8Image, limit: int) -> UInt8Image:
    total_pixels = image.shape[0] * image.shape[1]
    if total_pixels <= limit:
        return image.reshape(-1, 3)
    stride = max(1, ceil(sqrt(total_pixels / limit)))
    sampled = image[::stride, ::stride]
    return np.ascontiguousarray(sampled.reshape(-1, 3)[:limit])


def _dominant_colors(
    sample: UInt8Image, count: int, bits: int
) -> tuple[DominantColor, ...]:
    shift = 8 - bits
    channels = sample.astype(np.uint32, copy=False) >> shift
    indices = (
        (channels[:, 0] << (2 * bits))
        | (channels[:, 1] << bits)
        | channels[:, 2]
    )
    counts = np.bincount(indices, minlength=1 << (3 * bits))
    populated = np.flatnonzero(counts)
    order = populated[np.lexsort((populated, -counts[populated]))][:count]
    return tuple(
        _dominant_model(int(index), int(counts[index]), sample, bits)
        for index in order
    )


def _dominant_model(
    index: int, frequency: int, sample: UInt8Image, bits: int
) -> DominantColor:
    mask, shift = (1 << bits) - 1, 8 - bits
    center = 1 << (shift - 1)
    red = ((index >> (2 * bits)) & mask) << shift
    green = ((index >> bits) & mask) << shift
    blue = (index & mask) << shift
    return DominantColor(
        red=min(255, red + center),
        green=min(255, green + center),
        blue=min(255, blue + center),
        fraction=frequency / int(sample.shape[0]),
    )


def _grid_means(
    image: UInt8Image, rows: int, columns: int
) -> tuple[FloatGrid, tuple[IntBounds, ...]]:
    y_edges = np.linspace(0, image.shape[0], rows + 1, dtype=np.int32)
    x_edges = np.linspace(0, image.shape[1], columns + 1, dtype=np.int32)
    means = np.empty((rows * columns, 3), dtype=np.float32)
    bounds: list[IntBounds] = []
    index = 0
    for row in range(rows):
        for column in range(columns):
            x0, x1 = int(x_edges[column]), int(x_edges[column + 1])
            y0, y1 = int(y_edges[row]), int(y_edges[row + 1])
            means[index] = cv2.mean(image[y0:y1, x0:x1])[:3]
            bounds.append((x0, y0, x1, y1))
            index += 1
    return means, tuple(bounds)


def _anomaly_scores(means: FloatGrid, floor: float, scale: float) -> FloatGrid:
    baseline = np.median(means, axis=0).astype(np.float32)
    deviations = np.abs(means - baseline)
    mad = np.maximum(np.median(deviations, axis=0), floor).astype(np.float32)
    normalized = deviations / mad
    distance = np.sqrt(np.mean(normalized * normalized, axis=1, dtype=np.float32))
    scores = 1.0 - np.exp(-distance / scale)
    return cast(FloatGrid, np.clip(scores, 0.0, 1.0).astype(np.float32))


def _build_cells(
    means: FloatGrid,
    scores: FloatGrid,
    bounds: tuple[IntBounds, ...],
    columns: int,
    threshold: float,
) -> tuple[ColorAnomalyCell, ...]:
    cells: list[ColorAnomalyCell] = []
    for index, ((red, green, blue), score, bound) in enumerate(
        zip(means, scores, bounds, strict=True)
    ):
        x0, y0, x1, y1 = bound
        cells.append(
            ColorAnomalyCell(
                row=index // columns, column=index % columns,
                x_start=x0, y_start=y0, x_end=x1, y_end=y1,
                mean_red=float(red), mean_green=float(green),
                mean_blue=float(blue), anomaly_score=float(score),
                anomalous=float(score) >= threshold,
            )
        )
    return tuple(cells)
