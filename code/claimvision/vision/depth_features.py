"""Memory-bounded surface statistics over a normalized depth map."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from claimvision.vision.depth_models import DepthCell

FloatMap = NDArray[np.float32]
Bounds = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class DepthFeatureSummary:
    """Aggregate values and owned immutable grid models."""

    mean_depth: float
    depth_stddev: float
    rows: int
    columns: int
    cells: tuple[DepthCell, ...]


def analyze_depth_surface(
    depth: FloatMap,
    grid_size: int,
    mad_floor: float,
    anomaly_scale: float,
    anomaly_threshold: float,
) -> DepthFeatureSummary:
    """Summarize local relative depth, variation, and discontinuity."""
    rows, columns = min(grid_size, depth.shape[0]), min(grid_size, depth.shape[1])
    gradient = _gradient_magnitude(depth)
    means, deviations, roughness, bounds = _cell_features(
        depth, gradient, rows, columns
    )
    scores = _surface_scores(deviations, roughness, mad_floor, anomaly_scale)
    cells = _build_cells(
        means, deviations, roughness, scores, bounds, columns, anomaly_threshold
    )
    mean, stddev = cv2.meanStdDev(depth)
    return DepthFeatureSummary(
        float(mean[0, 0]), float(stddev[0, 0]), rows, columns, cells
    )


def _gradient_magnitude(depth: FloatMap) -> FloatMap:
    horizontal = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    vertical = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    return cast(FloatMap, cv2.magnitude(horizontal, vertical))


def _cell_features(
    depth: FloatMap, gradient: FloatMap, rows: int, columns: int
) -> tuple[FloatMap, FloatMap, FloatMap, tuple[Bounds, ...]]:
    y_edges = np.linspace(0, depth.shape[0], rows + 1, dtype=np.int32)
    x_edges = np.linspace(0, depth.shape[1], columns + 1, dtype=np.int32)
    means = np.empty(rows * columns, dtype=np.float32)
    deviations = np.empty_like(means)
    roughness = np.empty_like(means)
    bounds: list[Bounds] = []
    for index in range(rows * columns):
        row, column = divmod(index, columns)
        x0, x1 = int(x_edges[column]), int(x_edges[column + 1])
        y0, y1 = int(y_edges[row]), int(y_edges[row + 1])
        mean, stddev = cv2.meanStdDev(depth[y0:y1, x0:x1])
        means[index], deviations[index] = mean[0, 0], stddev[0, 0]
        roughness[index] = cv2.mean(gradient[y0:y1, x0:x1])[0]
        bounds.append((x0, y0, x1, y1))
    return means, deviations, roughness, tuple(bounds)


def _surface_scores(
    deviations: FloatMap, roughness: FloatMap, floor: float, scale: float
) -> FloatMap:
    features = np.column_stack((deviations, roughness)).astype(np.float32)
    baseline = np.median(features, axis=0).astype(np.float32)
    distances = np.abs(features - baseline)
    mad = np.maximum(np.median(distances, axis=0), floor).astype(np.float32)
    normalized = distances / mad
    magnitude = np.sqrt(np.mean(normalized * normalized, axis=1, dtype=np.float32))
    scores = 1.0 - np.exp(-magnitude / scale)
    return cast(FloatMap, np.clip(scores, 0.0, 1.0).astype(np.float32))


def _build_cells(
    means: FloatMap,
    deviations: FloatMap,
    roughness: FloatMap,
    scores: FloatMap,
    bounds: tuple[Bounds, ...],
    columns: int,
    threshold: float,
) -> tuple[DepthCell, ...]:
    cells: list[DepthCell] = []
    values = zip(means, deviations, roughness, scores, bounds, strict=True)
    for index, (mean, stddev, rough, score, bound) in enumerate(values):
        x0, y0, x1, y1 = bound
        cells.append(
            DepthCell(
                row=index // columns, column=index % columns,
                x_start=x0, y_start=y0, x_end=x1, y_end=y1,
                mean_relative_depth=float(mean), depth_stddev=float(stddev),
                surface_roughness=float(rough), anomaly_score=float(score),
                anomalous=float(score) >= threshold,
            )
        )
    return tuple(cells)
