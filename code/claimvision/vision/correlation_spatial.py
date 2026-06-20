"""Spatial normalization and area projection across heterogeneous vision grids."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from claimvision.vision.color_models import ColorAnalysis
from claimvision.vision.depth_models import DepthAnalysis
from claimvision.vision.edge_models import EdgeAnalysis
from claimvision.vision.texture_models import TextureAnalysis

FloatArray = NDArray[np.float32]
Bounds = tuple[int, int, int, int]


class BoundedRecord(Protocol):
    """Structural source-coordinate bounds shared by all vision records."""

    x_start: int
    y_start: int
    x_end: int
    y_end: int


class AnomalyRecord(BoundedRecord, Protocol):
    """Structural bounded record carrying one normalized anomaly score."""

    anomaly_score: float


@dataclass(frozen=True, slots=True)
class SpatialSignal:
    """One normalized scalar signal covering a source-coordinate rectangle."""

    bounds: Bounds
    value: float


@dataclass(frozen=True, slots=True)
class ProjectedSignals:
    """Owned float32 vectors aligned to one target source-coordinate grid."""

    color: FloatArray
    depth: FloatArray
    texture: FloatArray
    edge: FloatArray
    boundary: FloatArray
    scratch: FloatArray
    dent: FloatArray


def project_vision_signals(
    color: ColorAnalysis,
    depth: DepthAnalysis,
    texture: TextureAnalysis,
    edge: EdgeAnalysis,
    targets: tuple[Bounds, ...],
) -> ProjectedSignals:
    """Project all modal evidence into target cells without image-sized arrays."""
    color_values = _anomaly_signals(color.anomaly_grid)
    depth_values = _depth_signals(depth)
    texture_values = _anomaly_signals(texture.texture_grid)
    edge_values = _anomaly_signals(edge.edge_grid)
    boundary_values = tuple(
        SpatialSignal(_cell_bounds(item), item.boundary_score)
        for item in edge.boundary_candidates
    )
    scratch_values = tuple(
        SpatialSignal(_cell_bounds(cell), cell.scratch_score)
        for cell in texture.texture_grid
    )
    dent_values = tuple(
        SpatialSignal(_cell_bounds(cell), cell.dent_score)
        for cell in texture.texture_grid
    )
    boundary = _project_max(targets, boundary_values)
    edge_projected = _project_average(targets, edge_values)
    edge_combined = cast(FloatArray, np.maximum(edge_projected, boundary))
    return ProjectedSignals(
        _project_average(targets, color_values),
        _project_average(targets, depth_values),
        _project_average(targets, texture_values),
        edge_combined, boundary,
        _project_average(targets, scratch_values),
        _project_average(targets, dent_values),
    )


def target_grid_bounds(
    width: int, height: int, rows: int, columns: int
) -> tuple[Bounds, ...]:
    """Return a complete nonempty row-major fusion grid in source pixels."""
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


def _depth_signals(depth: DepthAnalysis) -> tuple[SpatialSignal, ...]:
    scale_x = depth.source_width / depth.map_width
    scale_y = depth.source_height / depth.map_height
    return tuple(
        SpatialSignal(
            (
                round(cell.x_start * scale_x), round(cell.y_start * scale_y),
                min(depth.source_width, round(cell.x_end * scale_x)),
                min(depth.source_height, round(cell.y_end * scale_y)),
            ),
            cell.anomaly_score,
        )
        for cell in depth.surface_grid
    )


def _anomaly_signals(
    records: Sequence[AnomalyRecord],
) -> tuple[SpatialSignal, ...]:
    return tuple(
        SpatialSignal(_cell_bounds(record), record.anomaly_score)
        for record in records
    )


def _project_average(
    targets: tuple[Bounds, ...], signals: tuple[SpatialSignal, ...]
) -> FloatArray:
    projected = np.zeros(len(targets), dtype=np.float32)
    for index, target in enumerate(targets):
        target_area = _area(target)
        weighted = sum(
            signal.value * _intersection_area(target, signal.bounds)
            for signal in signals
        )
        projected[index] = weighted / target_area
    return cast(
        FloatArray,
        np.clip(projected, np.float32(0.0), np.float32(1.0)),
    )


def _project_max(
    targets: tuple[Bounds, ...], signals: tuple[SpatialSignal, ...]
) -> FloatArray:
    projected = np.zeros(len(targets), dtype=np.float32)
    for index, target in enumerate(targets):
        target_area = _area(target)
        projected[index] = max(
            (
                signal.value * _intersection_area(target, signal.bounds) / target_area
                for signal in signals
            ),
            default=0.0,
        )
    return projected


def _cell_bounds(cell: BoundedRecord) -> Bounds:
    return (
        cell.x_start, cell.y_start, cell.x_end, cell.y_end,
    )


def _intersection_area(first: Bounds, second: Bounds) -> int:
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def _area(bounds: Bounds) -> int:
    return (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
