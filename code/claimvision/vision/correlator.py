"""Spatial alignment and deterministic fusion of four local vision analyses."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Protocol

from claimvision.config import (
    DEFAULT_COLOR_GRID_SIZE,
    DEFAULT_CORRELATION_WEIGHTS,
    DEFAULT_TEXTURE_PATTERN_THRESHOLD,
    MAX_COLOR_GRID_SIZE,
    MAX_CORRELATION_REGION_COUNT,
    MAX_EDGE_OUTPUT_LIMIT,
)
from claimvision.vision.color_models import ColorAnalysis
from claimvision.vision.correlation_models import SignalCorrelation, SignalWeights
from claimvision.vision.correlation_regions import build_correlated_regions
from claimvision.vision.correlation_scoring import (
    build_correlated_cells,
    normalize_weights,
)
from claimvision.vision.correlation_spatial import (
    project_vision_signals,
    target_grid_bounds,
)
from claimvision.vision.depth_models import DepthAnalysis
from claimvision.vision.edge_models import EdgeAnalysis
from claimvision.vision.errors import SignalCorrelationError
from claimvision.vision.texture_models import TextureAnalysis


class BoundedRecord(Protocol):
    """Structural spatial fields shared by all local vision cells."""

    x_start: int
    y_start: int
    x_end: int
    y_end: int


class SignalCorrelator:
    """Fuse aligned RGB, depth, texture, and edge evidence into regions."""

    __slots__ = (
        "_damage_threshold", "_grid_size", "_region_limit",
        "_signal_threshold", "_weights",
    )

    def __init__(
        self,
        grid_size: int = DEFAULT_COLOR_GRID_SIZE,
        weights: tuple[float, float, float, float] = DEFAULT_CORRELATION_WEIGHTS,
        signal_threshold: float = DEFAULT_TEXTURE_PATTERN_THRESHOLD,
        damage_threshold: float = DEFAULT_TEXTURE_PATTERN_THRESHOLD,
        region_limit: int = MAX_CORRELATION_REGION_COUNT,
    ) -> None:
        """Validate bounded fusion dimensions, weights, and score thresholds."""
        if not 1 <= grid_size <= MAX_COLOR_GRID_SIZE:
            raise ValueError("Correlation grid size is outside the supported range")
        if not 1 <= region_limit <= MAX_CORRELATION_REGION_COUNT:
            raise ValueError("Correlation region limit is outside the supported range")
        thresholds = signal_threshold, damage_threshold
        if not all(isfinite(value) and 0.0 <= value <= 1.0 for value in thresholds):
            raise ValueError("Correlation thresholds must be finite zero-to-one values")
        self._weights = normalize_weights(weights)
        self._grid_size, self._region_limit = grid_size, region_limit
        self._signal_threshold = signal_threshold
        self._damage_threshold = damage_threshold

    def correlate(
        self,
        color: ColorAnalysis,
        depth: DepthAnalysis,
        texture: TextureAnalysis,
        edge: EdgeAnalysis,
    ) -> SignalCorrelation:
        """Validate, align, score, and group four analyses for one source image."""
        _validate_inputs(color, depth, texture, edge)
        width, height = color.width, color.height
        rows, columns = min(self._grid_size, height), min(self._grid_size, width)
        bounds = target_grid_bounds(width, height, rows, columns)
        try:
            projected = project_vision_signals(color, depth, texture, edge, bounds)
            cells = build_correlated_cells(
                projected, bounds, columns, self._weights,
                self._signal_threshold, self._damage_threshold,
            )
            regions = build_correlated_regions(
                cells, rows, columns, self._damage_threshold, self._region_limit
            )
            return SignalCorrelation(
                source_width=width, source_height=height,
                grid_rows=rows, grid_columns=columns,
                damage_threshold=self._damage_threshold,
                signal_threshold=self._signal_threshold,
                overall_damage_score=max(cell.fused_score for cell in cells),
                weights=self._weights, correlated_grid=cells, regions=regions,
            )
        except SignalCorrelationError:
            raise
        except (MemoryError, OverflowError, ValueError) as error:
            raise SignalCorrelationError("Vision signal fusion failed") from error

    @property
    def weights(self) -> SignalWeights:
        """Return the normalized immutable weights used for fusion."""
        return self._weights


def _validate_inputs(
    color: ColorAnalysis,
    depth: DepthAnalysis,
    texture: TextureAnalysis,
    edge: EdgeAnalysis,
) -> None:
    dimensions = {
        (color.width, color.height),
        (depth.source_width, depth.source_height),
        (texture.source_width, texture.source_height),
        (edge.source_width, edge.source_height),
    }
    if len(dimensions) != 1:
        raise SignalCorrelationError("Vision source dimensions do not match")
    if min(color.width, color.height, depth.map_width, depth.map_height) <= 0:
        raise SignalCorrelationError("Vision dimensions must be positive")
    _validate_grid(color.grid_rows, color.grid_columns, color.anomaly_grid,
                   color.width, color.height, "color")
    _validate_grid(depth.grid_rows, depth.grid_columns, depth.surface_grid,
                   depth.map_width, depth.map_height, "depth")
    _validate_grid(texture.grid_rows, texture.grid_columns, texture.texture_grid,
                   texture.source_width, texture.source_height, "texture")
    _validate_grid(edge.grid_rows, edge.grid_columns, edge.edge_grid,
                   edge.source_width, edge.source_height, "edge")
    if len(edge.boundary_candidates) > MAX_EDGE_OUTPUT_LIMIT:
        raise SignalCorrelationError("Edge boundary input exceeds the safe limit")
    _validate_bounds(
        edge.boundary_candidates, edge.source_width, edge.source_height,
        "edge boundary",
    )
    scores = _input_scores(color, depth, texture, edge)
    if not all(isfinite(score) and 0.0 <= score <= 1.0 for score in scores):
        raise SignalCorrelationError("Vision input scores are invalid")


def _input_scores(
    color: ColorAnalysis,
    depth: DepthAnalysis,
    texture: TextureAnalysis,
    edge: EdgeAnalysis,
) -> tuple[float, ...]:
    return (
        *(cell.anomaly_score for cell in color.anomaly_grid),
        *(cell.anomaly_score for cell in depth.surface_grid),
        *(cell.anomaly_score for cell in texture.texture_grid),
        *(cell.scratch_score for cell in texture.texture_grid),
        *(cell.dent_score for cell in texture.texture_grid),
        *(cell.anomaly_score for cell in edge.edge_grid),
        *(item.boundary_score for item in edge.boundary_candidates),
    )


def _validate_grid(
    rows: int,
    columns: int,
    cells: Sequence[BoundedRecord],
    width: int,
    height: int,
    label: str,
) -> None:
    if not 1 <= rows <= MAX_COLOR_GRID_SIZE or not 1 <= columns <= MAX_COLOR_GRID_SIZE:
        raise SignalCorrelationError(f"{label} grid dimensions are unsafe")
    if len(cells) != rows * columns:
        raise SignalCorrelationError(f"{label} grid size is inconsistent")
    _validate_bounds(cells, width, height, label)


def _validate_bounds(
    records: Sequence[BoundedRecord], width: int, height: int, label: str
) -> None:
    if any(
        record.x_start < 0 or record.y_start < 0
        or record.x_start >= record.x_end or record.y_start >= record.y_end
        or record.x_end > width or record.y_end > height
        for record in records
    ):
        raise SignalCorrelationError(f"{label} contains invalid bounds")
