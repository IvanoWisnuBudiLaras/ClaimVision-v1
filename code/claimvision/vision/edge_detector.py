"""Adaptive Canny analysis with bounded local density and contour outputs."""

from __future__ import annotations

from math import isfinite

import cv2
import numpy as np

from claimvision.config import (
    DEFAULT_BUFFER_LIMIT_BYTES,
    DEFAULT_COLOR_ANOMALY_SCALE,
    DEFAULT_COLOR_ANOMALY_THRESHOLD,
    DEFAULT_COLOR_GRID_SIZE,
    DEFAULT_EDGE_BLUR_KERNEL,
    DEFAULT_EDGE_BOUNDARY_LIMIT,
    DEFAULT_EDGE_CANNY_SIGMA,
    DEFAULT_EDGE_CLOSE_KERNEL,
    DEFAULT_EDGE_DENSITY_MAD_FLOOR,
    DEFAULT_EDGE_MAX_AREA_FRACTION,
    DEFAULT_EDGE_MIN_AREA_FRACTION,
    DEFAULT_EDGE_POLYGON_POINT_LIMIT,
    EDGE_ANALYSIS_MAX_PIXELS,
    MAX_COLOR_GRID_SIZE,
    MAX_EDGE_KERNEL_SIZE,
    MAX_EDGE_OUTPUT_LIMIT,
)
from claimvision.memory import ImageView
from claimvision.vision.edge_boundaries import extract_boundary_candidates
from claimvision.vision.edge_features import (
    EdgeWorkspace,
    FloatArray,
    edge_anomaly_scores,
    edge_cell_densities,
    prepare_edge_workspace,
    source_bounds,
)
from claimvision.vision.edge_models import BoundaryCandidate, EdgeAnalysis, EdgeCell
from claimvision.vision.errors import EdgeAnalysisError


class EdgeDetector:
    """Extract bounded edge evidence without retaining borrowed source pixels."""

    __slots__ = (
        "_anomaly_scale", "_anomaly_threshold", "_blur_kernel",
        "_boundary_limit", "_canny_sigma", "_close_kernel", "_grid_size",
        "_mad_floor", "_max_area", "_max_buffer", "_max_edge", "_min_area",
        "_point_limit",
    )

    def __init__(
        self,
        canny_sigma: float = DEFAULT_EDGE_CANNY_SIGMA,
        blur_kernel: int = DEFAULT_EDGE_BLUR_KERNEL,
        close_kernel: int = DEFAULT_EDGE_CLOSE_KERNEL,
        grid_size: int = DEFAULT_COLOR_GRID_SIZE,
        max_edge_pixels: int = EDGE_ANALYSIS_MAX_PIXELS,
        max_buffer_bytes: int = DEFAULT_BUFFER_LIMIT_BYTES,
        min_area_fraction: float = DEFAULT_EDGE_MIN_AREA_FRACTION,
        max_area_fraction: float = DEFAULT_EDGE_MAX_AREA_FRACTION,
        boundary_limit: int = DEFAULT_EDGE_BOUNDARY_LIMIT,
        polygon_point_limit: int = DEFAULT_EDGE_POLYGON_POINT_LIMIT,
        density_mad_floor: float = DEFAULT_EDGE_DENSITY_MAD_FLOOR,
        anomaly_scale: float = DEFAULT_COLOR_ANOMALY_SCALE,
        anomaly_threshold: float = DEFAULT_COLOR_ANOMALY_THRESHOLD,
    ) -> None:
        """Validate resource limits and adaptive edge-scoring parameters."""
        _validate_parameters(
            canny_sigma, blur_kernel, close_kernel, grid_size, max_edge_pixels,
            max_buffer_bytes, min_area_fraction, max_area_fraction,
            boundary_limit, polygon_point_limit, density_mad_floor,
            anomaly_scale, anomaly_threshold,
        )
        self._canny_sigma, self._blur_kernel = canny_sigma, blur_kernel
        self._close_kernel, self._grid_size = close_kernel, grid_size
        self._max_edge, self._max_buffer = max_edge_pixels, max_buffer_bytes
        self._min_area, self._max_area = min_area_fraction, max_area_fraction
        self._boundary_limit, self._point_limit = boundary_limit, polygon_point_limit
        self._mad_floor, self._anomaly_scale = density_mad_floor, anomaly_scale
        self._anomaly_threshold = anomaly_threshold

    def analyze(self, view: ImageView) -> EdgeAnalysis:
        """Return adaptive Canny, density-grid, and closed-boundary evidence."""
        source = view.array
        try:
            workspace = prepare_edge_workspace(
                source, self._max_edge, self._max_buffer,
                self._blur_kernel, self._close_kernel, self._canny_sigma,
            )
            rows = min(self._grid_size, workspace.height)
            columns = min(self._grid_size, workspace.width)
            densities = edge_cell_densities(workspace.edges, rows, columns)
            scores = edge_anomaly_scores(
                densities, self._mad_floor, self._anomaly_scale
            )
            cells = _build_cells(
                densities, scores,
                source_bounds(source.shape[1], source.shape[0], rows, columns),
                columns, self._anomaly_threshold,
            )
            boundaries = self._boundaries(workspace, source.shape[1], source.shape[0])
            return _analysis_model(source.shape[1], source.shape[0], workspace, cells,
                                   boundaries, rows, columns)
        except EdgeAnalysisError:
            raise
        except (cv2.error, MemoryError, ValueError) as error:
            raise EdgeAnalysisError("Canny edge analysis failed") from error

    def _boundaries(
        self, workspace: EdgeWorkspace, width: int, height: int
    ) -> tuple[BoundaryCandidate, ...]:
        return extract_boundary_candidates(
            workspace.closed_edges, workspace.edges, width, height,
            self._min_area, self._max_area,
            self._boundary_limit, self._point_limit,
        )


def _build_cells(
    densities: FloatArray,
    scores: FloatArray,
    bounds: tuple[tuple[int, int, int, int], ...],
    columns: int,
    threshold: float,
) -> tuple[EdgeCell, ...]:
    cells: list[EdgeCell] = []
    for index, (density, score, bound) in enumerate(
        zip(densities, scores, bounds, strict=True)
    ):
        x0, y0, x1, y1 = bound
        cells.append(
            EdgeCell(
                row=index // columns, column=index % columns,
                x_start=x0, y_start=y0, x_end=x1, y_end=y1,
                edge_density=float(density), anomaly_score=float(score),
                anomalous=float(score) >= threshold,
            )
        )
    return tuple(cells)


def _analysis_model(
    width: int,
    height: int,
    workspace: EdgeWorkspace,
    cells: tuple[EdgeCell, ...],
    boundaries: tuple[BoundaryCandidate, ...],
    rows: int,
    columns: int,
) -> EdgeAnalysis:
    count = int(np.count_nonzero(workspace.edges))
    return EdgeAnalysis(
        source_width=width, source_height=height,
        analysis_width=workspace.width, analysis_height=workspace.height,
        canny_lower_threshold=workspace.lower_threshold,
        canny_upper_threshold=workspace.upper_threshold,
        edge_pixel_count=count,
        global_edge_density=count / workspace.edges.size,
        grid_rows=rows, grid_columns=columns, edge_grid=cells,
        boundary_candidates=boundaries,
    )


def _validate_parameters(
    sigma: float, blur: int, close: int, grid: int, max_edge: int,
    max_buffer: int, min_area: float, max_area: float, boundary_limit: int,
    point_limit: int, mad_floor: float, anomaly_scale: float,
    anomaly_threshold: float,
) -> None:
    if not isfinite(sigma) or not 0.0 < sigma < 1.0:
        raise ValueError("Canny sigma must be finite and between zero and one")
    if blur % 2 == 0 or close % 2 == 0:
        raise ValueError("Edge kernels must be odd")
    if not 3 <= blur <= MAX_EDGE_KERNEL_SIZE or not 1 <= close <= MAX_EDGE_KERNEL_SIZE:
        raise ValueError("Edge kernels are outside the supported range")
    if not 1 <= grid <= MAX_COLOR_GRID_SIZE:
        raise ValueError("Edge grid size is outside the supported range")
    if not 1 <= max_edge <= EDGE_ANALYSIS_MAX_PIXELS:
        raise ValueError("Edge analysis dimensions are outside the safe range")
    if not 1 <= max_buffer <= DEFAULT_BUFFER_LIMIT_BYTES:
        raise ValueError("Edge transient budget is outside the safe range")
    if not 0.0 < min_area < max_area <= 1.0:
        raise ValueError("Boundary area fractions are invalid")
    if not 1 <= boundary_limit <= MAX_EDGE_OUTPUT_LIMIT:
        raise ValueError("Boundary output limit is invalid")
    if not 3 <= point_limit <= MAX_EDGE_OUTPUT_LIMIT:
        raise ValueError("Boundary polygon point limit is invalid")
    if not all(isfinite(value) and value > 0 for value in (mad_floor, anomaly_scale)):
        raise ValueError("Edge scoring scales must be finite and positive")
    if not 0.0 <= anomaly_threshold <= 1.0:
        raise ValueError("Edge anomaly threshold must be within zero and one")
