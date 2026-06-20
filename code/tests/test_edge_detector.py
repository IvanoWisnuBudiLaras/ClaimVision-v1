"""Canny adaptation, boundary geometry, limits, and ownership tests."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from claimvision.memory import ImageHandle
from claimvision.vision import (
    BoundaryCandidate,
    BoundaryPoint,
    EdgeAnalysis,
    EdgeAnalysisError,
    EdgeDetector,
)


def _analyze(
    image: NDArray[np.uint8], detector: EdgeDetector | None = None
) -> EdgeAnalysis:
    selected = EdgeDetector() if detector is None else detector
    with ImageHandle(image) as handle, handle.view() as view:
        return selected.analyze(view)


def test_rectangle_produces_one_deterministic_source_boundary() -> None:
    """Inner and outer Canny traces should collapse to one closed candidate."""
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.rectangle(image, (16, 20), (70, 80), (245, 245, 245), 3)
    original = image.copy()
    first, second = _analyze(image), _analyze(image)
    assert first == second
    assert (first.canny_lower_threshold, first.canny_upper_threshold) == (85, 170)
    assert len(first.boundary_candidates) == 1
    boundary = first.boundary_candidates[0]
    assert boundary.x_start <= 16 < boundary.x_end
    assert boundary.y_start <= 20 < boundary.y_end
    assert len(boundary.polygon) == 4
    assert first.anomalous_cell_count > 0
    np.testing.assert_array_equal(image, original)


def test_uniform_image_has_no_edges_or_boundaries() -> None:
    """A constant field should remain empty after blur, Canny, and closing."""
    image = np.full((64, 96, 3), 100, dtype=np.uint8)
    result = _analyze(image)
    assert result.edge_pixel_count == 0
    assert result.global_edge_density == 0.0
    assert result.anomalous_cell_count == 0
    assert result.boundary_candidates == ()


def test_open_line_uses_bounded_closed_envelope() -> None:
    """Degenerate two-point contour approximation should get a valid envelope."""
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.line(image, (8, 8), (100, 90), (250, 250, 250), 2)
    result = _analyze(image, EdgeDetector(polygon_point_limit=3))
    assert len(result.boundary_candidates) == 1
    assert len(result.boundary_candidates[0].polygon) == 3


def test_resize_preserves_source_coordinates_and_output_limits() -> None:
    """Analysis downsampling must not leak into reported boundary coordinates."""
    image = np.full((1024, 1536, 3), 128, dtype=np.uint8)
    cv2.circle(image, (768, 512), 180, (245, 245, 245), 8)
    result = _analyze(image, EdgeDetector(max_edge_pixels=384, boundary_limit=2))
    assert (result.analysis_width, result.analysis_height) == (384, 256)
    boundary = result.boundary_candidates[0]
    assert boundary.x_start < 768 < boundary.x_end
    assert boundary.y_start < 512 < boundary.y_end
    assert len(result.boundary_candidates) <= 2


def test_dense_adversarial_texture_has_bounded_output() -> None:
    """High component counts must not create unbounded Python contour objects."""
    image = np.random.default_rng(7).integers(
        0, 256, size=(256, 256, 3), dtype=np.uint8
    )
    result = _analyze(image)
    assert len(result.boundary_candidates) <= 32
    assert all(len(item.polygon) <= 32 for item in result.boundary_candidates)
    assert result.edge_pixel_count <= result.analysis_width * result.analysis_height


def test_tiny_image_contracts_to_nonempty_grid() -> None:
    """Small valid RGB inputs should avoid empty grid slices."""
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    result = _analyze(image)
    assert (result.grid_rows, result.grid_columns) == (2, 3)
    assert len(result.edge_grid) == 6


def test_memory_budget_is_checked_before_component_labeling() -> None:
    """An unsafe component worst case should fail with a typed error."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(EdgeAnalysisError, match="memory budget"):
        _analyze(image, EdgeDetector(max_buffer_bytes=1024))


def test_output_is_json_safe_and_boundary_schema_rejects_inversion() -> None:
    """External edge data must serialize strictly and reject invalid geometry."""
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    dumped = _analyze(image).model_dump(mode="json")
    assert dumped["source_width"] == 16
    with pytest.raises(ValidationError, match="inverted"):
        BoundaryCandidate(
            rank=1, x_start=5, y_start=0, x_end=4, y_end=2,
            area_fraction=0.1, perimeter_pixels=2.0, edge_density=0.2,
            solidity=0.5, compactness=0.5, boundary_score=0.5,
            polygon=(BoundaryPoint(x=5, y=0), BoundaryPoint(x=5, y=1),
                     BoundaryPoint(x=5, y=2)),
        )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EdgeDetector(canny_sigma=0.0),
        lambda: EdgeDetector(canny_sigma=float("nan")),
        lambda: EdgeDetector(blur_kernel=4),
        lambda: EdgeDetector(close_kernel=17),
        lambda: EdgeDetector(grid_size=0),
        lambda: EdgeDetector(max_edge_pixels=769),
        lambda: EdgeDetector(max_buffer_bytes=0),
        lambda: EdgeDetector(min_area_fraction=0.9, max_area_fraction=0.2),
        lambda: EdgeDetector(boundary_limit=65),
        lambda: EdgeDetector(polygon_point_limit=2),
        lambda: EdgeDetector(density_mad_floor=0.0),
        lambda: EdgeDetector(anomaly_threshold=1.1),
    ],
)
def test_invalid_configuration_is_rejected(
    factory: Callable[[], EdgeDetector],
) -> None:
    """Unsafe dimensions, kernels, scoring, and output limits fail early."""
    with pytest.raises(ValueError):
        factory()
