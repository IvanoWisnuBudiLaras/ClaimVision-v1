"""Pattern sensitivity, bounds, memory, and determinism tests for texture."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from claimvision.memory import ImageHandle
from claimvision.vision import (
    TextureAnalysis,
    TextureAnalysisError,
    TextureAnalyzer,
    TexturePattern,
)


def _analyze(
    image: NDArray[np.uint8], analyzer: TextureAnalyzer | None = None
) -> TextureAnalysis:
    selected = TextureAnalyzer() if analyzer is None else analyzer
    with ImageHandle(image) as handle, handle.view() as view:
        return selected.analyze(view)


def test_directional_line_is_classified_as_scratch_without_mutation() -> None:
    """A localized line should create a strong directional Gabor response."""
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.line(image, (3, 8), (28, 8), (255, 255, 255), 2)
    original = image.copy()
    first = _analyze(image)
    second = _analyze(image)
    assert first == second
    assert first.scratch_cell_count >= 1
    assert max(cell.scratch_score for cell in first.texture_grid) > 0.7
    assert len(first.orientation_responses) == 4
    np.testing.assert_array_equal(image, original)


def test_circular_disturbance_is_classified_as_dent_like() -> None:
    """A local multi-directional ring should produce a dent-like candidate."""
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.circle(image, (16, 16), 10, (245, 245, 245), 2)
    result = _analyze(image)
    assert result.dent_cell_count >= 1
    assert max(cell.dent_score for cell in result.texture_grid) > 0.6
    assert all(
        cell.pattern in TexturePattern for cell in result.texture_grid
    )


def test_uniform_image_has_no_candidate_damage_pattern() -> None:
    """A flat field should not create scratch or dent candidates."""
    image = np.full((64, 96, 3), 100, dtype=np.uint8)
    result = _analyze(image)
    assert result.anomalous_cell_count == 0
    assert result.global_mean_energy < 0.001
    assert all(item.mean_energy < 0.001 for item in result.orientation_responses)


def test_analysis_resize_preserves_source_grid_coordinates() -> None:
    """Downsampled filtering should still report bounds in source pixels."""
    image = np.zeros((256, 512, 3), dtype=np.uint8)
    result = _analyze(image, TextureAnalyzer(max_edge_pixels=64))
    assert (result.analysis_width, result.analysis_height) == (64, 32)
    assert (result.source_width, result.source_height) == (512, 256)
    assert result.texture_grid[-1].x_end == 512
    assert result.texture_grid[-1].y_end == 256


def test_tiny_image_contracts_to_nonempty_grid() -> None:
    """Images smaller than the configured grid must not create empty slices."""
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    result = _analyze(image)
    assert (result.grid_rows, result.grid_columns) == (2, 3)
    assert len(result.texture_grid) == 6
    assert all(cell.x_end > cell.x_start for cell in result.texture_grid)
    assert all(cell.y_end > cell.y_start for cell in result.texture_grid)


def test_memory_budget_is_checked_before_filtering() -> None:
    """An undersized transient budget should fail with a typed error."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(TextureAnalysisError, match="memory budget"):
        _analyze(image, TextureAnalyzer(max_buffer_bytes=1024))


def test_output_is_strictly_serializable() -> None:
    """Texture schemas should emit JSON-safe values and enum strings."""
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    dumped = _analyze(image).model_dump(mode="json")
    assert dumped["source_width"] == 16
    assert dumped["texture_grid"][0]["pattern"] == "none"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: TextureAnalyzer(orientations=(0.0,)),
        lambda: TextureAnalyzer(orientations=(0.0, 0.0)),
        lambda: TextureAnalyzer(orientations=(0.0, 180.0)),
        lambda: TextureAnalyzer(kernel_size=4),
        lambda: TextureAnalyzer(sigma=float("nan")),
        lambda: TextureAnalyzer(grid_size=0),
        lambda: TextureAnalyzer(max_edge_pixels=0),
        lambda: TextureAnalyzer(anomaly_threshold=1.1),
        lambda: TextureAnalyzer(pattern_threshold=-0.1),
    ],
)
def test_invalid_configuration_is_rejected(
    factory: Callable[[], TextureAnalyzer],
) -> None:
    """Unsafe or unstable filter parameters must fail before image access."""
    with pytest.raises(ValueError):
        factory()
