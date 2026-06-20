"""Determinism, anomaly sensitivity, and ownership tests for RGB analysis."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from claimvision.memory import ImageHandle
from claimvision.vision import ColorAnalyzer


def test_dominant_colors_are_deterministic_and_proportional() -> None:
    """Quantized modes should preserve stable ordering and sampled fractions."""
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[:, :30] = (250, 10, 10)
    image[:, 30:] = (10, 10, 250)
    with ImageHandle(image) as handle, handle.view() as view:
        first = ColorAnalyzer(color_count=2).analyze(view)
        second = ColorAnalyzer(color_count=2).analyze(view)
    assert first == second
    assert first.dominant_colors[0].fraction == pytest.approx(0.75)
    assert first.dominant_colors[1].fraction == pytest.approx(0.25)
    assert first.dominant_colors[0].red > first.dominant_colors[0].blue


def test_local_color_patch_is_anomalous_without_mutating_image() -> None:
    """One distinct grid cell should score highly against a uniform baseline."""
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    image[:10, :10] = (255, 255, 255)
    original = image.copy()
    with ImageHandle(image) as handle, handle.view() as view:
        result = ColorAnalyzer(grid_size=8).analyze(view)
    assert result.anomaly_grid[0].anomalous
    assert result.anomaly_grid[0].anomaly_score > 0.95
    assert result.anomalous_cell_count == 1
    np.testing.assert_array_equal(image, original)


def test_uniform_image_has_no_anomalous_cells() -> None:
    """A flat RGB field should produce zero robust grid distance."""
    image = np.full((32, 48, 3), (40, 80, 120), dtype=np.uint8)
    with ImageHandle(image) as handle, handle.view() as view:
        result = ColorAnalyzer().analyze(view)
    assert result.anomalous_cell_count == 0
    assert all(cell.anomaly_score == 0.0 for cell in result.anomaly_grid)


def test_tiny_image_uses_nonempty_dynamic_grid() -> None:
    """Grid dimensions should contract rather than create empty slices."""
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    with ImageHandle(image) as handle, handle.view() as view:
        result = ColorAnalyzer(grid_size=8).analyze(view)
    assert (result.grid_rows, result.grid_columns) == (2, 3)
    assert len(result.anomaly_grid) == 6
    assert all(cell.x_end > cell.x_start for cell in result.anomaly_grid)
    assert all(cell.y_end > cell.y_start for cell in result.anomaly_grid)


def test_sampling_is_bounded_for_large_image() -> None:
    """Dominant-color working data must respect the configured pixel cap."""
    image = np.zeros((1024, 1024, 3), dtype=np.uint8)
    with ImageHandle(image) as handle, handle.view() as view:
        result = ColorAnalyzer(sample_pixels=4096).analyze(view)
    assert result.sampled_pixels <= 4096


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ColorAnalyzer(color_count=0),
        lambda: ColorAnalyzer(quantization_bits=7),
        lambda: ColorAnalyzer(sample_pixels=0),
        lambda: ColorAnalyzer(grid_size=0),
        lambda: ColorAnalyzer(anomaly_threshold=1.1),
        lambda: ColorAnalyzer(mad_floor=0.0),
    ],
)
def test_invalid_configuration_is_rejected(
    factory: Callable[[], ColorAnalyzer],
) -> None:
    """Configuration limits should fail before image access."""
    with pytest.raises(ValueError):
        factory()
