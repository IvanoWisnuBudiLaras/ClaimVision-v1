"""Cross-resolution spatial projection tests for vision signal fusion."""

import pytest

from claimvision.vision import ColorAnomalyCell, SignalCorrelator
from tests.correlation_fixtures import make_bundle


def test_heterogeneous_grid_dimensions_project_by_area() -> None:
    """A 1x1 color grid must align correctly with 2x2 grids and a 4x4 target."""
    scores = (0.9, 0.0, 0.0, 0.0)
    bundle = make_bundle(
        depth_scores=scores, texture_scores=scores, edge_scores=scores
    )
    whole = ColorAnomalyCell(
        row=0, column=0, x_start=0, y_start=0, x_end=80, y_end=80,
        mean_red=0.0, mean_green=0.0, mean_blue=0.0,
        anomaly_score=0.9, anomalous=True,
    )
    color = bundle.color.model_copy(
        update={"grid_rows": 1, "grid_columns": 1, "anomaly_grid": (whole,)}
    )
    result = SignalCorrelator(grid_size=4).correlate(
        color, bundle.depth, bundle.texture, bundle.edge
    )
    assert len(result.correlated_grid) == 16
    assert result.correlated_grid[0].fused_score == pytest.approx(0.9)
    assert result.correlated_grid[-1].color_score == pytest.approx(0.9)
    assert result.correlated_grid[-1].depth_score == 0.0
