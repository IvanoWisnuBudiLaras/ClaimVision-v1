"""Spatial alignment, consensus, pattern, region, and security tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest

from claimvision.vision.correlation_models import (
    CorrelatedPattern,
    SignalCorrelation,
    VisionSignal,
)
from claimvision.vision.correlator import SignalCorrelator
from claimvision.vision.errors import SignalCorrelationError
from tests.correlation_fixtures import VisionBundle, make_bundle


def _correlate(
    bundle: VisionBundle, correlator: SignalCorrelator | None = None
) -> SignalCorrelation:
    selected = SignalCorrelator() if correlator is None else correlator
    return selected.correlate(
        bundle.color, bundle.depth, bundle.texture, bundle.edge
    )


def test_four_aligned_modalities_produce_one_high_confidence_region() -> None:
    """Spatially coincident strong evidence should survive conservative fusion."""
    scores = (0.9, 0.0, 0.0, 0.0)
    result = _correlate(
        make_bundle(
            color_scores=scores, depth_scores=scores,
            texture_scores=scores, edge_scores=scores,
        )
    )
    cell = result.correlated_grid[0]
    assert cell.fused_score == pytest.approx(0.9)
    assert cell.supported_by == tuple(VisionSignal)
    assert cell.pattern is CorrelatedPattern.MULTIMODAL_ANOMALY
    assert result.overall_damage_score == pytest.approx(0.9)
    assert len(result.regions) == 1


def test_disjoint_single_modal_anomalies_do_not_create_regions() -> None:
    """Strong scores in different source quadrants must not manufacture consensus."""
    result = _correlate(
        make_bundle(
            color_scores=(1.0, 0.0, 0.0, 0.0),
            depth_scores=(0.0, 1.0, 0.0, 0.0),
            texture_scores=(0.0, 0.0, 1.0, 0.0),
            edge_scores=(0.0, 0.0, 0.0, 1.0),
        )
    )
    assert result.regions == ()
    maximum = max(cell.fused_score for cell in result.correlated_grid)
    assert maximum == pytest.approx(0.4)


def test_depth_map_coordinates_align_with_source_boundary() -> None:
    """A 40x40 depth cell must align with its corresponding 80x80 source cell."""
    scores = (0.9, 0.0, 0.0, 0.0)
    result = _correlate(make_bundle(depth_scores=scores, boundary_score=0.9))
    cell = result.correlated_grid[0]
    assert cell.depth_score == pytest.approx(0.9)
    assert cell.boundary_score == pytest.approx(0.9)
    assert cell.pattern is CorrelatedPattern.STRUCTURAL_DEFORMATION
    assert len(result.regions) == 1


@pytest.mark.parametrize(
    ("bundle", "expected"),
    [
        (
            make_bundle(
                texture_scores=(0.9, 0.0, 0.0, 0.0),
                scratch_scores=(0.9, 0.0, 0.0, 0.0),
                edge_scores=(0.9, 0.0, 0.0, 0.0),
            ),
            CorrelatedPattern.SCRATCH_LIKE,
        ),
        (
            make_bundle(
                texture_scores=(0.9, 0.0, 0.0, 0.0),
                dent_scores=(0.9, 0.0, 0.0, 0.0),
                depth_scores=(0.9, 0.0, 0.0, 0.0),
            ),
            CorrelatedPattern.DENT_LIKE,
        ),
    ],
)
def test_specific_patterns_require_two_supporting_modalities(
    bundle: VisionBundle, expected: CorrelatedPattern
) -> None:
    """Scratch and dent labels should require aligned edge or depth support."""
    assert _correlate(bundle).correlated_grid[0].pattern is expected


def test_adjacent_threshold_cells_form_one_region() -> None:
    """Eight-neighbor threshold cells should become one bounded region."""
    scores = (0.9, 0.9, 0.0, 0.0)
    result = _correlate(make_bundle(depth_scores=scores, edge_scores=scores))
    assert len(result.regions) == 1
    assert len(result.regions[0].cells) == 32
    assert result.regions[0].x_start == 0
    assert result.regions[0].x_end == 80
    assert result.regions[0].y_end == 40


def test_custom_weights_are_normalized_and_serialized() -> None:
    """Positive caller weights should be normalized without changing ordering."""
    correlator = SignalCorrelator(weights=(0.0, 2.0, 0.0, 2.0))
    result = _correlate(make_bundle(), correlator)
    assert correlator.weights.depth == pytest.approx(0.5)
    assert correlator.weights.edge == pytest.approx(0.5)
    assert result.model_dump(mode="json")["weights"]["color"] == 0.0


def test_mismatched_dimensions_and_malformed_grids_are_rejected() -> None:
    """Untrusted external models cannot bypass alignment and grid invariants."""
    bundle = make_bundle()
    mismatched = bundle.texture.model_copy(update={"source_width": 81})
    with pytest.raises(SignalCorrelationError, match="dimensions"):
        SignalCorrelator().correlate(
            bundle.color, bundle.depth, mismatched, bundle.edge
        )
    malformed = bundle.depth.model_copy(update={"grid_rows": 3})
    with pytest.raises(SignalCorrelationError, match="size"):
        SignalCorrelator().correlate(
            bundle.color, malformed, bundle.texture, bundle.edge
        )


def test_invalid_source_cell_bounds_are_rejected() -> None:
    """Copied models with inverted cell bounds must fail before projection."""
    bundle = make_bundle()
    invalid_cell = bundle.color.anomaly_grid[0].model_copy(update={"x_end": 0})
    invalid_color = bundle.color.model_copy(
        update={"anomaly_grid": (invalid_cell, *bundle.color.anomaly_grid[1:])}
    )
    with pytest.raises(SignalCorrelationError, match="bounds"):
        SignalCorrelator().correlate(
            invalid_color, bundle.depth, bundle.texture, bundle.edge
        )


def test_nonfinite_scores_and_outside_boundaries_are_rejected() -> None:
    """Copied external models cannot inject NaN scores or escaped geometry."""
    bundle = make_bundle(boundary_score=0.8)
    invalid_cell = bundle.texture.texture_grid[0].model_copy(
        update={"anomaly_score": float("nan")}
    )
    invalid_texture = bundle.texture.model_copy(
        update={"texture_grid": (invalid_cell, *bundle.texture.texture_grid[1:])}
    )
    with pytest.raises(SignalCorrelationError, match="scores"):
        SignalCorrelator().correlate(
            bundle.color, bundle.depth, invalid_texture, bundle.edge
        )
    boundary = bundle.edge.boundary_candidates[0].model_copy(update={"x_end": 81})
    invalid_edge = bundle.edge.model_copy(update={"boundary_candidates": (boundary,)})
    with pytest.raises(SignalCorrelationError, match="bounds"):
        SignalCorrelator().correlate(
            bundle.color, bundle.depth, bundle.texture, invalid_edge
        )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SignalCorrelator(grid_size=0),
        lambda: SignalCorrelator(region_limit=65),
        lambda: SignalCorrelator(signal_threshold=float("nan")),
        lambda: SignalCorrelator(damage_threshold=1.1),
        lambda: SignalCorrelator(weights=(0.0, 0.0, 0.0, 0.0)),
        lambda: SignalCorrelator(weights=(1.0, -1.0, 1.0, 1.0)),
        lambda: SignalCorrelator(
            weights=cast(tuple[float, float, float, float], (1.0, 1.0, 1.0))
        ),
    ],
)
def test_invalid_configuration_is_rejected(
    factory: Callable[[], SignalCorrelator],
) -> None:
    """Unsafe dimensions, thresholds, and weight vectors must fail early."""
    with pytest.raises(ValueError):
        factory()
