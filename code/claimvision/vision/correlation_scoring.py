"""Deterministic consensus scoring and pattern inference for aligned signals."""

from __future__ import annotations

from math import isfinite

from claimvision.vision.correlation_models import (
    CorrelatedCell,
    CorrelatedPattern,
    SignalWeights,
    VisionSignal,
)
from claimvision.vision.correlation_spatial import Bounds, ProjectedSignals


def normalize_weights(weights: tuple[float, float, float, float]) -> SignalWeights:
    """Validate nonnegative finite weights and normalize them to sum to one."""
    if len(weights) != len(VisionSignal):
        raise ValueError("Correlation requires exactly four signal weights")
    if not all(isfinite(value) and value >= 0.0 for value in weights):
        raise ValueError("Correlation weights must be finite and nonnegative")
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("At least one correlation weight must be positive")
    normalized = tuple(value / total for value in weights)
    return SignalWeights(
        color=normalized[0], depth=normalized[1],
        texture=normalized[2], edge=normalized[3],
    )


def build_correlated_cells(
    projected: ProjectedSignals,
    bounds: tuple[Bounds, ...],
    columns: int,
    weights: SignalWeights,
    signal_threshold: float,
    damage_threshold: float,
) -> tuple[CorrelatedCell, ...]:
    """Build row-major fused cells from aligned modal score vectors."""
    cells: list[CorrelatedCell] = []
    for index, bound in enumerate(bounds):
        values = (
            float(projected.color[index]), float(projected.depth[index]),
            float(projected.texture[index]), float(projected.edge[index]),
        )
        support = _supported_signals(values, signal_threshold)
        fused = _fused_score(values, weights, len(support))
        pattern = _pattern(
            fused, float(projected.scratch[index]), float(projected.dent[index]),
            values[1], values[3], float(projected.boundary[index]),
            signal_threshold, damage_threshold,
        )
        x0, y0, x1, y1 = bound
        cells.append(
            CorrelatedCell(
                row=index // columns, column=index % columns,
                x_start=x0, y_start=y0, x_end=x1, y_end=y1,
                color_score=values[0], depth_score=values[1],
                texture_score=values[2], edge_score=values[3],
                boundary_score=float(projected.boundary[index]),
                scratch_score=float(projected.scratch[index]),
                dent_score=float(projected.dent[index]), fused_score=fused,
                signal_count=len(support), supported_by=support, pattern=pattern,
            )
        )
    return tuple(cells)


def _fused_score(
    values: tuple[float, float, float, float],
    weights: SignalWeights,
    strong_count: int,
) -> float:
    normalized_weights = weights.color, weights.depth, weights.texture, weights.edge
    base = sum(
        value * weight
        for value, weight in zip(values, normalized_weights, strict=True)
    )
    agreement = strong_count / len(values)
    fused = (base + max(values) * agreement) / (1.0 + agreement)
    return min(1.0, max(0.0, fused))


def _supported_signals(
    values: tuple[float, float, float, float], threshold: float
) -> tuple[VisionSignal, ...]:
    signals = (
        VisionSignal.COLOR, VisionSignal.DEPTH,
        VisionSignal.TEXTURE, VisionSignal.EDGE,
    )
    return tuple(
        signal for signal, value in zip(signals, values, strict=True)
        if value >= threshold
    )


def _pattern(
    fused: float,
    scratch: float,
    dent: float,
    depth: float,
    edge: float,
    boundary: float,
    signal_threshold: float,
    damage_threshold: float,
) -> CorrelatedPattern:
    if fused < damage_threshold:
        return CorrelatedPattern.NONE
    if scratch >= signal_threshold and edge >= signal_threshold:
        return CorrelatedPattern.SCRATCH_LIKE
    if dent >= signal_threshold and depth >= signal_threshold:
        return CorrelatedPattern.DENT_LIKE
    if depth >= signal_threshold and boundary >= signal_threshold:
        return CorrelatedPattern.STRUCTURAL_DEFORMATION
    return CorrelatedPattern.MULTIMODAL_ANOMALY
