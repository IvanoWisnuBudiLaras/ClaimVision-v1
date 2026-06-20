"""Convert bounded texture feature arrays into strict immutable schemas."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray

from claimvision.vision.texture_features import GaborKernel, TextureScores
from claimvision.vision.texture_models import (
    OrientationResponse,
    TextureCell,
    TexturePattern,
)

FloatArray = NDArray[np.float32]
Bounds = tuple[int, int, int, int]


def build_orientation_models(
    energies: FloatArray, kernels: tuple[GaborKernel, ...]
) -> tuple[OrientationResponse, ...]:
    """Build normalized global orientation response models."""
    means = cast(FloatArray, np.mean(energies, axis=0, dtype=np.float32))
    summed = float(np.sum(means, dtype=np.float32))
    total = max(summed, float(np.finfo(np.float32).eps))
    return tuple(
        OrientationResponse(
            orientation_degrees=kernel.orientation_degrees,
            mean_energy=float(means[index]),
            energy_fraction=float(means[index]) / total,
        )
        for index, kernel in enumerate(kernels)
    )


def build_texture_cells(
    scores: TextureScores,
    bounds: tuple[Bounds, ...],
    columns: int,
    anomaly_threshold: float,
    pattern_threshold: float,
) -> tuple[TextureCell, ...]:
    """Build row-major source-coordinate cells from bounded score vectors."""
    cells: list[TextureCell] = []
    for index, bound in enumerate(bounds):
        pattern = _pattern(scores, index, anomaly_threshold, pattern_threshold)
        x0, y0, x1, y1 = bound
        cells.append(
            TextureCell(
                row=index // columns, column=index % columns,
                x_start=x0, y_start=y0, x_end=x1, y_end=y1,
                mean_energy=float(scores.energy[index]),
                directional_dominance=float(scores.dominance[index]),
                anomaly_score=float(scores.anomaly[index]),
                scratch_score=float(scores.scratch[index]),
                dent_score=float(scores.dent[index]), pattern=pattern,
            )
        )
    return tuple(cells)


def _pattern(
    scores: TextureScores,
    index: int,
    anomaly_threshold: float,
    pattern_threshold: float,
) -> TexturePattern:
    if scores.scratch[index] >= pattern_threshold:
        return TexturePattern.SCRATCH_LIKE
    if scores.dent[index] >= pattern_threshold:
        return TexturePattern.DENT_LIKE
    if scores.anomaly[index] >= anomaly_threshold:
        return TexturePattern.IRREGULAR
    return TexturePattern.NONE
