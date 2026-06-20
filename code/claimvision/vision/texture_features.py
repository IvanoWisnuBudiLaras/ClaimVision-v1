"""Bounded Gabor kernels and robust directional texture feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from claimvision.vision.errors import TextureAnalysisError

FloatArray = NDArray[np.float32]
UInt8Image = NDArray[np.uint8]
Bounds = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class GaborKernel:
    """One owned, immutable float32 kernel and its source orientation."""

    orientation_degrees: float
    values: FloatArray


@dataclass(frozen=True, slots=True)
class TextureScores:
    """Owned per-cell feature vectors derived from the orientation matrix."""

    energy: FloatArray
    dominance: FloatArray
    anomaly: FloatArray
    scratch: FloatArray
    dent: FloatArray


def build_gabor_kernels(
    orientations: tuple[float, ...],
    kernel_size: int,
    sigma: float,
    wavelength: float,
    aspect_ratio: float,
) -> tuple[GaborKernel, ...]:
    """Build normalized zero-mean float32 kernels without mutable globals."""
    kernels: list[GaborKernel] = []
    for orientation in orientations:
        values = cast(
            FloatArray,
            cv2.getGaborKernel(
                (kernel_size, kernel_size), sigma, orientation * pi / 180.0,
                wavelength, aspect_ratio, 0.0, ktype=cv2.CV_32F,
            ),
        )
        values -= np.float32(cv2.mean(values)[0])
        norm = float(np.sum(np.abs(values), dtype=np.float32))
        if not isfinite(norm) or norm <= float(np.finfo(np.float32).eps):
            raise TextureAnalysisError("Gabor kernel normalization failed")
        values /= np.float32(norm)
        values.setflags(write=False)
        kernels.append(GaborKernel(orientation, values))
    return tuple(kernels)


def gabor_cell_energies(
    gray: UInt8Image,
    kernels: tuple[GaborKernel, ...],
    rows: int,
    columns: int,
) -> FloatArray:
    """Filter one orientation at a time and retain only bounded cell means."""
    y_edges = np.linspace(0, gray.shape[0], rows + 1, dtype=np.int32)
    x_edges = np.linspace(0, gray.shape[1], columns + 1, dtype=np.int32)
    energies = np.empty((rows * columns, len(kernels)), dtype=np.float32)
    for orientation_index, kernel in enumerate(kernels):
        response = cast(
            FloatArray,
            cv2.filter2D(
                gray, cv2.CV_32F, kernel.values, borderType=cv2.BORDER_REFLECT101
            ),
        )
        np.abs(response, out=response)
        _fill_cell_means(response, energies, orientation_index, x_edges, y_edges)
    if not np.isfinite(energies).all():
        raise TextureAnalysisError("Gabor responses contain invalid values")
    return energies


def score_texture(
    energies: FloatArray, mad_floor: float, anomaly_scale: float
) -> TextureScores:
    """Calculate robust anomaly and directional candidate pattern scores."""
    energy = cast(FloatArray, np.mean(energies, axis=1, dtype=np.float32))
    ordered = cast(FloatArray, np.sort(energies, axis=1))
    peak, second = ordered[:, -1], ordered[:, -2]
    dominance_raw = (peak - second) / np.maximum(peak, np.float32(mad_floor))
    distance = np.abs(energy - np.float32(np.median(energy)))
    mad = max(float(np.median(distance)), mad_floor)
    normalized = distance / np.float32(mad)
    anomaly = np.float32(1.0) - np.exp(-normalized / np.float32(anomaly_scale))
    anomaly = np.clip(anomaly, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    dominance = cast(
        FloatArray,
        np.clip(
            dominance_raw, np.float32(0.0), np.float32(1.0)
        ).astype(np.float32),
    )
    scratch = (anomaly * dominance).astype(np.float32)
    dent = (anomaly * (1.0 - dominance)).astype(np.float32)
    return TextureScores(energy, dominance, anomaly, scratch, dent)


def source_bounds(
    width: int, height: int, rows: int, columns: int
) -> tuple[Bounds, ...]:
    """Return nonempty row-major cells expressed in source coordinates."""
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


def _fill_cell_means(
    response: FloatArray,
    energies: FloatArray,
    orientation_index: int,
    x_edges: NDArray[np.int32],
    y_edges: NDArray[np.int32],
) -> None:
    columns = len(x_edges) - 1
    for index in range(energies.shape[0]):
        row, column = divmod(index, columns)
        x0, x1 = int(x_edges[column]), int(x_edges[column + 1])
        y0, y1 = int(y_edges[row]), int(y_edges[row + 1])
        energies[index, orientation_index] = cv2.mean(response[y0:y1, x0:x1])[0]
