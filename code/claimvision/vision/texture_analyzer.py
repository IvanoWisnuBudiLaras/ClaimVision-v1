"""Memory-bounded Gabor texture and candidate damage-pattern analysis."""

from __future__ import annotations

from math import isfinite
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from claimvision.config import (
    DEFAULT_BUFFER_LIMIT_BYTES,
    DEFAULT_COLOR_ANOMALY_SCALE,
    DEFAULT_COLOR_ANOMALY_THRESHOLD,
    DEFAULT_COLOR_GRID_SIZE,
    DEFAULT_TEXTURE_ASPECT_RATIO,
    DEFAULT_TEXTURE_EDGE_PIXELS,
    DEFAULT_TEXTURE_KERNEL_SIZE,
    DEFAULT_TEXTURE_MAD_FLOOR,
    DEFAULT_TEXTURE_ORIENTATIONS,
    DEFAULT_TEXTURE_PATTERN_THRESHOLD,
    DEFAULT_TEXTURE_SIGMA,
    DEFAULT_TEXTURE_WAVELENGTH,
    MAX_COLOR_GRID_SIZE,
    MAX_TEXTURE_EDGE_PIXELS,
    MAX_TEXTURE_KERNEL_SIZE,
    MAX_TEXTURE_ORIENTATION_COUNT,
)
from claimvision.memory import ImageView
from claimvision.vision.errors import TextureAnalysisError
from claimvision.vision.texture_builders import (
    build_orientation_models,
    build_texture_cells,
)
from claimvision.vision.texture_features import (
    TextureScores,
    build_gabor_kernels,
    gabor_cell_energies,
    score_texture,
    source_bounds,
)
from claimvision.vision.texture_models import (
    TextureAnalysis,
)

UInt8Image = NDArray[np.uint8]


class TextureAnalyzer:
    """Analyze one borrowed RGB image without retaining its pixel buffer."""

    __slots__ = (
        "_anomaly_scale", "_anomaly_threshold", "_grid_size", "_kernels",
        "_mad_floor", "_max_buffer_bytes", "_max_edge", "_pattern_threshold",
    )

    def __init__(
        self,
        orientations: tuple[float, ...] = DEFAULT_TEXTURE_ORIENTATIONS,
        kernel_size: int = DEFAULT_TEXTURE_KERNEL_SIZE,
        sigma: float = DEFAULT_TEXTURE_SIGMA,
        wavelength: float = DEFAULT_TEXTURE_WAVELENGTH,
        aspect_ratio: float = DEFAULT_TEXTURE_ASPECT_RATIO,
        grid_size: int = DEFAULT_COLOR_GRID_SIZE,
        max_edge_pixels: int = DEFAULT_TEXTURE_EDGE_PIXELS,
        max_buffer_bytes: int = DEFAULT_BUFFER_LIMIT_BYTES,
        mad_floor: float = DEFAULT_TEXTURE_MAD_FLOOR,
        anomaly_scale: float = DEFAULT_COLOR_ANOMALY_SCALE,
        anomaly_threshold: float = DEFAULT_COLOR_ANOMALY_THRESHOLD,
        pattern_threshold: float = DEFAULT_TEXTURE_PATTERN_THRESHOLD,
    ) -> None:
        """Validate bounded parameters and own one immutable Gabor bank."""
        _validate_parameters(
            orientations, kernel_size, sigma, wavelength, aspect_ratio,
            grid_size, max_edge_pixels, max_buffer_bytes, mad_floor,
            anomaly_scale, anomaly_threshold, pattern_threshold,
        )
        try:
            self._kernels = build_gabor_kernels(
                orientations, kernel_size, sigma, wavelength, aspect_ratio
            )
        except (cv2.error, MemoryError) as error:
            raise TextureAnalysisError("Gabor kernel construction failed") from error
        self._grid_size, self._max_edge = grid_size, max_edge_pixels
        self._max_buffer_bytes, self._mad_floor = max_buffer_bytes, mad_floor
        self._anomaly_scale, self._anomaly_threshold = anomaly_scale, anomaly_threshold
        self._pattern_threshold = pattern_threshold

    def analyze(self, view: ImageView) -> TextureAnalysis:
        """Return serializable local Gabor energies and candidate patterns."""
        source = view.array
        try:
            working = _resize_for_analysis(source, self._max_edge)
        except (cv2.error, MemoryError) as error:
            raise TextureAnalysisError("Texture image resize failed") from error
        _enforce_buffer_budget(working, self._max_buffer_bytes)
        try:
            gray = cast(UInt8Image, cv2.cvtColor(working, cv2.COLOR_RGB2GRAY))
            rows = min(self._grid_size, gray.shape[0])
            columns = min(self._grid_size, gray.shape[1])
            energies = gabor_cell_energies(gray, self._kernels, rows, columns)
        except (cv2.error, MemoryError) as error:
            raise TextureAnalysisError("Gabor texture analysis failed") from error
        scores = score_texture(energies, self._mad_floor, self._anomaly_scale)
        return self._build_analysis(source, working, rows, columns, energies, scores)

    def _build_analysis(
        self, source: UInt8Image, working: UInt8Image, rows: int, columns: int,
        energies: NDArray[np.float32], scores: TextureScores,
    ) -> TextureAnalysis:
        responses = build_orientation_models(energies, self._kernels)
        bounds = source_bounds(source.shape[1], source.shape[0], rows, columns)
        cells = build_texture_cells(
            scores, bounds, columns, self._anomaly_threshold, self._pattern_threshold
        )
        return TextureAnalysis(
            source_width=source.shape[1], source_height=source.shape[0],
            analysis_width=working.shape[1], analysis_height=working.shape[0],
            grid_rows=rows, grid_columns=columns,
            global_mean_energy=float(np.mean(energies, dtype=np.float32)),
            orientation_responses=responses, texture_grid=cells,
        )


def _resize_for_analysis(image: UInt8Image, max_edge: int) -> UInt8Image:
    height, width = image.shape[:2]
    if max(height, width) <= max_edge:
        return image
    scale = max_edge / max(height, width)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cast(UInt8Image, cv2.resize(image, size, interpolation=cv2.INTER_AREA))


def _enforce_buffer_budget(image: UInt8Image, limit: int) -> None:
    # REASON: At peak, analysis owns RGB, grayscale, and one float32 response.
    required = image.size + image.shape[0] * image.shape[1] * 5
    if required > limit:
        raise TextureAnalysisError("Texture working buffers exceed memory budget")


def _validate_parameters(
    orientations: tuple[float, ...], kernel_size: int, sigma: float,
    wavelength: float, aspect_ratio: float, grid_size: int,
    max_edge: int, max_buffer: int, mad_floor: float, anomaly_scale: float,
    anomaly_threshold: float, pattern_threshold: float,
) -> None:
    valid_orientations = (
        2 <= len(orientations) <= MAX_TEXTURE_ORIENTATION_COUNT
        and len(set(orientations)) == len(orientations)
        and all(isfinite(value) and 0.0 <= value < 180.0 for value in orientations)
    )
    if not valid_orientations:
        raise ValueError("Texture orientations are invalid")
    if kernel_size % 2 == 0 or not 3 <= kernel_size <= MAX_TEXTURE_KERNEL_SIZE:
        raise ValueError("Texture kernel size must be a supported odd value")
    scales = sigma, wavelength, aspect_ratio
    if not all(isfinite(value) and value > 0 for value in scales):
        raise ValueError("Texture kernel scales must be finite and positive")
    if not 1 <= grid_size <= MAX_COLOR_GRID_SIZE:
        raise ValueError("Texture grid size is outside the supported range")
    if not 1 <= max_edge <= MAX_TEXTURE_EDGE_PIXELS or max_buffer <= 0:
        raise ValueError("Texture memory limits are invalid")
    if not all(isfinite(value) and value > 0 for value in (mad_floor, anomaly_scale)):
        raise ValueError("Texture scoring scales must be finite and positive")
    thresholds = anomaly_threshold, pattern_threshold
    if not all(0.0 <= value <= 1.0 for value in thresholds):
        raise ValueError("Texture score thresholds must be within zero and one")
