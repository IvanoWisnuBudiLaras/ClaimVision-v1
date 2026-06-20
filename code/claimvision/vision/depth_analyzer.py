"""Owned Depth-Anything-V2 inference and relative surface analysis."""

from __future__ import annotations

from types import TracebackType
from typing import Self, cast

import numpy as np
from numpy.typing import NDArray

from claimvision.config import (
    DEFAULT_BUFFER_LIMIT_BYTES,
    DEFAULT_COLOR_ANOMALY_SCALE,
    DEFAULT_COLOR_ANOMALY_THRESHOLD,
    DEFAULT_COLOR_GRID_SIZE,
    DEFAULT_DEPTH_PERCENTILES,
    DEFAULT_DEPTH_SURFACE_MAD_FLOOR,
    MAX_COLOR_GRID_SIZE,
)
from claimvision.memory import ImageView, OwnedResource
from claimvision.vision.depth_features import analyze_depth_surface
from claimvision.vision.depth_model import DepthModelLoader
from claimvision.vision.depth_models import DepthAnalysis, DepthModelSpec
from claimvision.vision.depth_preprocessing import normalize_depth, prepare_depth_input
from claimvision.vision.depth_runtime import DepthSession, run_depth_session
from claimvision.vision.errors import DepthInferenceError, DepthSessionError

FloatMap = NDArray[np.float32]


class DepthAnalyzer:
    """Own one reusable ONNX session and emit bounded depth surface summaries."""

    __slots__ = (
        "_anomaly_scale", "_anomaly_threshold", "_grid_size", "_input_name",
        "_mad_floor", "_max_buffer_bytes", "_output_name", "_percentiles",
        "_session_owner", "_spec",
    )

    def __init__(
        self,
        session_owner: OwnedResource[DepthSession],
        spec: DepthModelSpec | None = None,
        grid_size: int = DEFAULT_COLOR_GRID_SIZE,
        percentiles: tuple[float, float] = DEFAULT_DEPTH_PERCENTILES,
        max_buffer_bytes: int = DEFAULT_BUFFER_LIMIT_BYTES,
        mad_floor: float = DEFAULT_DEPTH_SURFACE_MAD_FLOOR,
        anomaly_scale: float = DEFAULT_COLOR_ANOMALY_SCALE,
        anomaly_threshold: float = DEFAULT_COLOR_ANOMALY_THRESHOLD,
    ) -> None:
        """Adopt a session and validate all bounded feature parameters."""
        try:
            input_name, output_name = _session_names(session_owner.resource)
            _validate_parameters(
                grid_size, percentiles, max_buffer_bytes,
                mad_floor, anomaly_scale, anomaly_threshold,
            )
        except (DepthSessionError, ValueError):
            session_owner.close()
            raise
        self._session_owner = session_owner
        self._spec = DepthModelSpec() if spec is None else spec
        self._input_name, self._output_name = input_name, output_name
        self._grid_size, self._percentiles = grid_size, percentiles
        self._max_buffer_bytes, self._mad_floor = max_buffer_bytes, mad_floor
        self._anomaly_scale, self._anomaly_threshold = anomaly_scale, anomaly_threshold

    @classmethod
    def from_loader(cls, loader: DepthModelLoader) -> DepthAnalyzer:
        """Create an analyzer that takes ownership of a verified model session."""
        return cls(loader.create_session(), spec=loader.spec)

    def analyze(self, view: ImageView) -> DepthAnalysis:
        """Infer relative depth and summarize local Z-axis surface variation."""
        image = view.array
        tensor = prepare_depth_input(image, self._max_buffer_bytes)
        raw_depth = self._run(tensor)
        depth, low, high = normalize_depth(raw_depth, *self._percentiles)
        summary = analyze_depth_surface(
            depth, self._grid_size, self._mad_floor,
            self._anomaly_scale, self._anomaly_threshold,
        )
        return DepthAnalysis(
            model_repo_id=self._spec.repo_id,
            model_revision=self._spec.revision,
            source_width=image.shape[1], source_height=image.shape[0],
            map_width=depth.shape[1], map_height=depth.shape[0],
            normalization_low=low, normalization_high=high,
            mean_relative_depth=summary.mean_depth,
            depth_stddev=summary.depth_stddev,
            grid_rows=summary.rows, grid_columns=summary.columns,
            surface_grid=summary.cells,
        )

    def _run(self, tensor: FloatMap) -> FloatMap:
        outputs = run_depth_session(
            self._session_owner.resource,
            self._output_name,
            self._input_name,
            tensor,
        )
        if len(outputs) != 1:
            raise DepthInferenceError("Depth model returned an invalid output count")
        output = np.asarray(outputs[0])
        while output.ndim > 2 and output.shape[0] == 1:
            output = output[0]
        if output.dtype != np.float32:
            raise DepthInferenceError("Depth model output type must be float32")
        return cast(FloatMap, output)

    def close(self) -> None:
        """Release the owned native inference session exactly once."""
        self._session_owner.close()

    def __enter__(self) -> Self:
        """Return this analyzer while its session remains owned."""
        _ = self._session_owner.resource
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the model session regardless of body success or failure."""
        self.close()


def _session_names(session: DepthSession) -> tuple[str, str]:
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise DepthSessionError("Depth session must have one input and one output")
    if inputs[0].name != "pixel_values" or outputs[0].name != "predicted_depth":
        raise DepthSessionError("Depth session names do not match the model contract")
    if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise DepthSessionError("Depth session tensors must be float32")
    return inputs[0].name, outputs[0].name


def _validate_parameters(
    grid_size: int,
    percentiles: tuple[float, float],
    max_buffer_bytes: int,
    mad_floor: float,
    anomaly_scale: float,
    anomaly_threshold: float,
) -> None:
    low, high = percentiles
    if not 1 <= grid_size <= MAX_COLOR_GRID_SIZE:
        raise ValueError("Depth grid size is outside the supported range")
    if not 0.0 <= low < high <= 100.0:
        raise ValueError("Depth normalization percentiles are invalid")
    if min(max_buffer_bytes, mad_floor, anomaly_scale) <= 0:
        raise ValueError("Depth analysis limits must be positive")
    if not 0.0 <= anomaly_threshold <= 1.0:
        raise ValueError("Depth anomaly threshold must be within zero and one")
