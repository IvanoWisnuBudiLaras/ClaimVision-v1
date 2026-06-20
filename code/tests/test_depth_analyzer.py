"""Bounded inference, output validation, and ownership tests for depth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from claimvision.memory import ImageHandle, OwnedResource
from claimvision.vision import DepthAnalyzer, DepthInferenceError, DepthSessionError
from claimvision.vision.depth_preprocessing import depth_input_size, normalize_depth
from claimvision.vision.depth_runtime import DepthSession, SessionNode

FloatArray = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class _Node:
    name: str
    shape: tuple[str | int | None, ...]
    type: str = "tensor(float)"


class _FakeSession:
    __slots__ = ("last_tensor", "mode")

    def __init__(self, mode: str = "anomaly") -> None:
        self.mode = mode
        self.last_tensor: FloatArray | None = None

    def get_inputs(self) -> list[SessionNode]:
        if self.mode == "contract":
            return []
        return [cast(SessionNode, _Node("pixel_values", (None, 3, None, None)))]

    def get_outputs(self) -> list[SessionNode]:
        return [cast(SessionNode, _Node("predicted_depth", (None, None, None)))]

    def run(
        self, output_names: list[str], input_feed: dict[str, object]
    ) -> list[object]:
        if self.mode == "error":
            raise RuntimeError("provider failure")
        tensor = cast(FloatArray, input_feed["pixel_values"])
        self.last_tensor = tensor
        height, width = tensor.shape[-2:]
        depth = self._output(height, width)
        return [depth[None]] if self.mode != "count" else []

    def _output(self, height: int, width: int) -> FloatArray:
        if self.mode == "flat":
            return np.full((height, width), 4.0, dtype=np.float32)
        axis = np.linspace(0.0, 1.0, width, dtype=np.float32)
        depth = np.tile(axis, (height, 1))
        if self.mode == "nan":
            depth[0, 0] = np.nan
        if self.mode == "anomaly":
            patch = np.indices((height // 4, width // 4)).sum(axis=0) % 2
            depth[: height // 4, : width // 4] += patch.astype(np.float32)
        return depth.astype(np.float32)


def _owner(
    session: _FakeSession, released: list[DepthSession]
) -> OwnedResource[DepthSession]:
    return OwnedResource(cast(DepthSession, session), released.append)


def test_analysis_is_bounded_structured_and_releases_session() -> None:
    """One RGB borrow should produce a serializable grid and close its session."""
    image = np.full((80, 120, 3), 128, dtype=np.uint8)
    original = image.copy()
    session = _FakeSession()
    released: list[DepthSession] = []
    with DepthAnalyzer(_owner(session, released), grid_size=8) as analyzer:
        with ImageHandle(image) as handle, handle.view() as view:
            result = analyzer.analyze(view)
    assert session.last_tensor is not None
    assert session.last_tensor.dtype == np.float32
    assert session.last_tensor.shape[0:2] == (1, 3)
    assert max(session.last_tensor.shape[-2:]) <= 518
    assert all(size % 14 == 0 for size in session.last_tensor.shape[-2:])
    assert len(result.surface_grid) == 64
    assert result.anomalous_cell_count > 0
    assert result.model_dump(mode="json")["grid_rows"] == 8
    assert released == [session]
    np.testing.assert_array_equal(image, original)


def test_flat_depth_map_has_zero_normalized_surface() -> None:
    """A constant prediction should remain finite without false anomalies."""
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    with DepthAnalyzer(_owner(_FakeSession("flat"), [])) as analyzer:
        with ImageHandle(image) as handle, handle.view() as view:
            result = analyzer.analyze(view)
    assert result.normalization_low == result.normalization_high == 4.0
    assert result.mean_relative_depth == 0.0
    assert result.anomalous_cell_count == 0


@pytest.mark.parametrize("mode", ["nan", "count", "error"])
def test_invalid_or_failed_inference_raises_typed_error(mode: str) -> None:
    """Provider and output failures should not leak raw backend exceptions."""
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    with DepthAnalyzer(_owner(_FakeSession(mode), [])) as analyzer:
        with ImageHandle(image) as handle, handle.view() as view:
            with pytest.raises(DepthInferenceError):
                analyzer.analyze(view)


def test_invalid_session_contract_closes_adopted_owner() -> None:
    """Constructor failure must relinquish a session it already adopted."""
    session = _FakeSession("contract")
    released: list[DepthSession] = []
    owner = _owner(session, released)
    with pytest.raises(DepthSessionError):
        DepthAnalyzer(owner)
    assert owner.closed
    assert released == [session]


def test_preprocessing_helpers_validate_shape_and_normalize() -> None:
    """Aspect fitting and percentile normalization should stay deterministic."""
    assert depth_input_size(1000, 500) == (518, 252)
    raw = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    normalized, low, high = normalize_depth(raw, 0.0, 100.0)
    assert (low, high) == (0.0, 3.0)
    np.testing.assert_allclose(normalized, raw / 3.0)
