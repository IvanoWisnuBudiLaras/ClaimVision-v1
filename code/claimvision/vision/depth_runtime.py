"""Narrow ONNX session protocol and explicit native failure translation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from onnxruntime.capi import (  # type: ignore[import-untyped]
    onnxruntime_pybind11_state as ort_state,
)

from claimvision.vision.errors import DepthInferenceError

ONNX_SESSION_ERRORS = (
    ort_state.EPFail,
    ort_state.EngineError,
    ort_state.Fail,
    ort_state.InvalidArgument,
    ort_state.InvalidGraph,
    ort_state.InvalidProtobuf,
    ort_state.NoModel,
    ort_state.NoSuchFile,
    ort_state.NotFound,
    ort_state.NotImplemented,
    ort_state.RuntimeException,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


class SessionNode(Protocol):
    """Structural ONNX input/output metadata used by the analyzer."""

    name: str
    shape: Sequence[str | int | None]
    type: str


class DepthSession(Protocol):
    """Minimal injectable ONNX Runtime session contract."""

    def get_inputs(self) -> list[SessionNode]:
        """Return model input descriptors."""
        ...

    def get_outputs(self) -> list[SessionNode]:
        """Return model output descriptors."""
        ...

    def run(
        self, output_names: list[str], input_feed: dict[str, object]
    ) -> list[object]:
        """Execute inference for the requested outputs."""
        ...


def run_depth_session(
    session: DepthSession,
    output_name: str,
    input_name: str,
    tensor: object,
) -> list[object]:
    """Run one inference and map native provider failures to a typed error."""
    try:
        return session.run([output_name], {input_name: tensor})
    except ONNX_SESSION_ERRORS as error:
        raise DepthInferenceError("Depth ONNX inference failed") from error
