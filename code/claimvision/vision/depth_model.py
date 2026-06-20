"""Pinned model acquisition and deterministically owned ONNX CPU sessions."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from threading import Lock

import onnxruntime as ort  # type: ignore[import-untyped]
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from claimvision.config import IMAGE_DECODE_THREAD_COUNT, MEBIBYTE
from claimvision.memory import OwnedResource
from claimvision.vision.depth_models import DepthModelSpec
from claimvision.vision.depth_runtime import ONNX_SESSION_ERRORS, DepthSession
from claimvision.vision.errors import (
    DepthModelIntegrityError,
    DepthModelUnavailableError,
    DepthSessionError,
)

DownloadFunction = Callable[..., str]


class DepthModelLoader:
    """Verify or download one pinned model and construct a CPU-only session."""

    __slots__ = ("_allow_download", "_downloader", "_lock", "_root", "_spec")

    def __init__(
        self,
        model_dir: Path,
        spec: DepthModelSpec | None = None,
        allow_download: bool = True,
        downloader: DownloadFunction = hf_hub_download,
    ) -> None:
        """Configure local model ownership and explicit network permission."""
        self._root = model_dir.resolve()
        self._spec = DepthModelSpec() if spec is None else spec
        _validate_spec(self._spec)
        self._allow_download = allow_download
        self._downloader = downloader
        self._lock = Lock()

    @property
    def model_path(self) -> Path:
        """Return the deterministic path for the pinned model artifact."""
        return self._root / "depth-anything-v2-small" / self._spec.filename

    @property
    def spec(self) -> DepthModelSpec:
        """Return the immutable identity and integrity pin used by this loader."""
        return self._spec

    def ensure_model(self) -> Path:
        """Return verified weights, downloading only when explicitly allowed."""
        with self._lock:
            path = self.model_path
            if not path.is_file():
                if not self._allow_download:
                    raise DepthModelUnavailableError(f"Depth model missing: {path}")
                path = self._download()
            self._verify(path)
            return path

    def create_session(self) -> OwnedResource[DepthSession]:
        """Create and own a validated sequential CPU inference session."""
        path = self.ensure_model()
        options = ort.SessionOptions()
        options.intra_op_num_threads = IMAGE_DECODE_THREAD_COUNT
        options.inter_op_num_threads = IMAGE_DECODE_THREAD_COUNT
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except ONNX_SESSION_ERRORS as error:
            raise DepthSessionError("Unable to create depth ONNX session") from error
        session_protocol: DepthSession = session
        _validate_session(session_protocol)
        return OwnedResource(session_protocol, _release_session)

    def _download(self) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        try:
            downloaded = self._downloader(
                repo_id=self._spec.repo_id,
                filename=self._spec.filename,
                revision=self._spec.revision,
                local_dir=self._root / "depth-anything-v2-small",
            )
        except (
            EntryNotFoundError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            raise DepthModelUnavailableError("Depth model download failed") from error
        return Path(downloaded)

    def _verify(self, path: Path) -> None:
        _validate_model_location(self._root, path, self.model_path)
        try:
            size_bytes = path.stat().st_size
        except OSError as error:
            raise DepthModelIntegrityError("Depth model cannot be inspected") from error
        if size_bytes != self._spec.size_bytes:
            raise DepthModelIntegrityError("Depth model size does not match pin")
        try:
            digest = _sha256(path)
        except OSError as error:
            raise DepthModelIntegrityError("Depth model cannot be read") from error
        if digest != self._spec.sha256:
            raise DepthModelIntegrityError("Depth model SHA-256 does not match pin")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(MEBIBYTE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_spec(spec: DepthModelSpec) -> None:
    filename = Path(spec.filename)
    invalid_path = (
        filename.is_absolute()
        or ".." in filename.parts
        or "\\" in spec.filename
        or not filename.parts
    )
    valid_hash = len(spec.sha256) == 64 and all(
        character in "0123456789abcdef" for character in spec.sha256
    )
    if invalid_path or not valid_hash or spec.size_bytes <= 0:
        raise DepthModelIntegrityError("Depth model specification is invalid")
    valid_identity = all(
        value and value == value.strip() for value in (spec.repo_id, spec.revision)
    )
    if not valid_identity:
        raise DepthModelIntegrityError("Depth model identity is invalid")


def _validate_model_location(root: Path, path: Path, expected: Path) -> None:
    try:
        resolved = path.resolve(strict=True)
        expected_resolved = expected.resolve(strict=True)
        relative = expected.relative_to(root)
    except (OSError, ValueError) as error:
        raise DepthModelIntegrityError("Depth model path is not trusted") from error
    if resolved != expected_resolved:
        raise DepthModelIntegrityError("Depth model path is not trusted")
    cursor = root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise DepthModelIntegrityError("Depth model path contains a symlink")


def _validate_session(session: DepthSession) -> None:
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].name != "pixel_values":
        raise DepthSessionError("Depth model input contract is invalid")
    if inputs[0].type != "tensor(float)":
        raise DepthSessionError("Depth model input type is invalid")
    if len(outputs) != 1 or outputs[0].name != "predicted_depth":
        raise DepthSessionError("Depth model output contract is invalid")
    if outputs[0].type != "tensor(float)":
        raise DepthSessionError("Depth model output type is invalid")


def _release_session(_session: DepthSession) -> None:
    """Drop the final native session reference when its owner closes."""
