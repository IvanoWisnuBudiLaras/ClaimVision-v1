"""Integrity, acquisition, and path-security tests for depth model weights."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from claimvision.vision import (
    DepthModelIntegrityError,
    DepthModelLoader,
    DepthModelSpec,
    DepthModelUnavailableError,
)


def _spec(payload: bytes, filename: str = "model.onnx") -> DepthModelSpec:
    return DepthModelSpec(
        repo_id="test/depth",
        revision="0123456789abcdef",
        filename=filename,
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
    )


def _write_model(root: Path, payload: bytes, filename: str = "model.onnx") -> Path:
    path = root / "depth-anything-v2-small" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def test_existing_model_requires_exact_size_and_hash(tmp_path: Path) -> None:
    """A matching pinned artifact should be reused without network access."""
    payload = b"valid-onnx-model"
    path = _write_model(tmp_path, payload)
    loader = DepthModelLoader(tmp_path, _spec(payload), allow_download=False)
    assert loader.ensure_model() == path
    assert loader.spec.sha256 == hashlib.sha256(payload).hexdigest()


def test_missing_model_is_rejected_when_download_is_disabled(tmp_path: Path) -> None:
    """Offline operation should fail clearly instead of silently networking."""
    loader = DepthModelLoader(tmp_path, _spec(b"missing"), allow_download=False)
    with pytest.raises(DepthModelUnavailableError, match="missing"):
        loader.ensure_model()


def test_downloaded_model_is_verified_before_use(tmp_path: Path) -> None:
    """An injected downloader should write only the expected pinned artifact."""
    payload = b"downloaded-model"
    calls: list[dict[str, object]] = []

    def downloader(**kwargs: object) -> str:
        calls.append(kwargs)
        local_dir = Path(str(kwargs["local_dir"]))
        path = local_dir / "model.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return str(path)

    loader = DepthModelLoader(tmp_path, _spec(payload), downloader=downloader)
    assert loader.ensure_model().read_bytes() == payload
    assert calls[0]["revision"] == "0123456789abcdef"


@pytest.mark.parametrize("mutation", [b"same-size-tampeR", b"short"])
def test_tampered_model_is_rejected(tmp_path: Path, mutation: bytes) -> None:
    """Both byte replacement and truncation must violate the model pin."""
    payload = b"same-size-tamper"
    _write_model(tmp_path, mutation)
    loader = DepthModelLoader(tmp_path, _spec(payload), allow_download=False)
    with pytest.raises(DepthModelIntegrityError):
        loader.ensure_model()


def test_symlinked_model_parent_cannot_escape_model_root(tmp_path: Path) -> None:
    """A symlinked model directory must not redirect reads outside MODEL_DIR."""
    outside = tmp_path / "outside"
    outside.mkdir()
    payload = b"external-model"
    (outside / "model.onnx").write_bytes(payload)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "depth-anything-v2-small").symlink_to(outside)
    loader = DepthModelLoader(
        tmp_path / "models", _spec(payload), allow_download=False
    )
    with pytest.raises(DepthModelIntegrityError, match="symlink"):
        loader.ensure_model()


@pytest.mark.parametrize("filename", ["../model.onnx", "/tmp/model.onnx", "a\\b"])
def test_unsafe_model_filenames_are_rejected(
    tmp_path: Path, filename: str
) -> None:
    """Custom model specifications cannot traverse the configured root."""
    with pytest.raises(DepthModelIntegrityError, match="specification"):
        DepthModelLoader(tmp_path, _spec(b"x", filename))
