"""Security, normalization, and ownership tests for image conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from claimvision.config import PROJECT_ROOT
from claimvision.preprocessor import (
    DetectedFile,
    FileDetector,
    ImageConverter,
    ImageDecodeError,
    ImageMemoryBudgetError,
    MediaChangedError,
    MediaFormat,
    MediaPathOutsideRootError,
    NonImageMediaError,
)


def _detect(path: Path, root: Path) -> DetectedFile:
    return FileDetector(root).detect(path, strict=True)


def test_rgba_png_is_resized_and_converted_to_rgb(tmp_path: Path) -> None:
    """An RGBA input should become a bounded contiguous RGB owner."""
    path = tmp_path / "input.jpg"
    Image.new("RGBA", (120, 60), (10, 20, 30, 128)).save(path, format="PNG")
    with ImageConverter(tmp_path, max_edge_pixels=40).convert(
        _detect(path, tmp_path)
    ) as handle:
        with handle.view() as view:
            assert view.array.shape == (20, 40, 3)
            assert view.array.dtype == np.uint8
            assert view.array.flags.c_contiguous
            np.testing.assert_allclose(view.array[0, 0], (10, 20, 30), atol=1)


def test_exif_orientation_is_applied(tmp_path: Path) -> None:
    """Pixel dimensions should reflect the camera orientation metadata."""
    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (10, 20), "red")
    exif = image.getexif()
    exif[274] = 6
    image.save(path, format="JPEG", exif=exif)
    with ImageConverter(tmp_path).convert(_detect(path, tmp_path)) as handle:
        assert (handle.width, handle.height) == (20, 10)


def test_corrupt_image_raises_typed_decode_error(tmp_path: Path) -> None:
    """A valid signature with corrupt payload must fail without raw errors."""
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0" + bytes(24))
    with pytest.raises(ImageDecodeError):
        ImageConverter(tmp_path).convert(_detect(path, tmp_path))


def test_changed_file_is_rejected_before_decode(tmp_path: Path) -> None:
    """Detection metadata must still match the opened file descriptor."""
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    detected = _detect(path, tmp_path)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(MediaChangedError):
        ImageConverter(tmp_path).convert(detected)


def test_same_size_format_change_is_rejected(tmp_path: Path) -> None:
    """Magic bytes must still match when an attacker preserves file size."""
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    detected = _detect(path, tmp_path)
    replacement = b"\xff\xd8\xff" + bytes(detected.size_bytes - 3)
    path.write_bytes(replacement)
    with pytest.raises(MediaChangedError):
        ImageConverter(tmp_path).convert(detected)


def test_outside_path_is_rejected(tmp_path: Path) -> None:
    """A manually supplied detection cannot bypass the configured root."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    path = tmp_path / "outside.png"
    Image.new("RGB", (8, 8)).save(path)
    detected = FileDetector().detect(path, strict=True)
    with pytest.raises(MediaPathOutsideRootError):
        ImageConverter(allowed).convert(detected)


def test_non_image_media_is_rejected(tmp_path: Path) -> None:
    """Documents must not be passed into an image decoder."""
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-1.7\n")
    with pytest.raises(NonImageMediaError):
        ImageConverter(tmp_path).convert(_detect(path, tmp_path))


def test_declared_pixels_must_fit_memory_budget(tmp_path: Path) -> None:
    """Oversized decoded buffers should be rejected before pixel loading."""
    path = tmp_path / "large.png"
    Image.new("RGBA", (128, 128)).save(path)
    with pytest.raises(ImageMemoryBudgetError):
        ImageConverter(tmp_path, max_buffer_bytes=1024).convert(
            _detect(path, tmp_path)
        )


@pytest.mark.parametrize(
    ("relative_path", "expected_format"),
    [
        ("test/case_038/img_2.jpg", MediaFormat.WEBP),
        ("test/case_046/img_2.jpg", MediaFormat.AVIF),
    ],
)
def test_bounded_frame_codecs_from_dataset(
    relative_path: str, expected_format: MediaFormat
) -> None:
    """Single-thread frame codecs should normalize supplied large images."""
    root = PROJECT_ROOT / "dataset" / "images"
    detected = _detect(root / relative_path, root)
    assert detected.media_format is expected_format
    with ImageConverter(root).convert(detected) as handle:
        assert max(handle.width, handle.height) <= 2048
        assert handle.channels == 3
