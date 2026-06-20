"""Content-signature and filesystem-boundary tests for media detection."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from claimvision.config import PROJECT_ROOT
from claimvision.preprocessor import (
    EmptyMediaFileError,
    FileDetector,
    MediaFileNotFoundError,
    MediaFormat,
    MediaKind,
    MediaPathOutsideRootError,
    UnsupportedMediaFormatError,
    detect_signature,
)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (b"\xff\xd8\xff\xe0" + bytes(20), MediaFormat.JPEG),
        (b"\x89PNG\r\n\x1a\n" + bytes(20), MediaFormat.PNG),
        (b"RIFF" + bytes(4) + b"WEBP" + bytes(20), MediaFormat.WEBP),
        (bytes(4) + b"ftypavif" + bytes(20), MediaFormat.AVIF),
        (bytes(4) + b"ftypheic" + bytes(20), MediaFormat.HEIF),
        (b"GIF87a" + bytes(20), MediaFormat.GIF),
        (b"BM" + bytes(20), MediaFormat.BMP),
        (b"II*\x00" + bytes(20), MediaFormat.TIFF),
        (b"\x00\x00\x01\x00" + bytes(20), MediaFormat.ICO),
        (bytes(4) + b"ftypisom" + bytes(20), MediaFormat.MP4),
        (bytes(4) + b"ftypqt  " + bytes(20), MediaFormat.QUICKTIME),
        (b"RIFF" + bytes(4) + b"AVI " + bytes(20), MediaFormat.AVI),
        (b"\x1aE\xdf\xa3" + b"webm" + bytes(20), MediaFormat.WEBM),
        (b"\x1aE\xdf\xa3" + b"matroska" + bytes(20), MediaFormat.MATROSKA),
        (b"\x00\x00\x01\xba" + bytes(20), MediaFormat.MPEG),
        (b"\x47" + bytes(187) + b"\x47", MediaFormat.MPEG_TS),
        (b"FLV" + bytes(20), MediaFormat.FLV),
        (bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c"), MediaFormat.ASF),
        (b"OggS" + bytes(20), MediaFormat.OGG),
        (b"%PDF-1.7" + bytes(20), MediaFormat.PDF),
        (b"not-media" + bytes(20), MediaFormat.UNKNOWN),
    ],
)
def test_detect_signature(header: bytes, expected: MediaFormat) -> None:
    """Known binary signatures should map to deterministic formats."""
    assert detect_signature(header) is expected


def test_detector_surfaces_extension_mismatch(tmp_path: Path) -> None:
    """Content should win when an extension claims a different format."""
    disguised = tmp_path / "image.jpg"
    disguised.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(20))
    detected = FileDetector(tmp_path).detect(disguised)
    assert detected.media_format is MediaFormat.PNG
    assert detected.kind is MediaKind.IMAGE
    assert not detected.extension_matches


def test_empty_and_unknown_strict_files_are_rejected(tmp_path: Path) -> None:
    """Empty and unsupported files should raise distinct typed errors."""
    empty = tmp_path / "empty.jpg"
    empty.touch()
    with pytest.raises(EmptyMediaFileError):
        FileDetector(tmp_path).detect(empty)
    unknown = tmp_path / "unknown.bin"
    unknown.write_bytes(b"unknown content")
    with pytest.raises(UnsupportedMediaFormatError):
        FileDetector(tmp_path).detect(unknown, strict=True)


def test_missing_file_raises_typed_error(tmp_path: Path) -> None:
    """A missing path should not leak a raw filesystem exception."""
    with pytest.raises(MediaFileNotFoundError):
        FileDetector(tmp_path).detect(tmp_path / "missing.jpg")


def test_detector_rejects_path_outside_allowed_root(tmp_path: Path) -> None:
    """Resolved paths must remain under the configured media boundary."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"\xff\xd8\xff" + bytes(20))
    with pytest.raises(MediaPathOutsideRootError):
        FileDetector(allowed).detect(outside)


def test_all_referenced_dataset_images_have_known_signatures() -> None:
    """Every supplied sample and test image should be content-detectable."""
    dataset = PROJECT_ROOT / "dataset"
    detector = FileDetector(dataset / "images")
    formats: set[MediaFormat] = set()
    mismatches = 0
    for csv_name in ("sample_claims.csv", "claims.csv"):
        with (dataset / csv_name).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                for relative_path in row["image_paths"].split(";"):
                    detected = detector.detect(dataset / relative_path, strict=True)
                    formats.add(detected.media_format)
                    mismatches += not detected.extension_matches
    expected_formats = {
        MediaFormat.JPEG,
        MediaFormat.PNG,
        MediaFormat.WEBP,
        MediaFormat.AVIF,
    }
    assert expected_formats <= formats
    assert mismatches > 0


def test_iso_brand_parser_ignores_bytes_after_ftyp_box() -> None:
    """Payload bytes outside ftyp must not masquerade as format brands."""
    header = (16).to_bytes(4, "big") + b"ftypzzzz" + bytes(4) + b"avif"
    assert detect_signature(header) is MediaFormat.UNKNOWN
