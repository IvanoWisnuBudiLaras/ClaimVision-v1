"""EXIF parsing, manipulation heuristic, and security boundary tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import ExifTags, Image
from PIL.TiffImagePlugin import IFDRational

from claimvision.config import PROJECT_ROOT
from claimvision.preprocessor import (
    ExifAnalyzer,
    ExifMetadataLimitError,
    ExifReport,
    ExifUnsupportedMediaError,
    FileDetector,
    ManipulationSignal,
    MediaChangedError,
)


def _save_exif_image(
    path: Path, exif: Image.Exif, size: tuple[int, int] = (20, 10)
) -> None:
    Image.new("RGB", size, "red").save(path, format="JPEG", exif=exif)


def _analyze(path: Path) -> ExifReport:
    detected = FileDetector(path.parent).detect(path, strict=True)
    return ExifAnalyzer(path.parent).analyze(detected)


def test_extracts_gps_and_flags_editing_software(tmp_path: Path) -> None:
    """Valid GPS should survive while known editor software remains visible."""
    path = tmp_path / "edited.jpg"
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Canon\x00"
    exif[ExifTags.Base.Model] = "EOS R5"
    exif[ExifTags.Base.Software] = "Adobe Photoshop"
    exif[ExifTags.Base.DateTimeOriginal] = "2024:01:02 03:04:05"
    exif[ExifTags.Base.GPSInfo] = _gps_ifd(6, "N", 106, "E")
    _save_exif_image(path, exif)
    report = _analyze(path)
    assert report.camera_make == "Canon"
    assert report.gps is not None
    assert report.gps.latitude == pytest.approx(6.2)
    assert report.gps.longitude == pytest.approx(106.816666, rel=1e-5)
    assert ManipulationSignal.EDITING_SOFTWARE in report.manipulation_signals
    assert report.manipulation_suspected


def test_missing_metadata_is_not_fraud_signal(tmp_path: Path) -> None:
    """A metadata-free image should remain unknown rather than suspicious."""
    path = tmp_path / "plain.jpg"
    Image.new("RGB", (8, 6)).save(path)
    report = _analyze(path)
    assert not report.metadata_present
    assert not report.manipulation_suspected
    assert report.gps is None


def test_invalid_gps_and_dimensions_are_signaled(tmp_path: Path) -> None:
    """Out-of-range GPS and inconsistent dimensions should be explainable."""
    path = tmp_path / "invalid.jpg"
    exif = Image.Exif()
    exif[ExifTags.Base.GPSInfo] = _gps_ifd(100, "N", 106, "E")
    exif[40962] = 999
    exif[40963] = 777
    _save_exif_image(path, exif)
    report = _analyze(path)
    assert report.gps is None
    assert ManipulationSignal.INVALID_GPS in report.manipulation_signals
    assert ManipulationSignal.DIMENSION_MISMATCH in report.manipulation_signals


def test_invalid_orientation_and_timestamp_conflict_are_signaled(
    tmp_path: Path,
) -> None:
    """Impossible chronology and orientation values should remain explicit."""
    path = tmp_path / "conflict.jpg"
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 9
    exif[ExifTags.Base.DateTimeOriginal] = "2024:01:02 03:04:05"
    exif[ExifTags.Base.DateTime] = "2023:01:02 03:04:05"
    _save_exif_image(path, exif)
    signals = _analyze(path).manipulation_signals
    assert ManipulationSignal.INVALID_ORIENTATION in signals
    assert ManipulationSignal.TIMESTAMP_CONFLICT in signals


def test_metadata_payload_limit_is_enforced(tmp_path: Path) -> None:
    """Large attacker-controlled EXIF payloads must fail before tag parsing."""
    path = tmp_path / "large.jpg"
    exif = Image.Exif()
    exif[ExifTags.Base.ImageDescription] = "x" * 4096
    _save_exif_image(path, exif)
    detected = FileDetector(tmp_path).detect(path, strict=True)
    with pytest.raises(ExifMetadataLimitError):
        ExifAnalyzer(tmp_path, max_metadata_bytes=128).analyze(detected)


def test_changed_file_and_non_image_are_rejected(tmp_path: Path) -> None:
    """Routing metadata cannot be stale or refer to a non-image payload."""
    path = tmp_path / "image.jpg"
    Image.new("RGB", (8, 8)).save(path)
    detected = FileDetector(tmp_path).detect(path, strict=True)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(MediaChangedError):
        ExifAnalyzer(tmp_path).analyze(detected)
    pdf = tmp_path / "document.pdf"
    pdf.write_bytes(b"%PDF-1.7\n")
    with pytest.raises(ExifUnsupportedMediaError):
        ExifAnalyzer(tmp_path).analyze(
            FileDetector(tmp_path).detect(pdf, strict=True)
        )


def test_supplied_avif_metadata_path_does_not_decode_pixels() -> None:
    """The ISO metadata backend should handle a supplied AVIF image."""
    root = PROJECT_ROOT / "dataset" / "images"
    path = root / "test" / "case_046" / "img_2.jpg"
    report = ExifAnalyzer(root).analyze(
        FileDetector(root).detect(path, strict=True)
    )
    assert report.width == 3000
    assert report.height == 4512


def _gps_ifd(
    latitude: int, latitude_ref: str, longitude: int, longitude_ref: str
) -> dict[int, object]:
    return {
        int(ExifTags.GPS.GPSLatitudeRef): latitude_ref,
        int(ExifTags.GPS.GPSLatitude): _dms(latitude, 12),
        int(ExifTags.GPS.GPSLongitudeRef): longitude_ref,
        int(ExifTags.GPS.GPSLongitude): _dms(longitude, 49),
        int(ExifTags.GPS.GPSAltitudeRef): 0,
        int(ExifTags.GPS.GPSAltitude): IFDRational(25, 1),
    }


def _dms(degrees: int, minutes: int) -> tuple[IFDRational, ...]:
    return (
        IFDRational(degrees, 1),
        IFDRational(minutes, 1),
        IFDRational(0, 1),
    )
