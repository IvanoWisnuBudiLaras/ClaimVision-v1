"""Bounded EXIF extraction and transparent manipulation heuristics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, cast

from PIL import ExifTags, Image, UnidentifiedImageError
from pillow_heif import open_heif  # type: ignore[import-untyped]

from claimvision.config import (
    DEFAULT_BUFFER_LIMIT_BYTES,
    DEFAULT_EXIF_METADATA_LIMIT_BYTES,
)
from claimvision.preprocessor.errors import (
    ExifAnalysisError,
    ExifDecodeError,
    ExifMetadataLimitError,
    ExifUnsupportedMediaError,
    MediaChangedError,
)
from claimvision.preprocessor.exif_models import ExifReport
from claimvision.preprocessor.exif_parser import (
    build_signals,
    clean_text,
    declared_dimensions,
    merge_exif_ifds,
    parse_datetime,
    parse_gps,
    parse_orientation,
)
from claimvision.preprocessor.media_security import (
    resolve_media_root,
    secure_media_path,
    validate_detected_stream,
)
from claimvision.preprocessor.models import DetectedFile, MediaFormat, MediaKind


@dataclass(frozen=True, slots=True)
class _Bundle:
    size: tuple[int, int]
    exif: Image.Exif
    metadata_bytes: int


class ExifAnalyzer:
    """Read selected EXIF data without decoding image pixel buffers."""

    __slots__ = ("_allowed_root", "_max_container_bytes", "_max_metadata_bytes")

    def __init__(
        self,
        allowed_root: Path,
        max_metadata_bytes: int = DEFAULT_EXIF_METADATA_LIMIT_BYTES,
        max_container_bytes: int = DEFAULT_BUFFER_LIMIT_BYTES,
    ) -> None:
        """Configure path confinement and bounded metadata/container reads."""
        if min(max_metadata_bytes, max_container_bytes) <= 0:
            raise ValueError("EXIF limits must be positive")
        self._allowed_root = resolve_media_root(allowed_root)
        self._max_metadata_bytes = max_metadata_bytes
        self._max_container_bytes = max_container_bytes

    def analyze(self, detected: DetectedFile) -> ExifReport:
        """Return sanitized EXIF metadata and explainable anomaly signals."""
        if detected.kind is not MediaKind.IMAGE:
            raise ExifUnsupportedMediaError(f"Not an image: {detected.path}")
        path = secure_media_path(detected.path, self._allowed_root)
        try:
            with path.open("rb") as stream:
                validate_detected_stream(stream, detected)
                bundle = self._read_metadata(stream, detected)
        except (ExifAnalysisError, MediaChangedError):
            raise
        except (
            EOFError,
            OSError,
            SyntaxError,
            UnidentifiedImageError,
            ValueError,
        ) as error:
            raise ExifDecodeError(f"Failed to read EXIF metadata: {path}") from error
        return self._build_report(detected.media_format, bundle)

    def _read_metadata(
        self, stream: BinaryIO, detected: DetectedFile
    ) -> _Bundle:
        if detected.media_format in {MediaFormat.AVIF, MediaFormat.HEIF}:
            return self._read_iso_metadata(stream, detected.size_bytes)
        with Image.open(stream) as image:
            raw_exif = _raw_exif(image.info.get("exif"))
            self._check_metadata_size(raw_exif)
            return _Bundle(image.size, image.getexif(), len(raw_exif))

    def _read_iso_metadata(
        self, stream: BinaryIO, file_size: int
    ) -> _Bundle:
        if file_size > self._max_container_bytes:
            raise ExifMetadataLimitError("ISO image exceeds metadata file budget")
        try:
            image = open_heif(stream, convert_hdr_to_8bit=True, bgr_mode=False)
            info = cast(dict[str, object], image.info)
            raw_exif = _raw_exif(info.get("exif"))
            self._check_metadata_size(raw_exif)
            exif = Image.Exif()
            if raw_exif:
                exif.load(raw_exif)
            return _Bundle(image.size, exif, len(raw_exif))
        except ExifAnalysisError:
            raise
        except (EOFError, OSError, RuntimeError, SyntaxError, ValueError) as error:
            raise ExifDecodeError("Failed to read ISO image metadata") from error

    def _check_metadata_size(self, raw_exif: bytes) -> None:
        if len(raw_exif) > self._max_metadata_bytes:
            raise ExifMetadataLimitError(
                f"EXIF payload exceeds {self._max_metadata_bytes} bytes"
            )

    def _build_report(self, media_format: MediaFormat, bundle: _Bundle) -> ExifReport:
        tags, gps_tags, malformed_ifd = merge_exif_ifds(bundle.exif)
        make = clean_text(tags.get(int(ExifTags.Base.Make)))
        model = clean_text(tags.get(int(ExifTags.Base.Model)))
        software = clean_text(tags.get(int(ExifTags.Base.Software)))
        dates, malformed_dates = _parse_dates(tags)
        captured, digitized, modified = dates
        dimensions, dimensions_invalid = declared_dimensions(tags)
        gps, gps_invalid = parse_gps(gps_tags)
        orientation = parse_orientation(tags.get(int(ExifTags.Base.Orientation)))
        malformed = malformed_ifd or malformed_dates
        signals = build_signals(
            software,
            orientation,
            bundle.size,
            dimensions,
            (captured, digitized, modified),
            (dimensions_invalid, gps_invalid, malformed),
        )
        declared_width = None if dimensions is None else dimensions[0]
        declared_height = None if dimensions is None else dimensions[1]
        return ExifReport(
            media_format=media_format,
            width=bundle.size[0],
            height=bundle.size[1],
            metadata_bytes=bundle.metadata_bytes,
            metadata_present=bool(bundle.exif),
            camera_make=make,
            camera_model=model,
            software=software,
            orientation=orientation,
            captured_at=captured,
            digitized_at=digitized,
            modified_at=modified,
            declared_width=declared_width,
            declared_height=declared_height,
            gps=gps,
            manipulation_signals=signals,
        )


def _raw_exif(value: object) -> bytes:
    return value if isinstance(value, bytes) else b""


def _parse_dates(
    tags: dict[int, object],
) -> tuple[tuple[datetime | None, datetime | None, datetime | None], bool]:
    captured, captured_invalid = parse_datetime(
        tags.get(int(ExifTags.Base.DateTimeOriginal)),
        tags.get(int(ExifTags.Base.OffsetTimeOriginal)),
    )
    digitized, digitized_invalid = parse_datetime(
        tags.get(int(ExifTags.Base.DateTimeDigitized))
    )
    modified, modified_invalid = parse_datetime(
        tags.get(int(ExifTags.Base.DateTime))
    )
    malformed = captured_invalid or digitized_invalid or modified_invalid
    return (captured, digitized, modified), malformed
