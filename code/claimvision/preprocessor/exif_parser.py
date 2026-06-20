"""Pure sanitization, timestamp, GPS, and EXIF consistency parsing."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Final, SupportsFloat, SupportsInt

from PIL import ExifTags, Image
from pydantic import ValidationError

from claimvision.preprocessor.exif_models import GPSCoordinates, ManipulationSignal

_PIXEL_X_TAG: Final = 40962
_PIXEL_Y_TAG: Final = 40963
_TEXT_LIMIT: Final = 512
_EDITOR_TOKENS: Final = (
    "adobe photoshop", "lightroom", "gimp", "snapseed", "affinity photo",
    "pixelmator", "canva", "paint.net",
)


def merge_exif_ifds(
    exif: Image.Exif,
) -> tuple[dict[int, object], dict[int, object], bool]:
    """Merge root/Exif tags and separately return GPS tags."""
    tags = {int(key): value for key, value in exif.items()}
    exif_ifd, malformed_exif = _read_ifd(exif, ExifTags.IFD.Exif)
    gps_ifd, malformed_gps = _read_ifd(exif, ExifTags.IFD.GPSInfo)
    tags.update(exif_ifd)
    return tags, gps_ifd, malformed_exif or malformed_gps


def clean_text(value: object) -> str | None:
    """Normalize bounded printable metadata text for safe downstream logging."""
    if value is None:
        return None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    cleaned = "".join(character for character in text if character.isprintable())
    cleaned = cleaned.replace("\x00", "").strip()
    return cleaned[:_TEXT_LIMIT] or None


def parse_datetime(
    value: object, offset_value: object = None
) -> tuple[datetime | None, bool]:
    """Parse ISO or EXIF timestamps and report malformed supplied values."""
    text = clean_text(value)
    if text is None:
        return None, value is not None
    parsed: datetime | None = None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text, "%Y:%m:%d %H:%M:%S")
        except ValueError:
            return None, True
    offset = clean_text(offset_value)
    if parsed.tzinfo is None and offset is not None:
        try:
            parsed = datetime.fromisoformat(f"{parsed.isoformat()}{offset}")
        except ValueError:
            return None, True
    return parsed, False


def parse_gps(gps_tags: Mapping[int, object]) -> tuple[GPSCoordinates | None, bool]:
    """Convert GPS DMS rationals and validate coordinate ranges."""
    if not gps_tags:
        return None, False
    try:
        latitude = _coordinate(
            gps_tags[int(ExifTags.GPS.GPSLatitude)],
            gps_tags[int(ExifTags.GPS.GPSLatitudeRef)],
            "NS",
        )
        longitude = _coordinate(
            gps_tags[int(ExifTags.GPS.GPSLongitude)],
            gps_tags[int(ExifTags.GPS.GPSLongitudeRef)],
            "EW",
        )
        altitude = _altitude(gps_tags)
        return GPSCoordinates(
            latitude=latitude, longitude=longitude, altitude_meters=altitude
        ), False
    except (KeyError, TypeError, ValueError, ZeroDivisionError, ValidationError):
        return None, True


def declared_dimensions(
    tags: Mapping[int, object],
) -> tuple[tuple[int, int] | None, bool]:
    """Parse paired EXIF pixel dimensions and reject partial/invalid pairs."""
    raw_width, raw_height = tags.get(_PIXEL_X_TAG), tags.get(_PIXEL_Y_TAG)
    if raw_width is None and raw_height is None:
        return None, False
    try:
        width, height = _as_int(raw_width), _as_int(raw_height)
    except (TypeError, ValueError):
        return None, True
    if width <= 0 or height <= 0:
        return None, True
    return (width, height), False


def parse_orientation(value: object) -> int | None:
    """Parse orientation while reserving zero as an invalid-value signal."""
    if value is None:
        return None
    try:
        return _as_int(value)
    except (TypeError, ValueError):
        return 0


def build_signals(
    software: str | None,
    orientation: int | None,
    actual: tuple[int, int],
    declared: tuple[int, int] | None,
    dates: tuple[datetime | None, datetime | None, datetime | None],
    invalid_flags: tuple[bool, bool, bool],
) -> tuple[ManipulationSignal, ...]:
    """Build stable, deduplicated metadata manipulation signals."""
    signals: list[ManipulationSignal] = []
    if software and any(token in software.casefold() for token in _EDITOR_TOKENS):
        signals.append(ManipulationSignal.EDITING_SOFTWARE)
    if orientation is not None and orientation not in range(1, 9):
        signals.append(ManipulationSignal.INVALID_ORIENTATION)
    if declared and declared not in {actual, actual[::-1]}:
        signals.append(ManipulationSignal.DIMENSION_MISMATCH)
    if _dates_conflict(*dates):
        signals.append(ManipulationSignal.TIMESTAMP_CONFLICT)
    dimension_invalid, gps_invalid, malformed = invalid_flags
    if gps_invalid:
        signals.append(ManipulationSignal.INVALID_GPS)
    if dimension_invalid or malformed:
        signals.append(ManipulationSignal.MALFORMED_METADATA)
    return tuple(dict.fromkeys(signals))


def _read_ifd(
    exif: Image.Exif, ifd: ExifTags.IFD
) -> tuple[dict[int, object], bool]:
    try:
        values = exif.get_ifd(ifd)
        return {int(key): value for key, value in values.items()}, False
    except (KeyError, OSError, OverflowError, SyntaxError, TypeError, ValueError):
        return {}, True


def _coordinate(values: object, reference: object, valid_refs: str) -> float:
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError("GPS coordinate must contain DMS values")
    ref = clean_text(reference)
    if ref is None or ref.upper() not in valid_refs:
        raise ValueError("GPS coordinate reference is invalid")
    degrees = float(values[0]) + float(values[1]) / 60 + float(values[2]) / 3600
    return -degrees if ref.upper() in "SW" else degrees


def _altitude(gps_tags: Mapping[int, object]) -> float | None:
    raw = gps_tags.get(int(ExifTags.GPS.GPSAltitude))
    if raw is None:
        return None
    ref = gps_tags.get(int(ExifTags.GPS.GPSAltitudeRef), 0)
    ref_value = ref[0] if isinstance(ref, bytes) and ref else _as_int(ref)
    altitude = _as_float(raw)
    return -altitude if ref_value == 1 else altitude


def _dates_conflict(
    captured: datetime | None,
    digitized: datetime | None,
    modified: datetime | None,
) -> bool:
    return _before(digitized, captured) or _before(modified, captured)


def _before(left: datetime | None, right: datetime | None) -> bool:
    if left is None or right is None:
        return False
    if (left.tzinfo is None) != (right.tzinfo is None):
        return False
    return left < right


def _as_int(value: object) -> int:
    if isinstance(value, (str, bytes, bytearray, SupportsInt)):
        return int(value)
    raise TypeError("EXIF value is not integer-compatible")


def _as_float(value: object) -> float:
    if isinstance(value, (str, bytes, bytearray, SupportsFloat)):
        return float(value)
    raise TypeError("EXIF value is not float-compatible")
