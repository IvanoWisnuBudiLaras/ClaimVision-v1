"""Immutable media types and metadata returned by file detection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Final, NamedTuple


class MediaKind(StrEnum):
    """High-level processing route for a detected file."""

    IMAGE = "image"
    VIDEO = "video"
    DOCUMENT = "document"
    UNKNOWN = "unknown"


class MediaFormat(StrEnum):
    """Supported formats identified from file content, never extension."""

    JPEG = "jpeg"
    PNG = "png"
    WEBP = "webp"
    AVIF = "avif"
    HEIF = "heif"
    GIF = "gif"
    BMP = "bmp"
    TIFF = "tiff"
    ICO = "ico"
    MP4 = "mp4"
    QUICKTIME = "quicktime"
    AVI = "avi"
    WEBM = "webm"
    MATROSKA = "matroska"
    MPEG = "mpeg"
    MPEG_TS = "mpeg_ts"
    FLV = "flv"
    ASF = "asf"
    OGG = "ogg"
    PDF = "pdf"
    UNKNOWN = "unknown"


class FormatInfo(NamedTuple):
    """Static metadata associated with one detected format."""

    kind: MediaKind
    mime_type: str
    extensions: frozenset[str]


def _info(
    kind: MediaKind, mime_type: str, *extensions: str
) -> FormatInfo:
    return FormatInfo(kind, mime_type, frozenset(extensions))


FORMAT_INFO: Final = MappingProxyType(
    {
        MediaFormat.JPEG: _info(MediaKind.IMAGE, "image/jpeg", ".jpg", ".jpeg"),
        MediaFormat.PNG: _info(MediaKind.IMAGE, "image/png", ".png"),
        MediaFormat.WEBP: _info(MediaKind.IMAGE, "image/webp", ".webp"),
        MediaFormat.AVIF: _info(MediaKind.IMAGE, "image/avif", ".avif"),
        MediaFormat.HEIF: _info(MediaKind.IMAGE, "image/heif", ".heif", ".heic"),
        MediaFormat.GIF: _info(MediaKind.IMAGE, "image/gif", ".gif"),
        MediaFormat.BMP: _info(MediaKind.IMAGE, "image/bmp", ".bmp"),
        MediaFormat.TIFF: _info(MediaKind.IMAGE, "image/tiff", ".tif", ".tiff"),
        MediaFormat.ICO: _info(MediaKind.IMAGE, "image/x-icon", ".ico"),
        MediaFormat.MP4: _info(MediaKind.VIDEO, "video/mp4", ".mp4", ".m4v"),
        MediaFormat.QUICKTIME: _info(MediaKind.VIDEO, "video/quicktime", ".mov"),
        MediaFormat.AVI: _info(MediaKind.VIDEO, "video/x-msvideo", ".avi"),
        MediaFormat.WEBM: _info(MediaKind.VIDEO, "video/webm", ".webm"),
        MediaFormat.MATROSKA: _info(MediaKind.VIDEO, "video/x-matroska", ".mkv"),
        MediaFormat.MPEG: _info(MediaKind.VIDEO, "video/mpeg", ".mpeg", ".mpg"),
        MediaFormat.MPEG_TS: _info(MediaKind.VIDEO, "video/mp2t", ".ts"),
        MediaFormat.FLV: _info(MediaKind.VIDEO, "video/x-flv", ".flv"),
        MediaFormat.ASF: _info(MediaKind.VIDEO, "video/x-ms-asf", ".asf", ".wmv"),
        MediaFormat.OGG: _info(MediaKind.VIDEO, "application/ogg", ".ogg", ".ogv"),
        MediaFormat.PDF: _info(MediaKind.DOCUMENT, "application/pdf", ".pdf"),
        MediaFormat.UNKNOWN: _info(MediaKind.UNKNOWN, "application/octet-stream"),
    }
)


@dataclass(frozen=True, slots=True)
class DetectedFile:
    """Validated result of content-based file format detection."""

    path: Path
    media_format: MediaFormat
    kind: MediaKind
    mime_type: str
    size_bytes: int
    extension_matches: bool

    @classmethod
    def create(
        cls, path: Path, media_format: MediaFormat, size_bytes: int
    ) -> DetectedFile:
        """Build a result using immutable metadata for its detected format."""
        info = FORMAT_INFO[media_format]
        return cls(
            path,
            media_format,
            info.kind,
            info.mime_type,
            size_bytes,
            path.suffix.lower() in info.extensions,
        )
