"""Memory-bounded media format detection using file signature bytes."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path

from claimvision.config import FILE_SIGNATURE_READ_BYTES
from claimvision.preprocessor.errors import (
    EmptyMediaFileError,
    MediaFileNotFoundError,
    MediaFileUnreadableError,
    MediaPathOutsideRootError,
    UnsupportedMediaFormatError,
)
from claimvision.preprocessor.models import DetectedFile, MediaFormat

_AVIF_BRANDS = frozenset((b"avif", b"avis"))
_HEIF_BRANDS = frozenset((b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"))
_QUICKTIME_BRANDS = frozenset((b"qt  ",))
_MP4_BRANDS = frozenset(
    (b"isom", b"iso2", b"iso3", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"M4V ")
)
_ASF_SIGNATURE = bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c")


class FileDetector:
    """Detect media content while optionally enforcing a filesystem boundary."""

    __slots__ = ("_allowed_root", "_header_bytes")

    def __init__(
        self,
        allowed_root: Path | None = None,
        header_bytes: int = FILE_SIGNATURE_READ_BYTES,
    ) -> None:
        """Configure an optional root and bounded signature read size."""
        if header_bytes < 16:
            raise ValueError("Signature read size must be at least 16 bytes")
        self._header_bytes = header_bytes
        self._allowed_root = (
            allowed_root.resolve() if allowed_root is not None else None
        )

    def detect(self, path: Path, strict: bool = False) -> DetectedFile:
        """Read one file header and return its content-derived format."""
        resolved = self._resolve_path(path)
        try:
            with resolved.open("rb") as stream:
                header = stream.read(self._header_bytes)
                size_bytes = os.fstat(stream.fileno()).st_size
        except FileNotFoundError as error:
            raise MediaFileNotFoundError(str(path)) from error
        except (PermissionError, OSError) as error:
            raise MediaFileUnreadableError(str(path)) from error
        if not header:
            raise EmptyMediaFileError(str(path))
        media_format = detect_signature(header)
        if strict and media_format is MediaFormat.UNKNOWN:
            raise UnsupportedMediaFormatError(resolved)
        return DetectedFile.create(resolved, media_format, size_bytes)

    def detect_many(
        self, paths: Iterable[Path], strict: bool = False
    ) -> Iterator[DetectedFile]:
        """Yield detection results one file at a time."""
        for path in paths:
            yield self.detect(path, strict=strict)

    def _resolve_path(self, path: Path) -> Path:
        try:
            resolved = path.resolve(strict=True)
        except FileNotFoundError as error:
            raise MediaFileNotFoundError(str(path)) from error
        if not resolved.is_file():
            raise MediaFileUnreadableError(f"Not a regular file: {path}")
        if self._allowed_root is not None and not resolved.is_relative_to(
            self._allowed_root
        ):
            raise MediaPathOutsideRootError(str(path))
        return resolved


def detect_signature(header: bytes) -> MediaFormat:
    """Identify a supported format from a bounded byte prefix."""
    image_format = _detect_image(header)
    if image_format is not None:
        return image_format
    video_format = _detect_video(header)
    if video_format is not None:
        return video_format
    if header.startswith(b"%PDF-"):
        return MediaFormat.PDF
    return MediaFormat.UNKNOWN


def _detect_image(header: bytes) -> MediaFormat | None:
    signatures = (
        (b"\xff\xd8\xff", MediaFormat.JPEG),
        (b"\x89PNG\r\n\x1a\n", MediaFormat.PNG),
        (b"GIF87a", MediaFormat.GIF),
        (b"GIF89a", MediaFormat.GIF),
        (b"BM", MediaFormat.BMP),
        (b"II*\x00", MediaFormat.TIFF),
        (b"MM\x00*", MediaFormat.TIFF),
        (b"\x00\x00\x01\x00", MediaFormat.ICO),
    )
    for signature, media_format in signatures:
        if header.startswith(signature):
            return media_format
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return MediaFormat.WEBP
    return _detect_iso_image(header)


def _detect_iso_image(header: bytes) -> MediaFormat | None:
    brands = _iso_brands(header)
    if brands & _AVIF_BRANDS:
        return MediaFormat.AVIF
    if brands & _HEIF_BRANDS:
        return MediaFormat.HEIF
    return None


def _detect_video(header: bytes) -> MediaFormat | None:
    if header.startswith(b"RIFF") and header[8:12] == b"AVI ":
        return MediaFormat.AVI
    if header.startswith(b"\x1aE\xdf\xa3"):
        return MediaFormat.WEBM if b"webm" in header.lower() else MediaFormat.MATROSKA
    if header.startswith((b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3")):
        return MediaFormat.MPEG
    if len(header) > 188 and header[0] == 0x47 and header[188] == 0x47:
        return MediaFormat.MPEG_TS
    if header.startswith(b"FLV"):
        return MediaFormat.FLV
    if header.startswith(_ASF_SIGNATURE):
        return MediaFormat.ASF
    if header.startswith(b"OggS"):
        return MediaFormat.OGG
    return _detect_iso_video(header)


def _detect_iso_video(header: bytes) -> MediaFormat | None:
    brands = _iso_brands(header)
    if brands & _QUICKTIME_BRANDS:
        return MediaFormat.QUICKTIME
    if brands & _MP4_BRANDS:
        return MediaFormat.MP4
    return None


def _iso_brands(header: bytes) -> frozenset[bytes]:
    if len(header) < 12 or header[4:8] != b"ftyp":
        return frozenset()
    box_size = int.from_bytes(header[:4], byteorder="big")
    major_offset, compatible_offset = 8, 16
    if box_size == 1:
        if len(header) < 24:
            return frozenset()
        box_size = int.from_bytes(header[8:16], byteorder="big")
        major_offset, compatible_offset = 16, 24
    box_end = len(header) if box_size == 0 else min(box_size, len(header))
    if box_end < compatible_offset:
        return frozenset()
    brands = {header[major_offset : major_offset + 4]}
    brands.update(
        header[index : index + 4]
        for index in range(compatible_offset, box_end - 3, 4)
    )
    return frozenset(brands)
