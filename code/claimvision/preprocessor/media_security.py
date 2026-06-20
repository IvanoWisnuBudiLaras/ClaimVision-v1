"""Shared filesystem and content revalidation for detected media."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import BinaryIO

from claimvision.config import FILE_SIGNATURE_READ_BYTES
from claimvision.preprocessor.errors import (
    MediaChangedError,
    MediaFileNotFoundError,
    MediaFileUnreadableError,
    MediaPathOutsideRootError,
)
from claimvision.preprocessor.file_detector import detect_signature
from claimvision.preprocessor.models import DetectedFile


def resolve_media_root(root: Path) -> Path:
    """Resolve and validate the directory that confines media access."""
    try:
        resolved = root.resolve(strict=True)
    except FileNotFoundError as error:
        raise MediaFileNotFoundError(str(root)) from error
    if not resolved.is_dir():
        raise MediaFileUnreadableError(f"Media root is not a directory: {root}")
    return resolved


def secure_media_path(path: Path, allowed_root: Path) -> Path:
    """Resolve a regular file and reject paths outside the media root."""
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as error:
        raise MediaFileNotFoundError(str(path)) from error
    if not resolved.is_relative_to(allowed_root):
        raise MediaPathOutsideRootError(str(path))
    if not resolved.is_file():
        raise MediaFileUnreadableError(f"Not a regular file: {path}")
    return resolved


def validate_detected_stream(
    stream: BinaryIO, detected: DetectedFile
) -> None:
    """Revalidate identity and content on the descriptor used by a decoder."""
    file_stat = os.fstat(stream.fileno())
    if not stat.S_ISREG(file_stat.st_mode):
        raise MediaFileUnreadableError(str(detected.path))
    header = stream.read(FILE_SIGNATURE_READ_BYTES)
    if file_stat.st_size != detected.size_bytes:
        raise MediaChangedError(f"Media size changed: {detected.path}")
    if detect_signature(header) is not detected.media_format:
        raise MediaChangedError(f"Media format changed: {detected.path}")
    stream.seek(0)
