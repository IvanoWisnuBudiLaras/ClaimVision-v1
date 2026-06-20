"""Secure, memory-bounded conversion of detected images to RGB uint8."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import BinaryIO, cast

import av
import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from claimvision.config import (
    DEFAULT_BUFFER_LIMIT_BYTES,
    DEFAULT_IMAGE_EDGE_PIXELS,
    IMAGE_DECODE_THREAD_COUNT,
    MIN_REDUCED_IMAGE_EDGE_RATIO,
)
from claimvision.memory import ImageHandle
from claimvision.preprocessor.errors import (
    ImageConversionError,
    ImageDecodeError,
    ImageMemoryBudgetError,
    MediaChangedError,
    NonImageMediaError,
)
from claimvision.preprocessor.image_budget import (
    enforce_iso_budget,
    enforce_raster_budget,
    target_size,
)
from claimvision.preprocessor.media_security import (
    resolve_media_root,
    secure_media_path,
    validate_detected_stream,
)
from claimvision.preprocessor.models import DetectedFile, MediaFormat, MediaKind

UInt8Image = NDArray[np.uint8]


class ImageConverter:
    """Normalize one verified image at a time under a fixed byte budget."""

    __slots__ = ("_allowed_root", "_max_buffer_bytes", "_max_edge_pixels")

    def __init__(
        self,
        allowed_root: Path,
        max_edge_pixels: int = DEFAULT_IMAGE_EDGE_PIXELS,
        max_buffer_bytes: int = DEFAULT_BUFFER_LIMIT_BYTES,
    ) -> None:
        """Configure path confinement, output dimensions, and peak memory."""
        if max_edge_pixels <= 0 or max_buffer_bytes <= 0:
            raise ValueError("Image limits must be positive")
        self._allowed_root = resolve_media_root(allowed_root)
        self._max_edge_pixels = max_edge_pixels
        self._max_buffer_bytes = max_buffer_bytes

    def convert(self, detected: DetectedFile) -> ImageHandle:
        """Decode a detected image and transfer its RGB buffer ownership."""
        if detected.kind is not MediaKind.IMAGE:
            raise NonImageMediaError(f"Not an image: {detected.path}")
        path = secure_media_path(detected.path, self._allowed_root)
        try:
            with path.open("rb") as stream:
                validate_detected_stream(stream, detected)
                image = self._decode(stream, detected)
        except ImageConversionError:
            raise
        except MemoryError as error:
            raise ImageMemoryBudgetError(f"Image allocation failed: {path}") from error
        except (
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            UnidentifiedImageError,
            av.FFmpegError,
            EOFError,
            OSError,
            SyntaxError,
            ValueError,
        ) as error:
            raise ImageDecodeError(f"Failed to decode image: {path}") from error
        return ImageHandle(image, max_buffer_bytes=self._max_buffer_bytes)

    def _decode(
        self, stream: BinaryIO, detected: DetectedFile
    ) -> UInt8Image:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            frame_formats = {
                MediaFormat.AVIF,
                MediaFormat.HEIF,
                MediaFormat.WEBP,
            }
            if detected.media_format in frame_formats:
                return self._decode_av_frame(stream, detected.size_bytes)
            return self._decode_raster(stream, detected.size_bytes)

    def _decode_raster(
        self, stream: BinaryIO, file_size: int
    ) -> UInt8Image:
        with Image.open(stream) as image:
            source = image.size
        reduction, flag = _reduction(source, self._max_edge_pixels)
        target = target_size(source, self._max_edge_pixels)
        enforce_raster_budget(
            source, reduction, target, file_size, self._max_buffer_bytes
        )
        stream.seek(0)
        encoded = np.frombuffer(stream.read(file_size + 1), dtype=np.uint8)
        if encoded.nbytes != file_size:
            raise MediaChangedError("Image changed while reading")
        decoded = cv2.imdecode(encoded, flag)
        if decoded is None:
            raise ImageDecodeError("OpenCV could not decode image pixels")
        return self._resize_and_convert(cast(UInt8Image, decoded))

    def _resize_and_convert(self, bgr: UInt8Image) -> UInt8Image:
        current = (int(bgr.shape[1]), int(bgr.shape[0]))
        target = target_size(current, self._max_edge_pixels)
        if current != target:
            bgr = cast(
                UInt8Image,
                cv2.resize(bgr, target, interpolation=cv2.INTER_AREA),
            )
        return cast(UInt8Image, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _decode_av_frame(
        self, stream: BinaryIO, file_size: int
    ) -> UInt8Image:
        with av.open(stream, mode="r") as container:
            if not container.streams.video:
                raise ImageDecodeError("Image container has no video stream")
            video = container.streams.video[0]
            video.codec_context.thread_count = IMAGE_DECODE_THREAD_COUNT
            source = (video.width, video.height)
            target = target_size(source, self._max_edge_pixels)
            enforce_iso_budget(
                source, target, file_size, self._max_buffer_bytes
            )
            frame = next(container.decode(video), None)
            if frame is None:
                raise ImageDecodeError("Image container has no decodable frame")
            rgb_frame = frame.reformat(
                width=target[0], height=target[1], format="rgb24"
            )
            return cast(UInt8Image, rgb_frame.to_ndarray())


def _reduction(size: tuple[int, int], max_edge: int) -> tuple[int, int]:
    edge = max(size)
    if edge < 2 * MIN_REDUCED_IMAGE_EDGE_RATIO * max_edge:
        return 1, cv2.IMREAD_COLOR
    if edge < 4 * MIN_REDUCED_IMAGE_EDGE_RATIO * max_edge:
        return 2, cv2.IMREAD_REDUCED_COLOR_2
    if edge < 8 * MIN_REDUCED_IMAGE_EDGE_RATIO * max_edge:
        return 4, cv2.IMREAD_REDUCED_COLOR_4
    return 8, cv2.IMREAD_REDUCED_COLOR_8
