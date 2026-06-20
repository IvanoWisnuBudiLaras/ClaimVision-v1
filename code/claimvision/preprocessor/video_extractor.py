"""Context-managed, bounded representative frame extraction from videos."""
from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import av
import cv2
import numpy as np
from av.container import InputContainer
from av.video.frame import VideoFrame
from av.video.stream import VideoStream
from numpy.typing import NDArray

from claimvision.config import (
    DEFAULT_BUFFER_LIMIT_BYTES,
    DEFAULT_IMAGE_EDGE_PIXELS,
    DEFAULT_VIDEO_FRAME_LIMIT,
    DEFAULT_VIDEO_SCAN_FRAME_LIMIT,
    IMAGE_DECODE_THREAD_COUNT,
    MAX_VIDEO_FRAME_LIMIT,
)
from claimvision.memory import ImageHandle
from claimvision.preprocessor.errors import (
    ImageMemoryBudgetError,
    MediaChangedError,
    NonVideoMediaError,
    UnreleasedVideoFrameError,
    VideoDecodeError,
    VideoExtractionError,
)
from claimvision.preprocessor.image_budget import enforce_iso_budget, target_size
from claimvision.preprocessor.media_security import (
    resolve_media_root,
    secure_media_path,
    validate_detected_stream,
)
from claimvision.preprocessor.models import DetectedFile, MediaKind
from claimvision.preprocessor.video_models import ExtractedVideoFrame

UInt8Image = NDArray[np.uint8]
FrameIterator = Iterator[ExtractedVideoFrame]


class VideoExtractor:
    """Extract temporally distributed frames without retaining a frame list."""

    __slots__ = (
        "_allowed_root", "_frame_limit", "_max_buffer_bytes", "_max_edge_pixels",
        "_scan_limit",
    )

    def __init__(
        self,
        allowed_root: Path,
        frame_limit: int = DEFAULT_VIDEO_FRAME_LIMIT,
        max_edge_pixels: int = DEFAULT_IMAGE_EDGE_PIXELS,
        max_buffer_bytes: int = DEFAULT_BUFFER_LIMIT_BYTES,
        scan_limit: int = DEFAULT_VIDEO_SCAN_FRAME_LIMIT,
    ) -> None:
        """Configure path, count, dimensions, memory, and decode work limits."""
        if not 1 <= frame_limit <= MAX_VIDEO_FRAME_LIMIT:
            raise ValueError("Video frame limit is outside the supported range")
        if min(max_edge_pixels, max_buffer_bytes, scan_limit) <= 0:
            raise ValueError("Video extraction limits must be positive")
        self._allowed_root = resolve_media_root(allowed_root)
        self._frame_limit = frame_limit
        self._max_edge_pixels = max_edge_pixels
        self._max_buffer_bytes = max_buffer_bytes
        self._scan_limit = scan_limit

    @contextmanager
    def extract(self, detected: DetectedFile) -> Iterator[FrameIterator]:
        """Own the file/container while yielding one owned frame at a time."""
        if detected.kind is not MediaKind.VIDEO:
            raise NonVideoMediaError(f"Not a video: {detected.path}")
        path = secure_media_path(detected.path, self._allowed_root)
        try:
            with path.open("rb") as stream:
                validate_detected_stream(stream, detected)
                with av.open(stream, mode="r") as container:
                    video = _primary_video(container)
                    video.codec_context.thread_count = IMAGE_DECODE_THREAD_COUNT
                    self._validate_video_budget(video)
                    frames = self._owned_frames(container, video)
                    try:
                        yield frames
                    finally:
                        frames.close()
        except (VideoExtractionError, MediaChangedError, ImageMemoryBudgetError):
            raise
        except (av.FFmpegError, EOFError, OSError, ValueError) as error:
            raise VideoDecodeError(f"Failed to decode video: {path}") from error

    def _owned_frames(
        self, container: InputContainer, video: VideoStream
    ) -> Generator[ExtractedVideoFrame, None, None]:
        previous: ExtractedVideoFrame | None = None
        try:
            for index, frame in enumerate(self._source_frames(container, video)):
                if previous is not None and not previous.closed:
                    raise UnreleasedVideoFrameError(
                        "Close the current video frame before requesting another"
                    )
                previous = self._convert_frame(frame, video, index)
                yield previous
        finally:
            if previous is not None and not previous.closed:
                previous.close()

    def _validate_video_budget(self, video: VideoStream) -> None:
        source = (video.width, video.height)
        target = target_size(source, self._max_edge_pixels)
        enforce_iso_budget(source, target, 0, self._max_buffer_bytes)

    def _source_frames(
        self, container: InputContainer, video: VideoStream
    ) -> Iterator[VideoFrame]:
        targets = _target_timestamps(video, self._frame_limit)
        if not targets:
            yield from _first_frames(container, video, self._frame_limit)
            return
        seen: set[int] = set()
        # REASON: Temporal seeks avoid decoding an entire long video for sampling.
        for target in targets:
            frame = self._decode_target(container, video, target)
            if frame is not None and frame.pts not in seen:
                if frame.pts is not None:
                    seen.add(frame.pts)
                yield frame

    def _decode_target(
        self, container: InputContainer, video: VideoStream, target: int
    ) -> VideoFrame | None:
        container.seek(target, stream=video, backward=True, any_frame=False)
        candidate: VideoFrame | None = None
        for scanned, frame in enumerate(container.decode(video), start=1):
            candidate = frame
            if frame.pts is None or frame.pts >= target:
                return frame
            if scanned >= self._scan_limit:
                return candidate
        return candidate

    def _convert_frame(
        self, frame: VideoFrame, video: VideoStream, index: int
    ) -> ExtractedVideoFrame:
        source = (frame.width, frame.height)
        target = target_size(source, self._max_edge_pixels)
        enforce_iso_budget(source, target, 0, self._max_buffer_bytes)
        rgb_frame = frame.reformat(
            width=target[0], height=target[1], format="rgb24"
        )
        image = cast(UInt8Image, rgb_frame.to_ndarray())
        image = _apply_rotation(image, video.metadata.get("rotate"))
        timestamp = 0.0 if frame.time is None else float(frame.time)
        return ExtractedVideoFrame(
            index, timestamp, ImageHandle(image, self._max_buffer_bytes)
        )


def _primary_video(container: InputContainer) -> VideoStream:
    if not container.streams.video:
        raise VideoDecodeError("Container has no video stream")
    return container.streams.video[0]


def _target_timestamps(video: VideoStream, limit: int) -> tuple[int, ...]:
    duration = video.duration
    if duration is None or duration <= 0:
        return ()
    return tuple(round(duration * (index + 0.5) / limit) for index in range(limit))


def _first_frames(
    container: InputContainer, video: VideoStream, limit: int
) -> Iterator[VideoFrame]:
    for index, frame in enumerate(container.decode(video)):
        if index >= limit:
            break
        yield frame


def _apply_rotation(image: UInt8Image, raw_rotation: str | None) -> UInt8Image:
    try:
        rotation = 0 if raw_rotation is None else int(raw_rotation) % 360
    except ValueError as error:
        raise VideoDecodeError("Invalid video rotation metadata") from error
    codes = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if rotation == 0:
        return image
    if rotation not in codes:
        raise VideoDecodeError("Unsupported video rotation metadata")
    return cast(UInt8Image, cv2.rotate(image, codes[rotation]))
