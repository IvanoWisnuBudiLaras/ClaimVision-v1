"""Ownership, security, and temporal sampling tests for video extraction."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest

from claimvision.preprocessor import (
    DetectedFile,
    FileDetector,
    ImageMemoryBudgetError,
    MediaChangedError,
    NonVideoMediaError,
    UnreleasedVideoFrameError,
    VideoDecodeError,
    VideoExtractor,
)


def _write_video(path: Path, frame_count: int = 12) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=6)
        stream.width = 64
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        for index in range(frame_count):
            pixels = np.full((48, 64, 3), index * 15, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _detected_video(path: Path) -> DetectedFile:
    return FileDetector(path.parent).detect(path, strict=True)


def test_extracts_temporally_distributed_owned_frames(tmp_path: Path) -> None:
    """Representative frames should be RGB, ordered, and individually owned."""
    path = tmp_path / "evidence.mp4"
    _write_video(path)
    timestamps: list[float] = []
    with VideoExtractor(tmp_path, frame_limit=3).extract(
        _detected_video(path)
    ) as frames:
        for extracted in frames:
            with extracted:
                timestamps.append(extracted.timestamp_seconds)
                with extracted.image.view() as view:
                    assert view.array.shape == (48, 64, 3)
                    assert view.array.dtype == np.uint8
    assert len(timestamps) == 3
    assert timestamps == sorted(timestamps)


def test_previous_frame_must_be_released_before_advancing(tmp_path: Path) -> None:
    """The stream must never retain two decoded frame owners."""
    path = tmp_path / "evidence.mp4"
    _write_video(path)
    with VideoExtractor(tmp_path, frame_limit=2).extract(
        _detected_video(path)
    ) as frames:
        first = next(frames)
        with pytest.raises(UnreleasedVideoFrameError):
            next(frames)
        assert first.closed


def test_context_exit_releases_unconsumed_frame(tmp_path: Path) -> None:
    """Leaving iteration early must close the outstanding image owner."""
    path = tmp_path / "evidence.mp4"
    _write_video(path)
    with VideoExtractor(tmp_path).extract(_detected_video(path)) as frames:
        first = next(frames)
        assert not first.closed
    assert first.closed


def test_non_video_and_corrupt_video_are_typed(tmp_path: Path) -> None:
    """Wrong media kinds and broken containers should not leak codec errors."""
    image = tmp_path / "image.jpg"
    image.write_bytes(b"\xff\xd8\xff" + bytes(20))
    with pytest.raises(NonVideoMediaError):
        with VideoExtractor(tmp_path).extract(
            FileDetector(tmp_path).detect(image, strict=True)
        ):
            pass
    corrupt = tmp_path / "broken.mp4"
    corrupt.write_bytes(bytes(4) + b"ftypisom" + bytes(20))
    with pytest.raises(VideoDecodeError):
        with VideoExtractor(tmp_path).extract(_detected_video(corrupt)):
            pass


def test_video_change_is_rejected_before_codec_access(tmp_path: Path) -> None:
    """A video must still match the detection used for routing."""
    path = tmp_path / "evidence.mp4"
    _write_video(path)
    detected = _detected_video(path)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(MediaChangedError):
        with VideoExtractor(tmp_path).extract(detected):
            pass


def test_frame_decode_obeys_memory_budget(tmp_path: Path) -> None:
    """Projected decoder memory should fail before frame pixel allocation."""
    path = tmp_path / "evidence.mp4"
    _write_video(path)
    with pytest.raises(ImageMemoryBudgetError):
        with VideoExtractor(tmp_path, max_buffer_bytes=1024).extract(
            _detected_video(path)
        ):
            pass
