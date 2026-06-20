"""Image/video VisionTool integration, ownership, and failure tests."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from claimvision.agent import (
    ClaimInput,
    ClaimObject,
    EvidenceStage,
    ImageEvidenceRecord,
    ProcessingStage,
    VideoFrameSelection,
    create_claim_state,
)
from claimvision.agent.tools import AgentToolClosedError, VisionTool
from claimvision.memory import ImageView
from claimvision.vision import DepthAnalysis, DepthCell


class _DepthAnalyzer:
    __slots__ = ("calls", "closed")

    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    def analyze(self, view: ImageView) -> DepthAnalysis:
        if self.closed:
            raise RuntimeError("closed fake depth analyzer")
        self.calls += 1
        height, width = view.array.shape[:2]
        cell = DepthCell(
            row=0, column=0, x_start=0, y_start=0,
            x_end=width, y_end=height, mean_relative_depth=0.5,
            depth_stddev=0.0, surface_roughness=0.0,
            anomaly_score=0.0, anomalous=False,
        )
        return DepthAnalysis(
            model_repo_id="test/depth", model_revision="pinned",
            source_width=width, source_height=height,
            map_width=width, map_height=height,
            normalization_low=0.0, normalization_high=1.0,
            mean_relative_depth=0.5, depth_stddev=0.0,
            grid_rows=1, grid_columns=1, surface_grid=(cell,),
        )

    def close(self) -> None:
        self.closed = True


def _tool(root: Path, depth: _DepthAnalyzer) -> VisionTool:
    return VisionTool(
        root, depth, max_edge_pixels=64, max_buffer_bytes=16 * 1024 * 1024,
        video_frame_limit=3, video_scan_limit=30,
    )


def _record(relative_path: str) -> ImageEvidenceRecord:
    return ImageEvidenceRecord(Path(relative_path).stem, relative_path)


def test_image_tool_emits_complete_serializable_evidence(tmp_path: Path) -> None:
    """One image borrow should produce all signals and release before return."""
    root = tmp_path / "dataset/images"
    root.mkdir(parents=True)
    path = root / "photo.jpg"
    image = Image.new("RGB", (64, 48), (80, 100, 120))
    exif = image.getexif()
    exif[305] = "Adobe Photoshop"
    image.save(path, exif=exif)
    depth = _DepthAnalyzer()
    tool = _tool(root, depth)
    result = tool.analyze(_record("images/photo.jpg"))
    assert result.correlation is not None
    assert result.exif is not None and result.exif.manipulation_suspected
    assert EvidenceStage.CORRELATED in result.completed_stages
    assert result.video_selection is None
    assert depth.calls == 1
    assert tool.analyze(result) is result
    tool.close()
    assert depth.closed
    with pytest.raises(AgentToolClosedError):
        tool.analyze(result)


def test_callable_returns_graph_update_and_processes_video_stream(
    tmp_path: Path,
) -> None:
    """Video frames must be released serially and only one summary retained."""
    root = tmp_path / "dataset/images"
    root.mkdir(parents=True)
    _write_video(root / "evidence.mp4")
    claim = ClaimInput(
        user_id="user_001", image_paths=("images/evidence.mp4",),
        user_claim="The item is damaged.", claim_object=ClaimObject.PACKAGE,
    )
    depth = _DepthAnalyzer()
    with _tool(root, depth) as tool:
        update = tool(create_claim_state(claim))
    result = update["image_evidence"][0]
    assert update["stage"] is ProcessingStage.MEDIA_ANALYZED
    assert result.video_selection is not None
    assert result.video_selection.analyzed_frame_count == depth.calls == 3
    assert EvidenceStage.VIDEO_SAMPLED in result.completed_stages
    assert result.correlation is not None
    assert depth.closed


def test_symlink_escape_is_sanitized_into_security_issue(tmp_path: Path) -> None:
    """A claim-controlled symlink cannot expose its target path or pixels."""
    root = tmp_path / "dataset/images"
    root.mkdir(parents=True)
    outside = tmp_path / "outside.jpg"
    Image.new("RGB", (8, 8)).save(outside)
    (root / "escape.jpg").symlink_to(outside)
    depth = _DepthAnalyzer()
    with _tool(root, depth) as tool:
        result = tool.analyze(_record("images/escape.jpg"))
    assert result.completed_stages == frozenset()
    assert result.issues[0].code == "MEDIA_SECURITY_REJECTED"
    assert str(outside) not in result.issues[0].message
    assert depth.calls == 0


def test_corrupt_media_returns_typed_static_issue(tmp_path: Path) -> None:
    """Expected decoder failures should not leak raw codec or filesystem details."""
    root = tmp_path / "dataset/images"
    root.mkdir(parents=True)
    (root / "broken.jpg").write_bytes(b"\xff\xd8\xff" + bytes(32))
    depth = _DepthAnalyzer()
    with _tool(root, depth) as tool:
        result = tool.analyze(_record("images/broken.jpg"))
    assert result.issues[0].code == "VISION_ANALYSIS_FAILED"
    assert "broken.jpg" not in result.issues[0].message


def test_constructor_failure_releases_adopted_depth_owner(tmp_path: Path) -> None:
    """Failed root validation must close a depth dependency already transferred."""
    depth = _DepthAnalyzer()
    with pytest.raises(FileNotFoundError):
        _tool(tmp_path / "missing", depth)
    assert depth.closed


def test_video_selection_rejects_impossible_frame_reference() -> None:
    """Checkpoint metadata cannot select a frame outside the analyzed stream."""
    with pytest.raises(ValueError, match="selection"):
        VideoFrameSelection(2, 2, 0.0)


def _write_video(path: Path) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=3)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(6):
            pixels = np.full((48, 64, 3), index * 30, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
