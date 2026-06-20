"""Resource-owning callable graph tool for image and video evidence analysis."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from types import TracebackType
from typing import Self, cast

from claimvision.agent.enums import EvidenceStage, ProcessingStage
from claimvision.agent.state import ClaimState
from claimvision.agent.state_records import (
    ImageEvidenceRecord,
    StateIssue,
    VideoFrameSelection,
)
from claimvision.agent.tools.errors import AgentToolClosedError, AgentToolInputError
from claimvision.agent.tools.protocols import DepthAnalyzerProtocol
from claimvision.agent.tools.vision_analysis import (
    SIGNAL_STAGES,
    FrameSignals,
    analyze_view,
)
from claimvision.agent.tools.vision_records import (
    VISION_FAILURES,
    build_record,
    exif_issue,
    failed_record,
    media_path,
)
from claimvision.memory import ImageView
from claimvision.preprocessor import (
    DetectedFile,
    ExifAnalysisError,
    ExifAnalyzer,
    FileDetectionError,
    FileDetector,
    ImageConverter,
    MediaKind,
    VideoExtractor,
)
from claimvision.vision import (
    ColorAnalyzer,
    EdgeDetector,
    SignalCorrelator,
    TextureAnalyzer,
)


class VisionTool:
    """Analyze media serially and own the reusable depth model session."""

    __slots__ = (
        "_closed", "_color", "_converter", "_correlator", "_depth",
        "_detector", "_edge", "_exif", "_lock", "_root", "_texture",
        "_videos",
    )

    def __init__(
        self,
        images_root: Path,
        depth_analyzer: DepthAnalyzerProtocol,
        *,
        max_edge_pixels: int,
        max_buffer_bytes: int,
        video_frame_limit: int,
        video_scan_limit: int,
    ) -> None:
        """Adopt depth ownership and build confined, bounded media dependencies."""
        self._depth = depth_analyzer
        try:
            self._root = images_root.resolve(strict=True)
            self._detector = FileDetector(self._root)
            self._converter = ImageConverter(
                self._root, max_edge_pixels, max_buffer_bytes
            )
            self._videos = VideoExtractor(
                self._root, video_frame_limit, max_edge_pixels,
                max_buffer_bytes, video_scan_limit,
            )
            self._exif = ExifAnalyzer(
                self._root, max_container_bytes=max_buffer_bytes
            )
            self._color = ColorAnalyzer()
            self._texture = TextureAnalyzer(max_buffer_bytes=max_buffer_bytes)
            self._edge = EdgeDetector(max_buffer_bytes=max_buffer_bytes)
            self._correlator = SignalCorrelator()
        except (FileDetectionError, OSError, ValueError):
            depth_analyzer.close()
            raise
        self._lock, self._closed = Lock(), False

    def __call__(self, state: ClaimState) -> ClaimState:
        """Return serial evidence updates while processing only one media at once."""
        analyzed = tuple(self.analyze(record) for record in state["image_evidence"])
        return cast(ClaimState, {
            "image_evidence": analyzed,
            "stage": ProcessingStage.MEDIA_ANALYZED,
        })

    def analyze(self, record: ImageEvidenceRecord) -> ImageEvidenceRecord:
        """Analyze one record or convert an expected media failure into an issue."""
        with self._lock:
            if self._closed:
                raise AgentToolClosedError("Vision tool is closed")
            if EvidenceStage.CORRELATED in record.completed_stages:
                return record
            try:
                return self._analyze_record(record)
            except VISION_FAILURES as error:
                return failed_record(record, error)

    def _analyze_record(self, record: ImageEvidenceRecord) -> ImageEvidenceRecord:
        path = media_path(self._root, record.relative_path)
        detected = self._detector.detect(path, strict=True)
        if detected.kind is MediaKind.IMAGE:
            return self._analyze_image(record, detected)
        if detected.kind is MediaKind.VIDEO:
            return self._analyze_video(record, detected)
        raise AgentToolInputError("Submitted media is not an image or video")

    def _analyze_image(
        self, record: ImageEvidenceRecord, detected: DetectedFile
    ) -> ImageEvidenceRecord:
        issues: tuple[StateIssue, ...] = ()
        try:
            exif = self._exif.analyze(detected)
        except ExifAnalysisError:
            exif = None
            issues = (exif_issue(record.image_id),)
        with self._converter.convert(detected) as image, image.view() as view:
            signals = self._signals(view)
        stages = set(SIGNAL_STAGES) | {EvidenceStage.DETECTED}
        if exif is not None:
            stages.add(EvidenceStage.EXIF_ANALYZED)
        return build_record(
            record, detected, signals, frozenset(stages), exif=exif, issues=issues
        )

    def _analyze_video(
        self, record: ImageEvidenceRecord, detected: DetectedFile
    ) -> ImageEvidenceRecord:
        best: tuple[FrameSignals, int, float] | None = None
        count = 0
        with self._videos.extract(detected) as frames:
            for frame in frames:
                with frame, frame.image.view() as view:
                    signals = self._signals(view)
                count += 1
                candidate = (signals, frame.index, frame.timestamp_seconds)
                if best is None or signals.correlation.overall_damage_score > (
                    best[0].correlation.overall_damage_score
                ):
                    best = candidate
        if best is None:
            raise AgentToolInputError("Video contains no analyzable frames")
        signals, index, timestamp = best
        selection = VideoFrameSelection(count, index, timestamp)
        stages = set(SIGNAL_STAGES) | {
            EvidenceStage.DETECTED, EvidenceStage.VIDEO_SAMPLED,
        }
        return build_record(
            record, detected, signals, frozenset(stages),
            video_selection=selection,
        )

    def _signals(self, view: ImageView) -> FrameSignals:
        return analyze_view(
            view, self._color, self._depth,
            self._texture, self._edge, self._correlator,
        )

    def close(self) -> None:
        """Release the adopted depth analyzer once under the analysis lock."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._depth.close()

    def __enter__(self) -> Self:
        """Return the open resource-owning tool."""
        if self._closed:
            raise AgentToolClosedError("Closed vision tool cannot be re-entered")
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None,
        exc_value: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        """Release the model session regardless of graph failure."""
        self.close()
