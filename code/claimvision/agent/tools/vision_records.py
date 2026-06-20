"""Record construction and sanitized failure mapping for VisionTool."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PurePosixPath

from claimvision.agent.enums import EvidenceStage, ProcessingStage
from claimvision.agent.state_records import (
    ImageEvidenceRecord,
    StateIssue,
    VideoFrameSelection,
)
from claimvision.agent.tools.errors import AgentToolInputError
from claimvision.agent.tools.vision_analysis import FrameSignals
from claimvision.memory import ResourceOwnershipError
from claimvision.preprocessor import (
    DetectedFile,
    ExifReport,
    FileDetectionError,
    ImageConversionError,
    ImageMemoryBudgetError,
    MediaPathOutsideRootError,
    VideoExtractionError,
)
from claimvision.vision import (
    DepthAnalysisError,
    DepthModelUnavailableError,
    EdgeAnalysisError,
    SignalCorrelationError,
    TextureAnalysisError,
)

VISION_FAILURES = (
    AgentToolInputError,
    FileDetectionError,
    ImageConversionError,
    VideoExtractionError,
    DepthAnalysisError,
    TextureAnalysisError,
    EdgeAnalysisError,
    SignalCorrelationError,
    ResourceOwnershipError,
    MemoryError,
)


def build_record(
    source: ImageEvidenceRecord,
    detected: DetectedFile,
    signals: FrameSignals,
    stages: frozenset[EvidenceStage],
    *,
    exif: ExifReport | None = None,
    video_selection: VideoFrameSelection | None = None,
    issues: tuple[StateIssue, ...] = (),
) -> ImageEvidenceRecord:
    """Freeze all serializable products while excluding borrowed pixel memory."""
    return ImageEvidenceRecord(
        image_id=source.image_id,
        relative_path=source.relative_path,
        completed_stages=stages,
        detected_file=detected,
        video_selection=video_selection,
        exif=exif,
        color=signals.color,
        depth=signals.depth,
        texture=signals.texture,
        edge=signals.edge,
        correlation=signals.correlation,
        issues=tuple(dict.fromkeys((*source.issues, *issues))),
    )


def failed_record(
    source: ImageEvidenceRecord, error: BaseException
) -> ImageEvidenceRecord:
    """Preserve prior evidence and append a static non-sensitive failure."""
    code, message, retryable = _failure_details(error)
    issue = StateIssue(
        code=code,
        stage=ProcessingStage.MEDIA_ANALYZED,
        message=message,
        retryable=retryable,
        image_id=source.image_id,
    )
    return replace(
        source, issues=tuple(dict.fromkeys((*source.issues, issue)))
    )


def exif_issue(image_id: str) -> StateIssue:
    """Return a static issue that cannot expose malformed metadata content."""
    return StateIssue(
        code="EXIF_ANALYSIS_FAILED",
        stage=ProcessingStage.MEDIA_ANALYZED,
        message="Image metadata could not be analyzed safely.",
        retryable=False,
        image_id=image_id,
    )


def media_path(images_root: Path, raw: str) -> Path:
    """Map a contract-relative media path to the configured image root."""
    relative = PurePosixPath(raw)
    if not relative.parts or relative.parts[0] != images_root.name:
        raise AgentToolInputError("Media path does not target the image root")
    return images_root.parent.joinpath(*relative.parts)


def _failure_details(error: BaseException) -> tuple[str, str, bool]:
    if isinstance(error, MediaPathOutsideRootError | AgentToolInputError):
        return "MEDIA_SECURITY_REJECTED", "Media failed its security contract.", False
    if isinstance(error, DepthModelUnavailableError):
        return "DEPTH_MODEL_UNAVAILABLE", "Depth model is unavailable.", True
    if isinstance(error, ImageMemoryBudgetError | MemoryError):
        return "VISION_MEMORY_LIMIT", "Media exceeded the vision memory limit.", False
    return "VISION_ANALYSIS_FAILED", "Media analysis could not complete.", False
