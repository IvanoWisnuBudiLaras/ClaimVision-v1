"""Immutable slotted runtime records owned by ClaimState."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import isfinite
from pathlib import PurePosixPath

from claimvision.agent.enums import EvidenceStage, ProcessingStage
from claimvision.agent.errors import (
    ClaimStateLimitError,
    ClaimStateMergeConflictError,
    ClaimStateValidationError,
)
from claimvision.agent.state_models import validate_media_path
from claimvision.config import (
    MAX_STATE_CODE_CHARS,
    MAX_STATE_ERRORS,
    MAX_STATE_ID_CHARS,
    MAX_STATE_ISSUE_CHARS,
)
from claimvision.preprocessor.exif_models import ExifReport
from claimvision.preprocessor.models import DetectedFile
from claimvision.vision.color_models import ColorAnalysis
from claimvision.vision.correlation_models import SignalCorrelation
from claimvision.vision.depth_models import DepthAnalysis
from claimvision.vision.edge_models import EdgeAnalysis
from claimvision.vision.texture_models import TextureAnalysis

_CODE_PATTERN = re.compile(rf"[A-Z][A-Z0-9_]{{1,{MAX_STATE_CODE_CHARS - 1}}}")
_IDENTIFIER_PATTERN = re.compile(rf"[A-Za-z0-9_-]{{1,{MAX_STATE_ID_CHARS}}}")


@dataclass(frozen=True, slots=True)
class StateIssue:
    """Sanitized, bounded problem observed during one processing stage."""

    code: str
    stage: ProcessingStage
    message: str
    retryable: bool = False
    image_id: str | None = None

    def __post_init__(self) -> None:
        """Reject unsafe identifiers and unbounded or control-rich messages."""
        if _CODE_PATTERN.fullmatch(self.code) is None:
            raise ClaimStateValidationError("State issue code is invalid")
        if not self.message.strip() or len(self.message) > MAX_STATE_ISSUE_CHARS:
            raise ClaimStateValidationError("State issue message length is invalid")
        if any(ord(character) < 32 for character in self.message):
            raise ClaimStateValidationError(
                "State issue message has control characters"
            )
        if self.image_id is not None and not _valid_identifier(self.image_id):
            raise ClaimStateValidationError("State issue image ID is invalid")


@dataclass(frozen=True, slots=True)
class VideoFrameSelection:
    """Summary of streamed video frames without retaining decoded pixels."""

    analyzed_frame_count: int
    selected_frame_index: int
    selected_timestamp_seconds: float

    def __post_init__(self) -> None:
        """Reject impossible frame identities or non-finite timestamps."""
        valid = (
            self.analyzed_frame_count > 0
            and 0 <= self.selected_frame_index < self.analyzed_frame_count
            and isfinite(self.selected_timestamp_seconds)
            and self.selected_timestamp_seconds >= 0.0
        )
        if not valid:
            raise ClaimStateValidationError("Video frame selection is invalid")


@dataclass(frozen=True, slots=True)
class ImageEvidenceRecord:
    """Owned immutable analyses for one image, never a decoded pixel buffer."""

    image_id: str
    relative_path: str
    completed_stages: frozenset[EvidenceStage] = frozenset()
    detected_file: DetectedFile | None = None
    video_selection: VideoFrameSelection | None = None
    exif: ExifReport | None = None
    color: ColorAnalysis | None = None
    depth: DepthAnalysis | None = None
    texture: TextureAnalysis | None = None
    edge: EdgeAnalysis | None = None
    correlation: SignalCorrelation | None = None
    issues: tuple[StateIssue, ...] = ()

    def __post_init__(self) -> None:
        """Validate identity, path safety, issue bounds, and stage completeness."""
        if not _valid_identifier(self.image_id):
            raise ClaimStateValidationError("Image evidence ID is invalid")
        if PurePosixPath(self.relative_path).stem != self.image_id:
            raise ClaimStateValidationError("Image evidence ID does not match its path")
        try:
            validate_media_path(self.relative_path)
        except ValueError as error:
            raise ClaimStateValidationError(str(error)) from error
        if len(self.issues) > MAX_STATE_ERRORS:
            raise ClaimStateLimitError("Image evidence has too many issues")
        if any(
            issue.image_id is not None and issue.image_id != self.image_id
            for issue in self.issues
        ):
            raise ClaimStateValidationError(
                "Image evidence contains an issue for another image"
            )
        self._validate_stage_contract()

    def merge(self, other: ImageEvidenceRecord) -> ImageEvidenceRecord:
        """Merge disjoint node results and fail on incompatible duplicate fields."""
        if self.identity != other.identity:
            raise ClaimStateMergeConflictError("Image evidence identities differ")
        return ImageEvidenceRecord(
            image_id=self.image_id,
            relative_path=self.relative_path,
            completed_stages=self.completed_stages | other.completed_stages,
            detected_file=_merge_value("detected_file", self.detected_file,
                                       other.detected_file, self.image_id),
            video_selection=_merge_value(
                "video_selection", self.video_selection,
                other.video_selection, self.image_id,
            ),
            exif=_merge_value("exif", self.exif, other.exif, self.image_id),
            color=_merge_value("color", self.color, other.color, self.image_id),
            depth=_merge_value("depth", self.depth, other.depth, self.image_id),
            texture=_merge_value("texture", self.texture, other.texture,
                                 self.image_id),
            edge=_merge_value("edge", self.edge, other.edge, self.image_id),
            correlation=_merge_value("correlation", self.correlation,
                                     other.correlation, self.image_id),
            issues=_merge_issues(self.issues, other.issues),
        )

    @property
    def identity(self) -> tuple[str, str]:
        """Return the stable reducer identity for this evidence record."""
        return self.image_id, self.relative_path

    def _validate_stage_contract(self) -> None:
        fields = (
            (EvidenceStage.DETECTED, self.detected_file),
            (EvidenceStage.VIDEO_SAMPLED, self.video_selection),
            (EvidenceStage.EXIF_ANALYZED, self.exif),
            (EvidenceStage.COLOR_ANALYZED, self.color),
            (EvidenceStage.DEPTH_ANALYZED, self.depth),
            (EvidenceStage.TEXTURE_ANALYZED, self.texture),
            (EvidenceStage.EDGE_ANALYZED, self.edge),
            (EvidenceStage.CORRELATED, self.correlation),
        )
        if any((stage in self.completed_stages) != (value is not None)
               for stage, value in fields):
            raise ClaimStateValidationError(
                "Image evidence stages do not match populated analyses"
            )


def _valid_identifier(value: str) -> bool:
    return _IDENTIFIER_PATTERN.fullmatch(value) is not None


def _merge_value[T](
    name: str, left: T | None, right: T | None, image_id: str
) -> T | None:
    if left is None:
        return right
    if right is None or left == right:
        return left
    raise ClaimStateMergeConflictError(
        f"Conflicting {name} analysis for image {image_id}"
    )


def _merge_issues(
    left: tuple[StateIssue, ...], right: tuple[StateIssue, ...]
) -> tuple[StateIssue, ...]:
    merged = tuple(dict.fromkeys((*left, *right)))
    if len(merged) > MAX_STATE_ERRORS:
        raise ClaimStateLimitError("Merged image evidence has too many issues")
    return merged
