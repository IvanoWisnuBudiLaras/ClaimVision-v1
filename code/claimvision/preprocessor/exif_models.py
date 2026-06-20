"""Strict immutable schemas for EXIF analysis output."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from claimvision.preprocessor.models import MediaFormat


class ManipulationSignal(StrEnum):
    """Evidence-backed metadata inconsistencies, never definitive fraud labels."""

    EDITING_SOFTWARE = "editing_software"
    TIMESTAMP_CONFLICT = "timestamp_conflict"
    DIMENSION_MISMATCH = "dimension_mismatch"
    INVALID_ORIENTATION = "invalid_orientation"
    INVALID_GPS = "invalid_gps"
    MALFORMED_METADATA = "malformed_metadata"


class GPSCoordinates(BaseModel):
    """Validated WGS84 coordinates extracted from the GPS EXIF IFD."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    altitude_meters: float | None = None


class ExifReport(BaseModel):
    """Sanitized metadata and transparent manipulation heuristics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    media_format: MediaFormat
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    metadata_bytes: int = Field(ge=0)
    metadata_present: bool
    camera_make: str | None = None
    camera_model: str | None = None
    software: str | None = None
    orientation: int | None = None
    captured_at: datetime | None = None
    digitized_at: datetime | None = None
    modified_at: datetime | None = None
    declared_width: int | None = Field(default=None, gt=0)
    declared_height: int | None = Field(default=None, gt=0)
    gps: GPSCoordinates | None = None
    manipulation_signals: tuple[ManipulationSignal, ...] = ()

    @property
    def manipulation_suspected(self) -> bool:
        """Return whether at least one explainable heuristic was observed."""
        return bool(self.manipulation_signals)
