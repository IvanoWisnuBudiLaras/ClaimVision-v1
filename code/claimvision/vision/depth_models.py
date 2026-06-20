"""Immutable model specification and depth analysis output schemas."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from claimvision.config import (
    DEPTH_MODEL_FILENAME,
    DEPTH_MODEL_REPO_ID,
    DEPTH_MODEL_REVISION,
    DEPTH_MODEL_SHA256,
    DEPTH_MODEL_SIZE_BYTES,
)


@dataclass(frozen=True, slots=True)
class DepthModelSpec:
    """Pinned remote identity and local integrity contract for model weights."""

    repo_id: str = DEPTH_MODEL_REPO_ID
    revision: str = DEPTH_MODEL_REVISION
    filename: str = DEPTH_MODEL_FILENAME
    sha256: str = DEPTH_MODEL_SHA256
    size_bytes: int = DEPTH_MODEL_SIZE_BYTES


class DepthCell(BaseModel):
    """Relative Z-axis and surface variation for one depth-map cell."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row: int = Field(ge=0)
    column: int = Field(ge=0)
    x_start: int = Field(ge=0)
    y_start: int = Field(ge=0)
    x_end: int = Field(gt=0)
    y_end: int = Field(gt=0)
    mean_relative_depth: float = Field(ge=0.0, le=1.0)
    depth_stddev: float = Field(ge=0.0)
    surface_roughness: float = Field(ge=0.0)
    anomaly_score: float = Field(ge=0.0, le=1.0)
    anomalous: bool


class DepthAnalysis(BaseModel):
    """Normalized relative-depth summary and row-major surface grid."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_repo_id: str
    model_revision: str
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    map_width: int = Field(gt=0)
    map_height: int = Field(gt=0)
    normalization_low: float
    normalization_high: float
    mean_relative_depth: float = Field(ge=0.0, le=1.0)
    depth_stddev: float = Field(ge=0.0)
    grid_rows: int = Field(gt=0)
    grid_columns: int = Field(gt=0)
    surface_grid: tuple[DepthCell, ...]

    @property
    def anomalous_cell_count(self) -> int:
        """Return the number of cells with unusual local surface variation."""
        return sum(cell.anomalous for cell in self.surface_grid)
