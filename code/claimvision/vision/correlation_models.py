"""Strict immutable schemas for spatially correlated local vision signals."""

from __future__ import annotations

from enum import StrEnum
from math import isclose
from sys import float_info
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VisionSignal(StrEnum):
    """Normalized local evidence channels accepted by the correlator."""

    COLOR = "color"
    DEPTH = "depth"
    TEXTURE = "texture"
    EDGE = "edge"


class CorrelatedPattern(StrEnum):
    """Conservative pattern supported by multiple spatially aligned signals."""

    NONE = "none"
    SCRATCH_LIKE = "scratch_like"
    DENT_LIKE = "dent_like"
    STRUCTURAL_DEFORMATION = "structural_deformation"
    MULTIMODAL_ANOMALY = "multimodal_anomaly"


class SignalWeights(BaseModel):
    """Normalized immutable contribution weights for four primary signals."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    color: float = Field(ge=0.0, le=1.0)
    depth: float = Field(ge=0.0, le=1.0)
    texture: float = Field(ge=0.0, le=1.0)
    edge: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum(self) -> Self:
        """Require normalized weights so output scoring remains interpretable."""
        if not isclose(
            self.color + self.depth + self.texture + self.edge,
            1.0,
            rel_tol=0.0,
            abs_tol=float_info.epsilon * len(VisionSignal),
        ):
            raise ValueError("Signal weights must sum to one")
        return self


class CellReference(BaseModel):
    """One row and column belonging to a correlated region."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row: int = Field(ge=0)
    column: int = Field(ge=0)


class CorrelatedCell(BaseModel):
    """Aligned modal scores and fused interpretation for one source cell."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row: int = Field(ge=0)
    column: int = Field(ge=0)
    x_start: int = Field(ge=0)
    y_start: int = Field(ge=0)
    x_end: int = Field(gt=0)
    y_end: int = Field(gt=0)
    color_score: float = Field(ge=0.0, le=1.0)
    depth_score: float = Field(ge=0.0, le=1.0)
    texture_score: float = Field(ge=0.0, le=1.0)
    edge_score: float = Field(ge=0.0, le=1.0)
    boundary_score: float = Field(ge=0.0, le=1.0)
    scratch_score: float = Field(ge=0.0, le=1.0)
    dent_score: float = Field(ge=0.0, le=1.0)
    fused_score: float = Field(ge=0.0, le=1.0)
    signal_count: int = Field(ge=0, le=4)
    supported_by: tuple[VisionSignal, ...]
    pattern: CorrelatedPattern

    @model_validator(mode="after")
    def validate_cell(self) -> Self:
        """Reject inverted geometry or inconsistent signal support metadata."""
        if self.x_start >= self.x_end or self.y_start >= self.y_end:
            raise ValueError("Correlated cell bounds are inverted")
        if len(set(self.supported_by)) != len(self.supported_by):
            raise ValueError("Correlated cell signal support contains duplicates")
        if self.signal_count != len(self.supported_by):
            raise ValueError("Correlated cell signal count is inconsistent")
        return self


class CorrelatedRegion(BaseModel):
    """Connected source area whose cells cross the fusion threshold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int = Field(gt=0)
    x_start: int = Field(ge=0)
    y_start: int = Field(ge=0)
    x_end: int = Field(gt=0)
    y_end: int = Field(gt=0)
    max_score: float = Field(ge=0.0, le=1.0)
    mean_score: float = Field(ge=0.0, le=1.0)
    pattern: CorrelatedPattern
    supported_by: tuple[VisionSignal, ...]
    cells: tuple[CellReference, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_region(self) -> Self:
        """Reject invalid bounds, duplicate cells, or inconsistent scores."""
        if self.x_start >= self.x_end or self.y_start >= self.y_end:
            raise ValueError("Correlated region bounds are inverted")
        if self.mean_score > self.max_score:
            raise ValueError("Correlated region mean exceeds its maximum")
        references = {(cell.row, cell.column) for cell in self.cells}
        if len(references) != len(self.cells):
            raise ValueError("Correlated region contains duplicate cells")
        return self


class SignalCorrelation(BaseModel):
    """Complete aligned evidence grid and ranked multimodal damage regions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    grid_rows: int = Field(gt=0)
    grid_columns: int = Field(gt=0)
    damage_threshold: float = Field(ge=0.0, le=1.0)
    signal_threshold: float = Field(ge=0.0, le=1.0)
    overall_damage_score: float = Field(ge=0.0, le=1.0)
    weights: SignalWeights
    correlated_grid: tuple[CorrelatedCell, ...]
    regions: tuple[CorrelatedRegion, ...]

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        """Require complete bounded cells and contiguous region ranks."""
        if len(self.correlated_grid) != self.grid_rows * self.grid_columns:
            raise ValueError("Correlated grid size does not match its dimensions")
        if any(
            cell.x_end > self.source_width or cell.y_end > self.source_height
            for cell in self.correlated_grid
        ):
            raise ValueError("Correlated grid is outside source dimensions")
        if tuple(region.rank for region in self.regions) != tuple(
            range(1, len(self.regions) + 1)
        ):
            raise ValueError("Correlated region ranks are not contiguous")
        return self
