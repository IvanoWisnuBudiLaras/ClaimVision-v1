"""Strict immutable schemas for Canny edges and boundary candidates."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BoundaryPoint(BaseModel):
    """One source-coordinate point in a simplified closed boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: int = Field(ge=0)
    y: int = Field(ge=0)


class BoundaryCandidate(BaseModel):
    """Bounded geometric evidence for one closed contour candidate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int = Field(gt=0)
    x_start: int = Field(ge=0)
    y_start: int = Field(ge=0)
    x_end: int = Field(gt=0)
    y_end: int = Field(gt=0)
    area_fraction: float = Field(gt=0.0, le=1.0)
    perimeter_pixels: float = Field(gt=0.0)
    edge_density: float = Field(ge=0.0, le=1.0)
    solidity: float = Field(ge=0.0, le=1.0)
    compactness: float = Field(ge=0.0, le=1.0)
    boundary_score: float = Field(ge=0.0, le=1.0)
    polygon: tuple[BoundaryPoint, ...] = Field(min_length=3, max_length=64)

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        """Reject inverted boxes or polygon points outside their source box."""
        if self.x_start >= self.x_end or self.y_start >= self.y_end:
            raise ValueError("Boundary bounding box is inverted")
        if any(
            not self.x_start <= point.x <= self.x_end
            or not self.y_start <= point.y <= self.y_end
            for point in self.polygon
        ):
            raise ValueError("Boundary polygon is outside its bounding box")
        return self


class EdgeCell(BaseModel):
    """Canny edge density and robust local anomaly for one source cell."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row: int = Field(ge=0)
    column: int = Field(ge=0)
    x_start: int = Field(ge=0)
    y_start: int = Field(ge=0)
    x_end: int = Field(gt=0)
    y_end: int = Field(gt=0)
    edge_density: float = Field(ge=0.0, le=1.0)
    anomaly_score: float = Field(ge=0.0, le=1.0)
    anomalous: bool


class EdgeAnalysis(BaseModel):
    """Adaptive Canny summary, anomaly grid, and ranked closed boundaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    analysis_width: int = Field(gt=0)
    analysis_height: int = Field(gt=0)
    canny_lower_threshold: int = Field(ge=0, le=255)
    canny_upper_threshold: int = Field(ge=0, le=255)
    edge_pixel_count: int = Field(ge=0)
    global_edge_density: float = Field(ge=0.0, le=1.0)
    grid_rows: int = Field(gt=0)
    grid_columns: int = Field(gt=0)
    edge_grid: tuple[EdgeCell, ...]
    boundary_candidates: tuple[BoundaryCandidate, ...]

    @model_validator(mode="after")
    def validate_contract(self) -> Self:
        """Validate threshold, pixel-count, grid, and source-bound invariants."""
        if self.canny_lower_threshold > self.canny_upper_threshold:
            raise ValueError("Canny thresholds are inverted")
        if self.edge_pixel_count > self.analysis_width * self.analysis_height:
            raise ValueError("Edge pixel count exceeds analysis dimensions")
        if len(self.edge_grid) != self.grid_rows * self.grid_columns:
            raise ValueError("Edge grid size does not match its dimensions")
        if any(
            cell.x_end > self.source_width or cell.y_end > self.source_height
            for cell in self.edge_grid
        ):
            raise ValueError("Edge grid is outside source dimensions")
        return self

    @property
    def anomalous_cell_count(self) -> int:
        """Return cells with unusually dense local edge evidence."""
        return sum(cell.anomalous for cell in self.edge_grid)
