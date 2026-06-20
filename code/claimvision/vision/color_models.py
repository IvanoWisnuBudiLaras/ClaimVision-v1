"""Strict immutable output schemas for local RGB analysis."""

from pydantic import BaseModel, ConfigDict, Field


class DominantColor(BaseModel):
    """One deterministic quantized RGB mode and its sampled fraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    red: int = Field(ge=0, le=255)
    green: int = Field(ge=0, le=255)
    blue: int = Field(ge=0, le=255)
    fraction: float = Field(ge=0.0, le=1.0)


class ColorAnomalyCell(BaseModel):
    """Mean RGB and robust anomaly score for one spatial grid cell."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row: int = Field(ge=0)
    column: int = Field(ge=0)
    x_start: int = Field(ge=0)
    y_start: int = Field(ge=0)
    x_end: int = Field(gt=0)
    y_end: int = Field(gt=0)
    mean_red: float = Field(ge=0.0, le=255.0)
    mean_green: float = Field(ge=0.0, le=255.0)
    mean_blue: float = Field(ge=0.0, le=255.0)
    anomaly_score: float = Field(ge=0.0, le=1.0)
    anomalous: bool


class ColorAnalysis(BaseModel):
    """Dominant colors and a row-major spatial RGB anomaly grid."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    sampled_pixels: int = Field(gt=0)
    grid_rows: int = Field(gt=0)
    grid_columns: int = Field(gt=0)
    global_mean_red: float = Field(ge=0.0, le=255.0)
    global_mean_green: float = Field(ge=0.0, le=255.0)
    global_mean_blue: float = Field(ge=0.0, le=255.0)
    dominant_colors: tuple[DominantColor, ...]
    anomaly_grid: tuple[ColorAnomalyCell, ...]

    @property
    def anomalous_cell_count(self) -> int:
        """Return the number of cells crossing the configured threshold."""
        return sum(cell.anomalous for cell in self.anomaly_grid)
