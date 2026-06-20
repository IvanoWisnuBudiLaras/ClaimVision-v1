"""Strict immutable schemas for local Gabor texture analysis."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class TexturePattern(StrEnum):
    """Conservative local pattern inferred from directional texture energy."""

    NONE = "none"
    SCRATCH_LIKE = "scratch_like"
    DENT_LIKE = "dent_like"
    IRREGULAR = "irregular_texture"


class OrientationResponse(BaseModel):
    """Global mean energy and proportional contribution for one orientation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    orientation_degrees: float = Field(ge=0.0, lt=180.0)
    mean_energy: float = Field(ge=0.0)
    energy_fraction: float = Field(ge=0.0, le=1.0)


class TextureCell(BaseModel):
    """Texture energy and candidate damage pattern for one source-image cell."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row: int = Field(ge=0)
    column: int = Field(ge=0)
    x_start: int = Field(ge=0)
    y_start: int = Field(ge=0)
    x_end: int = Field(gt=0)
    y_end: int = Field(gt=0)
    mean_energy: float = Field(ge=0.0)
    directional_dominance: float = Field(ge=0.0, le=1.0)
    anomaly_score: float = Field(ge=0.0, le=1.0)
    scratch_score: float = Field(ge=0.0, le=1.0)
    dent_score: float = Field(ge=0.0, le=1.0)
    pattern: TexturePattern


class TextureAnalysis(BaseModel):
    """Gabor response summary and row-major candidate pattern grid."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    analysis_width: int = Field(gt=0)
    analysis_height: int = Field(gt=0)
    grid_rows: int = Field(gt=0)
    grid_columns: int = Field(gt=0)
    global_mean_energy: float = Field(ge=0.0)
    orientation_responses: tuple[OrientationResponse, ...]
    texture_grid: tuple[TextureCell, ...]

    @property
    def anomalous_cell_count(self) -> int:
        """Return cells classified as any non-neutral texture pattern."""
        return sum(
            cell.pattern is not TexturePattern.NONE for cell in self.texture_grid
        )

    @property
    def scratch_cell_count(self) -> int:
        """Return cells whose directional response is scratch-like."""
        return sum(
            cell.pattern is TexturePattern.SCRATCH_LIKE for cell in self.texture_grid
        )

    @property
    def dent_cell_count(self) -> int:
        """Return cells whose multi-directional response is dent-like."""
        return sum(
            cell.pattern is TexturePattern.DENT_LIKE for cell in self.texture_grid
        )
