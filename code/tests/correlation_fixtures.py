"""Controlled strict vision-analysis fixtures for signal-correlation tests."""

from __future__ import annotations

from dataclasses import dataclass

from claimvision.vision import (
    BoundaryCandidate,
    BoundaryPoint,
    ColorAnalysis,
    ColorAnomalyCell,
    DepthAnalysis,
    DepthCell,
    EdgeAnalysis,
    EdgeCell,
    TextureAnalysis,
    TextureCell,
    TexturePattern,
)

Scores = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class VisionBundle:
    """Four compatible analysis models for one synthetic source image."""

    color: ColorAnalysis
    depth: DepthAnalysis
    texture: TextureAnalysis
    edge: EdgeAnalysis


def make_bundle(
    color_scores: Scores = (0.0, 0.0, 0.0, 0.0),
    depth_scores: Scores = (0.0, 0.0, 0.0, 0.0),
    texture_scores: Scores = (0.0, 0.0, 0.0, 0.0),
    edge_scores: Scores = (0.0, 0.0, 0.0, 0.0),
    scratch_scores: Scores = (0.0, 0.0, 0.0, 0.0),
    dent_scores: Scores = (0.0, 0.0, 0.0, 0.0),
    boundary_score: float = 0.0,
    width: int = 80,
    height: int = 80,
) -> VisionBundle:
    """Build a 2x2 source grid with a separately scaled 40x40 depth map."""
    color_cells = _color_cells(width, height, color_scores)
    depth_cells = _depth_cells(depth_scores)
    texture_cells = _texture_cells(
        width, height, texture_scores, scratch_scores, dent_scores
    )
    edge_cells = _edge_cells(width, height, edge_scores)
    return VisionBundle(
        _color(width, height, color_cells),
        _depth(width, height, depth_cells),
        _texture(width, height, texture_cells),
        _edge(width, height, edge_cells, boundary_score),
    )


def _color_cells(
    width: int, height: int, scores: Scores
) -> tuple[ColorAnomalyCell, ...]:
    color_cells = tuple(
        ColorAnomalyCell(
            row=index // 2, column=index % 2, **_box(width, height, index),
            mean_red=0.0, mean_green=0.0, mean_blue=0.0,
            anomaly_score=score, anomalous=score >= 0.5,
        )
        for index, score in enumerate(scores)
    )
    return color_cells


def _depth_cells(scores: Scores) -> tuple[DepthCell, ...]:
    return tuple(
        DepthCell(
            row=index // 2, column=index % 2, **_box(40, 40, index),
            mean_relative_depth=0.0, depth_stddev=0.0, surface_roughness=0.0,
            anomaly_score=score, anomalous=score >= 0.5,
        )
        for index, score in enumerate(scores)
    )


def _edge_cells(
    width: int, height: int, scores: Scores
) -> tuple[EdgeCell, ...]:
    return tuple(
        EdgeCell(
            row=index // 2, column=index % 2, **_box(width, height, index),
            edge_density=score, anomaly_score=score, anomalous=score >= 0.5,
        )
        for index, score in enumerate(scores)
    )


def _texture_cells(
    width: int, height: int, texture: Scores, scratch: Scores, dent: Scores
) -> tuple[TextureCell, ...]:
    return tuple(
        TextureCell(
            row=index // 2, column=index % 2, **_box(width, height, index),
            mean_energy=score, directional_dominance=0.0,
            anomaly_score=score, scratch_score=scratch[index],
            dent_score=dent[index], pattern=TexturePattern.NONE,
        )
        for index, score in enumerate(texture)
    )


def _color(
    width: int, height: int, cells: tuple[ColorAnomalyCell, ...]
) -> ColorAnalysis:
    return ColorAnalysis(
        width=width, height=height, sampled_pixels=width * height,
        grid_rows=2, grid_columns=2,
        global_mean_red=0.0, global_mean_green=0.0, global_mean_blue=0.0,
        dominant_colors=(), anomaly_grid=cells,
    )


def _depth(width: int, height: int, cells: tuple[DepthCell, ...]) -> DepthAnalysis:
    return DepthAnalysis(
        model_repo_id="test/depth", model_revision="revision",
        source_width=width, source_height=height, map_width=40, map_height=40,
        normalization_low=0.0, normalization_high=1.0,
        mean_relative_depth=0.0, depth_stddev=0.0,
        grid_rows=2, grid_columns=2, surface_grid=cells,
    )


def _texture(
    width: int, height: int, cells: tuple[TextureCell, ...]
) -> TextureAnalysis:
    return TextureAnalysis(
        source_width=width, source_height=height,
        analysis_width=width, analysis_height=height,
        grid_rows=2, grid_columns=2, global_mean_energy=0.0,
        orientation_responses=(), texture_grid=cells,
    )


def _edge(
    width: int, height: int, cells: tuple[EdgeCell, ...], score: float
) -> EdgeAnalysis:
    boundaries = (_boundary(width, height, score),) if score > 0.0 else ()
    return EdgeAnalysis(
        source_width=width, source_height=height,
        analysis_width=width, analysis_height=height,
        canny_lower_threshold=1, canny_upper_threshold=2,
        edge_pixel_count=0, global_edge_density=0.0,
        grid_rows=2, grid_columns=2, edge_grid=cells,
        boundary_candidates=boundaries,
    )


def _boundary(width: int, height: int, score: float) -> BoundaryCandidate:
    x1, y1 = width // 2, height // 2
    return BoundaryCandidate(
        rank=1, x_start=0, y_start=0, x_end=x1, y_end=y1,
        area_fraction=0.25, perimeter_pixels=float(x1 + y1) * 2.0,
        edge_density=score, solidity=1.0, compactness=1.0,
        boundary_score=score,
        polygon=(
            BoundaryPoint(x=0, y=0), BoundaryPoint(x=x1, y=0),
            BoundaryPoint(x=x1, y=y1), BoundaryPoint(x=0, y=y1),
        ),
    )


def _box(width: int, height: int, index: int) -> dict[str, int]:
    row, column = divmod(index, 2)
    return {
        "x_start": column * width // 2, "y_start": row * height // 2,
        "x_end": (column + 1) * width // 2,
        "y_end": (row + 1) * height // 2,
    }
