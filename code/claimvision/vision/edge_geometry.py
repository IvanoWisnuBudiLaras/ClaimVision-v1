"""Contour geometry scoring, polygon simplification, and source scaling."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, prod

import cv2
import numpy as np
from numpy.typing import NDArray

from claimvision.config import DEFAULT_EDGE_POLYGON_EPSILON
from claimvision.vision.edge_models import BoundaryCandidate, BoundaryPoint

UInt8Image = NDArray[np.uint8]
IntArray = NDArray[np.int32]
Point = tuple[int, int]


@dataclass(frozen=True, slots=True)
class BoundaryGeometry:
    """Function-scoped contour metrics before source scaling and ranking."""

    box: tuple[int, int, int, int]
    area_fraction: float
    perimeter: float
    edge_density: float
    solidity: float
    compactness: float
    score: float
    polygon: tuple[Point, ...]


def build_boundary_geometry(
    contour: IntArray,
    edges: UInt8Image,
    area_fraction: float,
    max_fraction: float,
    point_limit: int,
) -> BoundaryGeometry:
    """Calculate normalized contour metrics and a bounded closed polygon."""
    x, y, width, height = cv2.boundingRect(contour)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    epsilon = float(np.finfo(np.float32).eps)
    solidity = min(1.0, area / max(hull_area, epsilon))
    compactness = min(1.0, 4.0 * pi * area / max(perimeter**2, 1.0))
    edge_pixels = int(np.count_nonzero(edges[y : y + height, x : x + width]))
    edge_density = min(1.0, edge_pixels / (width * height))
    locality = max(0.0, 1.0 - area_fraction / max_fraction)
    factors = edge_density, solidity, compactness, locality
    score = float(prod(max(value, epsilon) for value in factors))
    score = min(1.0, score ** (1.0 / len(factors)))
    polygon = _simplified_polygon(contour, perimeter, point_limit)
    return BoundaryGeometry(
        (x, y, width, height), area_fraction, perimeter,
        edge_density, solidity, compactness, score, polygon,
    )


def build_source_boundary(
    item: BoundaryGeometry,
    rank: int,
    source_width: int,
    source_height: int,
    analysis_width: int,
    analysis_height: int,
) -> BoundaryCandidate:
    """Scale one analysis-space geometry into a strict source-space model."""
    scale_x, scale_y = source_width / analysis_width, source_height / analysis_height
    x, y, width, height = item.box
    x0, y0 = round(x * scale_x), round(y * scale_y)
    x1 = min(source_width, round((x + width) * scale_x))
    y1 = min(source_height, round((y + height) * scale_y))
    points = tuple(
        BoundaryPoint(
            x=min(x1, max(x0, round(px * scale_x))),
            y=min(y1, max(y0, round(py * scale_y))),
        )
        for px, py in item.polygon
    )
    perimeter_scale = (scale_x + scale_y) / 2.0
    return BoundaryCandidate(
        rank=rank, x_start=x0, y_start=y0, x_end=x1, y_end=y1,
        area_fraction=item.area_fraction,
        perimeter_pixels=item.perimeter * perimeter_scale,
        edge_density=item.edge_density, solidity=item.solidity,
        compactness=item.compactness, boundary_score=item.score, polygon=points,
    )


def _simplified_polygon(
    contour: IntArray, perimeter: float, point_limit: int
) -> tuple[Point, ...]:
    approximated = cv2.approxPolyDP(
        contour, DEFAULT_EDGE_POLYGON_EPSILON * perimeter, True
    ).reshape(-1, 2)
    if len(approximated) > point_limit:
        indices = np.linspace(0, len(approximated) - 1, point_limit, dtype=np.int32)
        approximated = approximated[indices]
    if len(approximated) < 3:
        x, y, width, height = cv2.boundingRect(contour)
        approximated = np.asarray(
            ((x, y), (x + width - 1, y),
             (x + width - 1, y + height - 1), (x, y + height - 1)),
            dtype=np.int32,
        )[:point_limit]
    return tuple((int(point[0]), int(point[1])) for point in approximated)
