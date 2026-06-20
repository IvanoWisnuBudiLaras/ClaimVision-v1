"""Bounded connected-component selection and contour boundary extraction."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from claimvision.config import (
    DEFAULT_EDGE_BOUNDARY_IOU_THRESHOLD,
    MAX_EDGE_COMPONENT_SCAN,
)
from claimvision.vision.edge_geometry import (
    BoundaryGeometry,
    build_boundary_geometry,
    build_source_boundary,
)
from claimvision.vision.edge_models import BoundaryCandidate

UInt8Image = NDArray[np.uint8]
IntArray = NDArray[np.int32]


def extract_boundary_candidates(
    closed_edges: UInt8Image,
    raw_edges: UInt8Image,
    source_width: int,
    source_height: int,
    min_area_fraction: float,
    max_area_fraction: float,
    boundary_limit: int,
    polygon_point_limit: int,
) -> tuple[BoundaryCandidate, ...]:
    """Return ranked, simplified external boundaries in source coordinates."""
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        closed_edges, connectivity=8, ltype=cv2.CV_32S
    )
    label_map, component_stats = cast(IntArray, labels), cast(IntArray, stats)
    selected = _largest_labels(component_stats, count)
    geometries = tuple(
        geometry
        for label in selected
        if (
            geometry := _component_geometry(
                label_map, component_stats, label, raw_edges,
                min_area_fraction, max_area_fraction, polygon_point_limit,
            )
        ) is not None
    )
    ordered = sorted(
        geometries,
        key=lambda item: (-item.score, -item.area_fraction, item.box),
    )
    selected_geometries = _deduplicate(ordered, boundary_limit)
    return tuple(
        build_source_boundary(
            geometry, rank + 1, source_width, source_height,
            closed_edges.shape[1], closed_edges.shape[0],
        )
        for rank, geometry in enumerate(selected_geometries)
    )


def _largest_labels(stats: IntArray, count: int) -> IntArray:
    if count <= 1:
        return np.empty(0, dtype=np.int32)
    scan_limit = min(count - 1, MAX_EDGE_COMPONENT_SCAN)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if scan_limit == len(areas):
        indices = np.argsort(areas, stable=True)[::-1]
    else:
        split = len(areas) - scan_limit
        indices = np.argpartition(areas, split)[split:]
        indices = indices[np.argsort(areas[indices], stable=True)[::-1]]
    return cast(IntArray, (indices[:scan_limit] + 1).astype(np.int32))


def _component_geometry(
    labels: IntArray,
    stats: IntArray,
    label: np.int32,
    raw_edges: UInt8Image,
    min_fraction: float,
    max_fraction: float,
    point_limit: int,
) -> BoundaryGeometry | None:
    x, y, width, height = _component_box(stats[int(label)])
    roi = labels[y : y + height, x : x + width]
    mask = (roi == label).astype(np.uint8)
    contours, _hierarchy = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    contour[:, 0, 0] += x
    contour[:, 0, 1] += y
    area = float(cv2.contourArea(contour))
    fraction = area / labels.size
    if not min_fraction <= fraction <= max_fraction:
        return None
    return build_boundary_geometry(
        cast(IntArray, contour), raw_edges, fraction, max_fraction, point_limit
    )


def _deduplicate(
    ordered: list[BoundaryGeometry], limit: int
) -> tuple[BoundaryGeometry, ...]:
    selected: list[BoundaryGeometry] = []
    for candidate in ordered:
        if all(
            _box_iou(candidate.box, existing.box)
            < DEFAULT_EDGE_BOUNDARY_IOU_THRESHOLD
            for existing in selected
        ):
            selected.append(candidate)
            if len(selected) == limit:
                break
    return tuple(selected)


def _box_iou(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    overlap_width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_height = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = overlap_width * overlap_height
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def _component_box(stats: IntArray) -> tuple[int, int, int, int]:
    return (
        int(stats[cv2.CC_STAT_LEFT]), int(stats[cv2.CC_STAT_TOP]),
        int(stats[cv2.CC_STAT_WIDTH]), int(stats[cv2.CC_STAT_HEIGHT]),
    )
