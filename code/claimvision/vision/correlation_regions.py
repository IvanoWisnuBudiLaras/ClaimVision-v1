"""Bounded connected-region grouping over a correlated row-major grid."""

from __future__ import annotations

from dataclasses import dataclass

from claimvision.vision.correlation_models import (
    CellReference,
    CorrelatedCell,
    CorrelatedPattern,
    CorrelatedRegion,
    VisionSignal,
)


@dataclass(frozen=True, slots=True)
class RegionDraft:
    """Function-scoped connected cells and their aggregate interpretation."""

    cells: tuple[CorrelatedCell, ...]
    max_score: float
    mean_score: float
    pattern: CorrelatedPattern
    supported_by: tuple[VisionSignal, ...]


def build_correlated_regions(
    cells: tuple[CorrelatedCell, ...],
    rows: int,
    columns: int,
    damage_threshold: float,
    region_limit: int,
) -> tuple[CorrelatedRegion, ...]:
    """Group threshold-crossing eight-neighbor cells into ranked regions."""
    active = {index for index, cell in enumerate(cells)
              if cell.fused_score >= damage_threshold}
    drafts: list[RegionDraft] = []
    while active:
        seed = min(active)
        component = _take_component(seed, active, rows, columns)
        drafts.append(_draft(tuple(cells[index] for index in component)))
    ordered = sorted(
        drafts,
        key=lambda item: (-item.max_score, -item.mean_score, _draft_box(item)[0:2]),
    )[:region_limit]
    return tuple(_region_model(draft, rank + 1) for rank, draft in enumerate(ordered))


def _take_component(
    seed: int, active: set[int], rows: int, columns: int
) -> tuple[int, ...]:
    pending, component = [seed], []
    active.remove(seed)
    while pending:
        index = pending.pop()
        component.append(index)
        row, column = divmod(index, columns)
        for near_row in range(max(0, row - 1), min(rows, row + 2)):
            for near_column in range(max(0, column - 1), min(columns, column + 2)):
                neighbor = near_row * columns + near_column
                if neighbor in active:
                    active.remove(neighbor)
                    pending.append(neighbor)
    return tuple(sorted(component))


def _draft(cells: tuple[CorrelatedCell, ...]) -> RegionDraft:
    scores = tuple(cell.fused_score for cell in cells)
    patterns = {cell.pattern for cell in cells
                if cell.pattern is not CorrelatedPattern.NONE}
    pattern = (
        next(iter(patterns))
        if len(patterns) == 1
        else CorrelatedPattern.MULTIMODAL_ANOMALY
    )
    supported = tuple(
        signal for signal in VisionSignal
        if any(signal in cell.supported_by for cell in cells)
    )
    return RegionDraft(
        cells, max(scores), sum(scores) / len(scores), pattern, supported
    )


def _region_model(draft: RegionDraft, rank: int) -> CorrelatedRegion:
    x0, y0, x1, y1 = _draft_box(draft)
    return CorrelatedRegion(
        rank=rank, x_start=x0, y_start=y0, x_end=x1, y_end=y1,
        max_score=draft.max_score, mean_score=draft.mean_score,
        pattern=draft.pattern, supported_by=draft.supported_by,
        cells=tuple(
            CellReference(row=cell.row, column=cell.column) for cell in draft.cells
        ),
    )


def _draft_box(draft: RegionDraft) -> tuple[int, int, int, int]:
    return (
        min(cell.x_start for cell in draft.cells),
        min(cell.y_start for cell in draft.cells),
        max(cell.x_end for cell in draft.cells),
        max(cell.y_end for cell in draft.cells),
    )
