"""Callable graph tool for selecting minimum image-evidence requirements."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

from pydantic import ValidationError

from claimvision.agent.enums import ClaimObject
from claimvision.agent.state import ClaimState
from claimvision.agent.state_models import EvidenceRequirement
from claimvision.agent.tools.csv_loader import read_csv_rows
from claimvision.agent.tools.errors import ToolDatasetError

_COLUMNS = (
    "requirement_id", "claim_object", "applies_to", "minimum_image_evidence",
)


class EvidenceTool:
    """Own an immutable validated requirement table and select relevant rows."""

    __slots__ = ("_requirements",)

    def __init__(self, path: Path) -> None:
        """Load the small requirement table through a bounded streaming reader."""
        requirements = tuple(
            _parse_requirement(row, number)
            for number, row in read_csv_rows(path, _COLUMNS)
        )
        identities = {item.requirement_id for item in requirements}
        if not requirements or len(identities) != len(requirements):
            raise ToolDatasetError("Evidence requirements are empty or duplicated")
        self._requirements = requirements

    def select(self, claim_object: ClaimObject) -> tuple[EvidenceRequirement, ...]:
        """Return general and object-specific requirements in source order."""
        selected = tuple(
            rule for rule in self._requirements
            if rule.claim_object in {"all", claim_object}
        )
        if not selected:
            raise ToolDatasetError("No evidence requirements match the claim object")
        return selected

    def __call__(self, state: ClaimState) -> ClaimState:
        """Return a partial graph update containing applicable requirements."""
        selected = self.select(state["claim"].claim_object)
        return cast(ClaimState, {"requirements": selected})


def _parse_requirement(
    row: dict[str, str], row_number: int
) -> EvidenceRequirement:
    try:
        raw_object = row["claim_object"]
        claim_object: ClaimObject | Literal["all"] = (
            "all" if raw_object == "all" else ClaimObject(raw_object)
        )
        return EvidenceRequirement(
            requirement_id=row["requirement_id"],
            claim_object=claim_object,
            applies_to=row["applies_to"],
            minimum_image_evidence=row["minimum_image_evidence"],
        )
    except (KeyError, ValidationError, ValueError) as error:
        raise ToolDatasetError(
            f"Evidence requirement row {row_number} is invalid"
        ) from error
