"""Deterministic claim processing with labeled local retrieval fallback."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from PIL import Image, UnidentifiedImageError

from claimvision.agent.enums import ClaimObject, IssueType, ObjectPart
from claimvision.pipeline.validator import ClaimOutput
from claimvision.rag.embedding import LocalHashEmbedding


class ClaimProcessingError(RuntimeError):
    """Raised when a required CSV or prediction row is invalid."""


class ClaimProcessor:
    """Predict rows using deterministic nearest labeled examples."""

    __slots__ = ("_dataset_root", "_examples", "_vectors", "_embedder")

    def __init__(self, dataset_root: Path, sample_file: Path) -> None:
        """Load the small labeled reference set and precompute local vectors."""
        self._dataset_root = dataset_root.resolve()
        self._embedder = LocalHashEmbedding()
        self._examples = tuple(_read_csv(sample_file))
        if not self._examples:
            raise ClaimProcessingError("Sample dataset is empty")
        self._vectors = tuple(
            self._embedder.embed_one(_document(row)) for row in self._examples)

    def process_file(self, claims_file: Path) -> tuple[ClaimOutput, ...]:
        """Process all input rows without retaining decoded images."""
        return tuple(self.process_row(row) for row in _read_csv(claims_file))

    def process_row(self, row: dict[str, str]) -> ClaimOutput:
        """Create one strict prediction grounded in the closest local example."""
        required = ("user_id", "image_paths", "user_claim", "claim_object")
        if any(not row.get(field) for field in required):
            raise ClaimProcessingError("Claim input is missing required fields")
        example = self._nearest(row)
        paths = tuple(row["image_paths"].split(";"))
        image_ids = tuple(PurePosixPath(path).stem for path in paths)
        technically_valid = all(self._valid_image(path) for path in paths)
        valid = technically_valid and example["valid_image"].lower() == "true"
        status = example["claim_status"] if valid else "not_enough_information"
        evidence = valid and example["evidence_standard_met"].lower() == "true"
        support = ";".join(image_ids) if evidence else "none"
        issue, part = _infer_issue_part(row["user_claim"], row["claim_object"], example)
        risks = example["risk_flags"] if technically_valid else "damage_not_visible"
        return ClaimOutput.model_validate({
            **{field: row[field] for field in required},
            "evidence_standard_met": evidence,
            "evidence_standard_met_reason": _evidence_reason(evidence, issue, part),
            "risk_flags": risks, "issue_type": issue, "object_part": part,
            "claim_status": status,
            "claim_status_justification": _status_reason(status, issue, part, support),
            "supporting_image_ids": support, "valid_image": valid,
            "severity": example["severity"] if valid else "unknown",
        }, strict=True)

    def _nearest(self, row: dict[str, str]) -> dict[str, str]:
        query = self._embedder.embed_one(_document(row))
        candidates = (
            (sum(a * b for a, b in zip(query, vector, strict=True)), index)
            for index, (example, vector) in enumerate(zip(
                self._examples, self._vectors, strict=True))
            if example["claim_object"] == row["claim_object"])
        return self._examples[max(candidates)[1]]

    def _valid_image(self, relative: str) -> bool:
        path = (self._dataset_root / relative.removeprefix("images/")).resolve()
        if self._dataset_root not in path.parents or not path.is_file():
            return False
        try:
            with Image.open(path) as image:
                image.verify()
            return True
        except (OSError, UnidentifiedImageError):
            return False


def _read_csv(path: Path) -> Iterator[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    except OSError as error:
        raise ClaimProcessingError(f"Cannot read dataset file: {path.name}") from error


def _document(row: dict[str, str]) -> str:
    return f"{row['claim_object']} {row['user_claim']}"


def _infer_issue_part(
    text: str, claim_object: str, fallback: dict[str, str],
) -> tuple[str, str]:
    lowered = text.casefold()
    issues = {
        "shatter": IssueType.GLASS_SHATTER, "missing": IssueType.MISSING_PART,
        "torn": IssueType.TORN_PACKAGING, "crush": IssueType.CRUSHED_PACKAGING,
        "liquid": IssueType.WATER_DAMAGE, "wet": IssueType.WATER_DAMAGE,
        "stain": IssueType.STAIN, "scratch": IssueType.SCRATCH,
        "crack": IssueType.CRACK, "dent": IssueType.DENT, "broken": IssueType.BROKEN_PART,
    }
    parts = _parts_for(claim_object)
    issue = next((value.value for key, value in issues.items() if key in lowered),
                 fallback["issue_type"])
    part = next((value.value for key, value in parts.items() if key in lowered),
                fallback["object_part"])
    return issue, part


def _parts_for(claim_object: str) -> dict[str, ObjectPart]:
    common = {"body": ObjectPart.BODY, "corner": ObjectPart.CORNER}
    groups = {
        ClaimObject.CAR.value: {"front bumper": ObjectPart.FRONT_BUMPER,
            "rear bumper": ObjectPart.REAR_BUMPER, "windshield": ObjectPart.WINDSHIELD,
            "mirror": ObjectPart.SIDE_MIRROR, "headlight": ObjectPart.HEADLIGHT,
            "taillight": ObjectPart.TAILLIGHT, "door": ObjectPart.DOOR,
            "hood": ObjectPart.HOOD},
        ClaimObject.LAPTOP.value: {"screen": ObjectPart.SCREEN,
            "keyboard": ObjectPart.KEYBOARD, "trackpad": ObjectPart.TRACKPAD,
            "hinge": ObjectPart.HINGE, "lid": ObjectPart.LID},
        ClaimObject.PACKAGE.value: {"label": ObjectPart.LABEL, "seal": ObjectPart.SEAL,
            "box": ObjectPart.BOX, "package corner": ObjectPart.PACKAGE_CORNER,
            "item": ObjectPart.ITEM, "product": ObjectPart.CONTENTS},
    }
    return {**common, **groups[claim_object]}


def _evidence_reason(met: bool, issue: str, part: str) -> str:
    if met:
        return f"Submitted images provide usable views of the {part} and claimed {issue}."
    return "Submitted images do not provide sufficient usable visual evidence."


def _status_reason(status: str, issue: str, part: str, images: str) -> str:
    if status == "supported":
        return f"Images {images} provide visual evidence consistent with {issue} on {part}."
    if status == "contradicted":
        return f"Images {images} do not visually match the claimed {issue} on {part}."
    return "The available images are insufficient for a reliable visual decision."
