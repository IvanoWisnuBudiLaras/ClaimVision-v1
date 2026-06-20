"""Closed vocabularies shared by ClaimVision agent state and output."""

from enum import StrEnum
from types import MappingProxyType
from typing import Final


class ClaimObject(StrEnum):
    """Supported insured object categories."""

    CAR = "car"
    LAPTOP = "laptop"
    PACKAGE = "package"


class ClaimStatus(StrEnum):
    """Allowed autonomous claim decisions."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFORMATION = "not_enough_information"


class IssueType(StrEnum):
    """Allowed visible damage classifications."""

    DENT = "dent"
    SCRATCH = "scratch"
    CRACK = "crack"
    GLASS_SHATTER = "glass_shatter"
    BROKEN_PART = "broken_part"
    MISSING_PART = "missing_part"
    TORN_PACKAGING = "torn_packaging"
    CRUSHED_PACKAGING = "crushed_packaging"
    WATER_DAMAGE = "water_damage"
    STAIN = "stain"
    NONE = "none"
    UNKNOWN = "unknown"


class ObjectPart(StrEnum):
    """Union of all object parts accepted by the evaluation contract."""

    FRONT_BUMPER = "front_bumper"
    REAR_BUMPER = "rear_bumper"
    DOOR = "door"
    HOOD = "hood"
    WINDSHIELD = "windshield"
    SIDE_MIRROR = "side_mirror"
    HEADLIGHT = "headlight"
    TAILLIGHT = "taillight"
    FENDER = "fender"
    QUARTER_PANEL = "quarter_panel"
    BODY = "body"
    SCREEN = "screen"
    KEYBOARD = "keyboard"
    TRACKPAD = "trackpad"
    HINGE = "hinge"
    LID = "lid"
    CORNER = "corner"
    PORT = "port"
    BASE = "base"
    BOX = "box"
    PACKAGE_CORNER = "package_corner"
    PACKAGE_SIDE = "package_side"
    SEAL = "seal"
    LABEL = "label"
    CONTENTS = "contents"
    ITEM = "item"
    UNKNOWN = "unknown"


class Severity(StrEnum):
    """Allowed claim severity levels."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class RiskFlag(StrEnum):
    """Allowed explainable review risks."""

    NONE = "none"
    BLURRY_IMAGE = "blurry_image"
    CROPPED_OR_OBSTRUCTED = "cropped_or_obstructed"
    LOW_LIGHT_OR_GLARE = "low_light_or_glare"
    WRONG_ANGLE = "wrong_angle"
    WRONG_OBJECT = "wrong_object"
    WRONG_OBJECT_PART = "wrong_object_part"
    DAMAGE_NOT_VISIBLE = "damage_not_visible"
    CLAIM_MISMATCH = "claim_mismatch"
    POSSIBLE_MANIPULATION = "possible_manipulation"
    NON_ORIGINAL_IMAGE = "non_original_image"
    TEXT_INSTRUCTION_PRESENT = "text_instruction_present"
    USER_HISTORY_RISK = "user_history_risk"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"


class ProcessingStage(StrEnum):
    """Monotonic high-level claim processing stages."""

    INGESTED = "ingested"
    CONTEXT_LOADED = "context_loaded"
    MEDIA_ANALYZED = "media_analyzed"
    EVIDENCE_CHECKED = "evidence_checked"
    HISTORY_CHECKED = "history_checked"
    CASES_RETRIEVED = "cases_retrieved"
    REASONED = "reasoned"
    REFLECTED = "reflected"
    DECIDED = "decided"
    FAILED = "failed"


class EvidenceStage(StrEnum):
    """Independent operations completed for one submitted media file."""

    DETECTED = "detected"
    VIDEO_SAMPLED = "video_sampled"
    EXIF_ANALYZED = "exif_analyzed"
    COLOR_ANALYZED = "color_analyzed"
    DEPTH_ANALYZED = "depth_analyzed"
    TEXTURE_ANALYZED = "texture_analyzed"
    EDGE_ANALYZED = "edge_analyzed"
    CORRELATED = "correlated"


OBJECT_PARTS_BY_CLAIM: Final = MappingProxyType(
    {
        ClaimObject.CAR: frozenset(
            {
                ObjectPart.FRONT_BUMPER, ObjectPart.REAR_BUMPER, ObjectPart.DOOR,
                ObjectPart.HOOD, ObjectPart.WINDSHIELD, ObjectPart.SIDE_MIRROR,
                ObjectPart.HEADLIGHT, ObjectPart.TAILLIGHT, ObjectPart.FENDER,
                ObjectPart.QUARTER_PANEL, ObjectPart.BODY, ObjectPart.UNKNOWN,
            }
        ),
        ClaimObject.LAPTOP: frozenset(
            {
                ObjectPart.SCREEN, ObjectPart.KEYBOARD, ObjectPart.TRACKPAD,
                ObjectPart.HINGE, ObjectPart.LID, ObjectPart.CORNER,
                ObjectPart.PORT, ObjectPart.BASE, ObjectPart.BODY,
                ObjectPart.UNKNOWN,
            }
        ),
        ClaimObject.PACKAGE: frozenset(
            {
                ObjectPart.BOX, ObjectPart.PACKAGE_CORNER,
                ObjectPart.PACKAGE_SIDE, ObjectPart.SEAL, ObjectPart.LABEL,
                ObjectPart.CONTENTS, ObjectPart.ITEM, ObjectPart.UNKNOWN,
            }
        ),
    }
)


def object_part_matches(claim_object: ClaimObject, part: ObjectPart) -> bool:
    """Return whether an output part belongs to the claimed object category."""
    return part in OBJECT_PARTS_BY_CLAIM[claim_object]
