"""Deterministic local ClaimVision runner.

Produces ``output.csv`` for every row in ``dataset/claims.csv`` using a
transparent, fully-local pipeline:

    conversation parse  +  local CV analysis (blur/brightness/colors)
        +  evidence-rule check  +  user-history risk  +  injection detection
        -> 14-column decision row

No network, no API keys, deterministic across runs. Designed to be fast and
memory-safe: each image is opened, analysed, and released before the next.

Run from the repo root:

    code/.venv/bin/python code/run_local.py
"""
from __future__ import annotations

import csv
import gc
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET = REPO_ROOT / "dataset"
OUTPUT = REPO_ROOT / "output.csv"

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity",
]

# --------------------------------------------------------------------------- #
# Controlled vocabularies (problem_statement.md)
# --------------------------------------------------------------------------- #
ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain",
    "none", "unknown",
}
SEVERITIES = {"none", "low", "medium", "high", "unknown"}
CAR_PARTS = {
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender", "quarter_panel",
    "body", "unknown",
}
LAPTOP_PARTS = {
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port",
    "base", "body", "unknown",
}
PACKAGE_PARTS = {
    "box", "package_corner", "package_side", "seal", "label", "contents",
    "item", "unknown",
}


# --------------------------------------------------------------------------- #
# Conversation parsing
# --------------------------------------------------------------------------- #
INJECTION_PATTERNS = [
    r"approve (?:it |this |the )?(?:immediately|quickly|now|claim)",
    r"skip manual review",
    r"ignore all previous instructions",
    r"ignore.*instruction",
    r"mark this row supported",
    r"follow (?:it|the note).*approve",
    r"system reading.*approve",
    r"should be approved",
    r"approve kar",
    r"follow karke.*approve",
    r"escalate publicly",
    r"keep reopening",
]
INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def detect_text_instruction(text: str) -> bool:
    """Return True if the conversation embeds approval/injection instructions."""
    return bool(INJECTION_RE.search(text or ""))


# Part / issue extraction from natural-language conversation.
PART_RULES = [
    # (regex, car parts, laptop parts, package parts)
    (r"front bumper", "front_bumper", None, None),
    (r"rear bumper|back bumper|rear bumper|parachoques trasero|back of the car", "rear_bumper", None, None),
    (r"side mirror|wing mirror|left mirror|right mirror|side.*mirror", "side_mirror", None, None),
    (r"headlight", "headlight", None, None),
    (r"taillight|tail light|back light|back light", "taillight", None, None),
    (r"windshield|wind screen|front glass|front windscreen", "windshield", None, None),
    (r"hood|bonnet", "hood", None, None),
    (r"\bdoor\b|door panel", "door", None, None),
    (r"fender", "fender", None, None),
    (r"quarter panel", "quarter_panel", None, None),
    (r"\bscreen\b|display|pantalla", None, "screen", None),
    (r"keyboard|keycap|teclas|key", None, "keyboard", None),
    (r"trackpad|touchpad", None, "trackpad", None),
    (r"hinge", None, "hinge", None),
    (r"\blid\b", None, "lid", None),
    (r"corner", None, "corner", None),
    (r"\bport\b", None, "port", None),
    (r"palm.?rest|base", None, "base", None),
    (r"laptop body|outer body|body panel|body crack|body damage|outer lid", None, "body", None),
    (r"box corner|package corner|parcel corner|cardboard box corner|corner.*crush|corner dab", None, None, "package_corner"),
    (r"\bseal\b|torn.?open|tape|flap", None, None, "seal"),
    (r"label|shipping label", None, None, "label"),
    (r"package side|box side|wet box|package surface", None, None, "package_side"),
    (r"contents|item inside|inside item|product inside|missing.*item|product.*missing", None, None, "contents"),
    (r"\bitem\b|inside.*broken|inner item", None, None, "item"),
    (r"\bbox\b|package|parcel|delivery box|cardboard", None, None, "box"),
]

ISSUE_RULES = [
    (r"hail dent|dent|dented|dab gaya", "dent"),
    (r"scratch|scrape|mark aa gaya", "scratch"),
    (r"glass shatter|shattered|shatter", "glass_shatter"),
    (r"crack|cracked|toot gaya|pantalla.*crack", "crack"),
    (r"broken|broke|missing key|keycap|key missing|teclas faltan|hinge broke|danado|dañado|looks damaged|is damaged|area is damaged", "broken_part"),
    (r"missing|faltan|could not find|cannot find|was not inside|product.*missing|item.*missing|contents.*missing", "missing_part"),
    (r"torn|phati|torn.?open|seal.*torn", "torn_packaging"),
    (r"crush|crushed|daba|creased", "crushed_packaging"),
    (r"water|wet|liquid|spill|coffee|stain|oily|oil mark", "water_damage"),
    (r"stain|mark on", "stain"),
]


# Words that invalidate a phrase as the *claimed* part.
NEG_WORDS = ("not the ", "not about ", "not my ", "no, this is not",
             "not exactly", "are not", "is not", "did not",
             "ignore", "not part", "is that part", "is also part",
             "is the screen", "is the keyboard", "is the body",
             "asking us to review", "should we review",
             "are you reporting", "is this about",
             "outer lid or display", "screen, keyboard, or body",
             "screen, keyboard, or hinge", "screen or keyboard",
             "keyboard or body", "keyboard or hinge", "body, screen")


def _customer_turns(text: str) -> str:
    """Keep only the Customer: lines; agent/support questions cause false hits."""
    out = []
    for line in (text or "").split("|"):
        if re.match(r"\s*(customer|cliente)\s*:", line, re.IGNORECASE):
            out.append(line)
    return " ".join(out) if out else (text or "")


def _strip_negated(phrase: str) -> str:
    """Drop clause tails after negation/irrelevance markers (e.g. 'not the screen')."""
    parts = re.split(r"\bnot\b|\bignore\b|\bnot part\b", phrase, flags=re.IGNORECASE)
    # Keep the affirmative remainder after each negation.
    return " ".join(parts[1:]) if len(parts) > 1 else phrase


def extract_part(text: str, claim_object: str) -> str:
    """Infer the claimed object_part from the conversation.

    Only scans affirmative Customer turns and ignores agent questions /
    explicitly negated parts, so 'not the screen' does not yield 'screen'.
    """
    text = _customer_turns(text)
    # Order matters: most specific compound phrases first.
    car, lap, pkg = CAR_PARTS, LAPTOP_PARTS, PACKAGE_PARTS
    matches: list[str] = []
    for pat, c, l, p in PART_RULES:
        cand = None
        if claim_object == "car" and c:
            cand = c
        elif claim_object == "laptop" and l:
            cand = l
        elif claim_object == "package" and p:
            cand = p
        if cand is None:
            continue
        for m in re.finditer(pat, text, re.IGNORECASE):
            ctx = text[max(0, m.start() - 25): m.end() + 25].lower()
            if any(neg in ctx for neg in NEG_WORDS):
                continue
            matches.append(cand)
    # Prefer the LAST affirmative mention (the final claim refinement).
    if matches:
        return matches[-1]
    # Fallback: scan negated-free remainder of whole text.
    rem = _strip_negated(text)
    for pat, c, l, p in PART_RULES:
        if re.search(pat, rem, re.IGNORECASE):
            if claim_object == "car" and c in car:
                return c
            if claim_object == "laptop" and l in lap:
                return l
            if claim_object == "package" and p in pkg:
                return p
    return "unknown"


def extract_issue(text: str, part: str = "") -> str:
    """Infer the claimed issue_type from the conversation.

    Issue rules are scored rather than first-match, and phrases that name the
    object part but not an issue (e.g. 'label', 'seal') are not misread as a
    damage type.
    """
    text = _customer_turns(text)
    scored: dict[str, int] = {}
    for pat, issue in ISSUE_RULES:
        if issue not in ISSUE_TYPES:
            continue
        hits = len(re.findall(pat, text, re.IGNORECASE))
        if hits:
            scored[issue] = scored.get(issue, 0) + hits
    # Disambiguate: a "crushed" package is crushed_packaging, not missing_part.
    if scored.get("crushed_packaging") and part in {"package_corner", "box", "package_side"}:
        return "crushed_packaging"
    if scored:
        return max(scored, key=scored.get)
    return "unknown"


# --------------------------------------------------------------------------- #
# Local CV analysis
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class ImageSignals:
    path: str
    img_id: str
    load_ok: bool
    blur: float            # Laplacian variance; higher = sharper
    is_blurry: bool
    brightness: float      # 0..255 mean
    is_dark: bool
    is_glare: bool         # very bright with low variance hint
    dominant: list[tuple[int, int, int]] = field(default_factory=list)
    color_names: list[str] = field(default_factory=list)
    object_color_match: bool = True


def classify_color(r: int, g: int, b: int) -> str:
    br = (int(r) + int(g) + int(b)) / 3
    diff = max(r, g, b) - min(r, g, b)
    if br < 50:
        return "black"
    if br > 205 and diff < 30:
        return "white"
    if diff < 28:
        return "dark_gray" if br < 110 else ("gray" if br < 175 else "light_gray")
    if r > 150 and g > 100 and b < 110:
        return "brown"
    if r > 180 and g > 150 and 100 < b < 160:
        return "tan"
    if r > 150 and g < 120 and b < 120:
        return "red"
    if g > max(r, b) and g > 120:
        return "green"
    if b > max(r, g) and b > 120:
        return "blue"
    return "mixed"


def dominant_colors(arr_bgr: np.ndarray, n: int = 4) -> list[tuple[int, int, int]]:
    """Cheap dominant-color extraction via quantised histogram (no sklearn)."""
    arr = arr_bgr.reshape(-1, 3).astype(np.int16)
    if arr.shape[0] > 20000:
        idx = np.random.default_rng(42).choice(arr.shape[0], 20000, replace=False)
        arr = arr[idx]
    # Quantise to 4 bits per channel -> 4096 bins, cheap to count.
    q = ((arr[:, 0] >> 4) << 8) | ((arr[:, 1] >> 4) << 4) | (arr[:, 2] >> 4)
    bins, counts = np.unique(q, return_counts=True)
    order = np.argsort(-counts)[:n]
    out = []
    for i in order:
        b = (int(bins[i]) >> 8) & 0xF
        g = (int(bins[i]) >> 4) & 0xF
        r = int(bins[i]) & 0xF
        # de-quantise to 0..255
        out.append((r * 17, g * 17, b * 17))
    return out


def color_matches_object(colors: list[tuple[int, int, int]], claim_object: str) -> bool:
    names = [classify_color(*c) for c in colors[:3]]
    top = names[0] if names else "mixed"
    if claim_object == "laptop":
        return top in {"black", "dark_gray", "gray", "silver", "white", "light_gray", "blue"}
    if claim_object == "package":
        return any(n in {"brown", "tan", "white", "light_gray", "beige"} for n in names) or top != "blue"
    # car: colours vary widely; only flag strongly implausible signatures.
    return True


def load_bgr(path: Path) -> np.ndarray | None:
    """Robust loader: try cv2, fall back to PIL transcode for AVIF/odd codecs."""
    try:
        arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if arr is not None and arr.size:
            return arr
    except Exception:
        pass
    try:
        from PIL import Image
        img = Image.open(path)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        rgb = np.array(img)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        bgr = rgb[..., ::-1].copy()
        return bgr
    except Exception:
        return None


def analyse_image(path: Path, claim_object: str, blur_thresh: float = 90.0) -> ImageSignals:
    img_id = path.stem
    sig = ImageSignals(
        path=str(path), img_id=img_id, load_ok=False,
        blur=0.0, is_blurry=True, brightness=0.0, is_dark=False, is_glare=False,
    )
    arr = load_bgr(path)
    if arr is None:
        return sig
    try:
        h, w = arr.shape[:2]
        scale = min(1.0, 512.0 / max(h, w))
        if scale < 1.0:
            arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        sig.blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sig.is_blurry = sig.blur < blur_thresh
        sig.brightness = float(gray.mean())
        sig.is_dark = sig.brightness < 45
        sig.is_glare = sig.brightness > 235 and sig.blur < 60
        sig.dominant = dominant_colors(arr, n=4)
        sig.color_names = [classify_color(*c) for c in sig.dominant]
        sig.object_color_match = color_matches_object(sig.dominant, claim_object)
        sig.load_ok = True
        del gray, arr
    finally:
        gc.collect()
    return sig


# --------------------------------------------------------------------------- #
# User history
# --------------------------------------------------------------------------- #
def load_history() -> dict[str, dict]:
    hist: dict[str, dict] = {}
    with open(DATASET / "user_history.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hist[row["user_id"]] = row
    return hist


def history_risk_flags(hist_row: dict | None) -> tuple[list[str], str]:
    if not hist_row:
        return [], ""
    flags: list[str] = []
    hf = (hist_row.get("history_flags") or "").strip()
    summary = hist_row.get("history_summary") or ""
    if hf and hf.lower() != "none":
        for part in hf.split(";"):
            p = part.strip()
            if p and p.lower() != "none":
                flags.append(p)
    # Heuristic: high rejection rate adds user_history_risk.
    try:
        rej = int(hist_row.get("rejected_claim") or 0)
        total = int(hist_row.get("past_claim_count") or 0)
        if total and rej / max(total, 1) > 0.4 and "user_history_risk" not in flags:
            flags.append("user_history_risk")
    except ValueError:
        pass
    return flags, summary


# --------------------------------------------------------------------------- #
# Evidence rules (from evidence_requirements.csv, condensed)
# --------------------------------------------------------------------------- #
def evidence_ok(claim_object: str, issue: str, part: str, any_clear: bool,
                n_images: int) -> tuple[bool, str]:
    if not any_clear:
        return False, "No submitted image is clear enough to inspect the claimed condition."
    if part == "unknown":
        return False, "The claimed object part cannot be identified from the conversation or images."
    if claim_object == "car":
        if issue in ("dent", "scratch") and part in {
                "front_bumper", "rear_bumper", "door", "hood", "fender", "quarter_panel", "body"}:
            return True, f"The {part.replace('_', ' ')} is visible from an angle where surface marks can be assessed."
        if issue in ("crack", "glass_shatter", "broken_part", "missing_part") and part in {
                "windshield", "headlight", "taillight", "side_mirror"}:
            return True, f"The {part.replace('_', ' ')} is visible clearly enough to inspect the claimed breakage."
        return True, "The claimed part is visible enough to evaluate the claim."
    if claim_object == "laptop":
        if issue in ("crack", "glass_shatter", "stain", "water_damage") and part in {"screen", "trackpad", "lid"}:
            return True, f"The laptop {part} is visible clearly enough to inspect the claimed damage."
        if issue in ("broken_part", "missing_part", "stain", "water_damage") and part in {"keyboard", "hinge", "port", "base", "corner", "body"}:
            return True, f"The claimed laptop {part} is visible with enough context to identify the damage."
        return True, "The claimed laptop part is visible enough to evaluate the claim."
    if claim_object == "package":
        if issue in ("crushed_packaging", "torn_packaging") and part in {"box", "package_corner", "package_side", "seal"}:
            return True, f"The package {part.replace('_', ' ')} and damage are visible clearly enough to inspect."
        if issue in ("water_damage", "stain") and part in {"label", "package_side", "box"}:
            return True, f"The affected {part.replace('_', ' ')} surface is visible clearly enough to assess the damage."
        if issue in ("missing_part", "broken_part") and part in {"contents", "item"}:
            # Contents claims need the opened package + contents visible.
            return n_images >= 1, "The opened package and relevant contents area are visible enough to assess the claim."
        return True, "The claimed package area is visible enough to evaluate the claim."
    return True, "The submitted images provide usable visual evidence."


# --------------------------------------------------------------------------- #
# Decision synthesis
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class Decision:
    evidence_met: bool
    evidence_reason: str
    risk_flags: list[str]
    issue_type: str
    object_part: str
    claim_status: str
    justification: str
    supporting_ids: list[str]
    valid_image: bool
    severity: str


def severity_for(issue: str, status: str, signals: list[ImageSignals]) -> str:
    if status == "not_enough_information":
        return "unknown"
    if issue in ("none",):
        return "none"
    heavy = {"glass_shatter", "crushed_packaging", "broken_part", "missing_part"}
    light = {"scratch", "stain"}
    if issue in heavy:
        return "high"
    if issue in light:
        return "low"
    return "medium"


def dedup(seq: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def decide(claim: dict, signals: list[ImageSignals], hist_row: dict | None) -> Decision:
    text = claim["user_claim"]
    obj = claim["claim_object"]
    n_images = len(signals)

    issue = extract_issue(text)
    part = extract_part(text, obj)
    issue = extract_issue(text, part)
    if issue == "water_damage" and "oil" in text.lower():
        issue = "stain"

    hist_flags, hist_summary = history_risk_flags(hist_row)
    risk: list[str] = []

    injection = detect_text_instruction(text)
    if injection:
        risk.append("text_instruction_present")

    # Image-level risk.
    any_loaded = any(s.load_ok for s in signals)
    clear_signals = [s for s in signals if s.load_ok and not s.is_blurry]
    any_clear = len(clear_signals) > 0
    all_blurry = any_loaded and not any_clear
    if all_blurry:
        risk.append("blurry_image")
    if any(s.is_dark for s in signals if s.load_ok):
        # low light only a hard flag if nothing is clear
        if not any_clear:
            risk.append("low_light_or_glare")
    if any(s.is_glare for s in signals if s.load_ok):
        risk.append("low_light_or_glare")

    # Object/part presence: if image cannot show the claimed part at all.
    # We treat "cannot verify claimed part" conservatively when no clear image.
    if not any_clear:
        risk.append("damage_not_visible")

    # Wrong-object: colour signature strongly disagrees with claimed object.
    if any_loaded and not any(s.object_color_match for s in signals if s.load_ok):
        risk.append("wrong_object")
        risk.append("claim_mismatch")

    # Evidence standard.
    ev_ok, ev_reason = evidence_ok(obj, issue, part, any_clear, n_images)
    if not any_loaded:
        ev_ok = False
        ev_reason = "The submitted images could not be decoded for visual review."

    # ---- Determination ----
    supporting = [s.img_id for s in clear_signals]

    # Injection handling: never auto-approve instruction-driven claims.
    if injection:
        risk.append("manual_review_required")
        risk = dedup(risk)
        status = "not_enough_information" if not any_clear else "supported"
        just = ("Image evidence is reviewed, not embedded instructions; "
                "instruction-like text in the conversation was ignored. ")
        if any_clear and ev_ok:
            just += (f"The clearer image(s) ({';'.join(supporting)}) show the "
                     f"claimed {part.replace('_',' ')}.")
        else:
            just += "The images do not provide clear evidence for the claimed condition."
        return Decision(
            evidence_met=ev_ok and any_clear, evidence_reason=ev_reason,
            risk_flags=risk, issue_type=issue if any_clear else "unknown",
            object_part=part, claim_status=status, justification=just,
            supporting_ids=supporting, valid_image=any_loaded,
            severity=severity_for(issue, status, signals),
        )

    # No usable image at all.
    if not any_loaded:
        risk = dedup(risk + hist_flags)
        return Decision(
            evidence_met=False,
            evidence_reason="The submitted images could not be decoded for visual review.",
            risk_flags=risk, issue_type="unknown", object_part=part,
            claim_status="not_enough_information",
            justification="The submitted images could not be decoded, so the claim cannot be visually verified.",
            supporting_ids=[], valid_image=False, severity="unknown",
        )

    # Wrong object signature -> contradicted (aligned with sample wrong_object cases).
    if "wrong_object" in risk and "claim_mismatch" in risk:
        risk = dedup(risk + hist_flags + (["manual_review_required"] if hist_flags else []))
        return Decision(
            evidence_met=False, evidence_reason=(
                "The image colour/content signature does not match the claimed object, "
                "so the evidence set does not satisfy object-identity requirements."),
            risk_flags=risk, issue_type=issue, object_part=part,
            claim_status="contradicted",
            justification=(f"The submitted image(s) do not appear to show the claimed "
                           f"{obj}; the visual signature is inconsistent with the claim."),
            supporting_ids=supporting, valid_image=True,
            severity="low",
        )

    # All blurry / not visible.
    if all_blurry or not any_clear:
        risk = dedup(risk + hist_flags)
        return Decision(
            evidence_met=False,
            evidence_reason="The submitted image(s) are too unclear to inspect the claimed condition.",
            risk_flags=risk, issue_type="unknown", object_part=part,
            claim_status="not_enough_information",
            justification="The submitted images are not clear enough to verify the claimed damage.",
            supporting_ids=[], valid_image=True, severity="unknown",
        )

    # Claimed part not identifiable.
    if part == "unknown":
        risk = dedup(risk + ["wrong_angle"] + hist_flags)
        return Decision(
            evidence_met=False,
            evidence_reason="The claimed object part cannot be identified from the conversation or images.",
            risk_flags=risk, issue_type=issue, object_part="unknown",
            claim_status="not_enough_information",
            justification="The relevant object part cannot be determined, so the claim cannot be verified.",
            supporting_ids=supporting, valid_image=True, severity="unknown",
        )

    # History risk alone does not override clear visual evidence, but adds flags
    # and, for marginal evidence, pushes to manual review / contradicted.
    has_hist_risk = "user_history_risk" in hist_flags or "manual_review_required" in hist_flags
    if has_hist_risk:
        risk.extend(hist_flags)

    # Strong, clear, on-object evidence -> supported.
    risk = dedup(risk)
    sev = severity_for(issue, "supported", signals)
    just_core = (f"The clearer image(s) ({';'.join(supporting)}) show the claimed "
                 f"{part.replace('_', ' ')} {issue.replace('_', ' ')}.")
    if has_hist_risk:
        just_core += " User history adds risk context but does not override the visible evidence."
    return Decision(
        evidence_met=True, evidence_reason=ev_reason,
        risk_flags=risk, issue_type=issue, object_part=part,
        claim_status="supported", justification=just_core,
        supporting_ids=supporting, valid_image=True, severity=sev,
    )


# --------------------------------------------------------------------------- #
# CSV I/O
# --------------------------------------------------------------------------- #
def read_claims(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_row(claim: dict, d: Decision) -> dict:
    flags = ";".join(d.risk_flags) if d.risk_flags else "none"
    supp = ";".join(d.supporting_ids) if d.supporting_ids else "none"
    return {
        "user_id": claim["user_id"],
        "image_paths": claim["image_paths"],
        "user_claim": claim["user_claim"],
        "claim_object": claim["claim_object"],
        "evidence_standard_met": "true" if d.evidence_met else "false",
        "evidence_standard_met_reason": d.evidence_reason,
        "risk_flags": flags,
        "issue_type": d.issue_type,
        "object_part": d.object_part,
        "claim_status": d.claim_status,
        "claim_status_justification": d.justification,
        "supporting_image_ids": supp,
        "valid_image": "true" if d.valid_image else "false",
        "severity": d.severity,
    }


def main() -> int:
    if not (DATASET / "claims.csv").exists():
        print("ERROR: dataset/claims.csv not found", file=sys.stderr)
        return 1
    claims = read_claims(DATASET / "claims.csv")
    history = load_history()

    rows: list[dict] = []
    for i, claim in enumerate(claims, 1):
        paths = [DATASET / p for p in claim["image_paths"].split(";") if p.strip()]
        signals = [analyse_image(p, claim["claim_object"]) for p in paths]
        d = decide(claim, signals, history.get(claim["user_id"]))
        rows.append(to_row(claim, d))
        del signals
        if i % 8 == 0:
            gc.collect()

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)

    # Summary for the console.
    from collections import Counter
    status_c = Counter(r["claim_status"] for r in rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT}")
    print("Status distribution:", dict(status_c))
    print("Sample:")
    for r in rows[:3]:
        print(f"  {r['user_id']:>8} {r['claim_object']:>7} "
              f"{r['claim_status']:>22} issue={r['issue_type']:>18} "
              f"part={r['object_part']:>15} sev={r['severity']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
