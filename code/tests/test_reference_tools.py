"""Evidence and history tool loading, selection, and security tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from claimvision.agent import (
    ClaimInput,
    ClaimObject,
    ClaimState,
    RiskFlag,
    create_claim_state,
)
from claimvision.agent.tools import EvidenceTool, HistoryTool, ToolDatasetError
from claimvision.agent.tools.csv_loader import read_csv_rows
from claimvision.config import PROJECT_ROOT


def _state(
    user_id: str = "user_001", kind: ClaimObject = ClaimObject.CAR
) -> ClaimState:
    claim = ClaimInput(
        user_id=user_id,
        image_paths=("images/test/case_001/img_1.jpg",),
        user_claim="The submitted object is damaged.",
        claim_object=kind,
    )
    return create_claim_state(claim)


def test_evidence_tool_selects_general_and_object_rules() -> None:
    """Every selected requirement must be general or target the claim object."""
    tool = EvidenceTool(PROJECT_ROOT / "dataset/evidence_requirements.csv")
    update = tool(_state(kind=ClaimObject.LAPTOP))
    rules = update["requirements"]
    assert rules
    assert any(rule.claim_object == "all" for rule in rules)
    assert any(rule.claim_object is ClaimObject.LAPTOP for rule in rules)
    assert all(rule.claim_object in {"all", ClaimObject.LAPTOP} for rule in rules)


def test_history_tool_returns_exact_immutable_context_and_risks() -> None:
    """Known users should resolve to their validated row and history flags."""
    tool = HistoryTool(PROJECT_ROOT / "dataset/user_history.csv")
    update = tool(_state("user_001"))
    history = update["history"]
    assert history is not None
    assert history.user_id == "user_001"
    assert update["risk_flags"] == history.history_flags == (RiskFlag.NONE,)
    assert tool.lookup("user_001") is history


def test_missing_history_is_conservative_and_explainable() -> None:
    """An absent row must not fabricate zero-risk historical evidence."""
    tool = HistoryTool(PROJECT_ROOT / "dataset/user_history.csv")
    update = tool(_state("missing_user"))
    assert update["history"] is None
    assert update["risk_flags"] == (RiskFlag.MANUAL_REVIEW_REQUIRED,)
    assert update["issues"][0].code == "USER_HISTORY_NOT_FOUND"


def test_wrong_columns_and_duplicate_requirements_are_rejected(
    tmp_path: Path,
) -> None:
    """Reference schemas and primary keys must fail closed."""
    wrong = tmp_path / "wrong.csv"
    wrong.write_text("unexpected\nvalue\n", encoding="utf-8")
    with pytest.raises(ToolDatasetError, match="columns"):
        EvidenceTool(wrong)
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(
        "requirement_id,claim_object,applies_to,minimum_image_evidence\n"
        "REQ_ONE,all,general,Visible object\n"
        "REQ_ONE,car,damage,Visible panel\n",
        encoding="utf-8",
    )
    with pytest.raises(ToolDatasetError, match="duplicated"):
        EvidenceTool(duplicate)


def test_malformed_history_values_are_rejected_without_coercion(
    tmp_path: Path,
) -> None:
    """Negative, padded, or non-decimal counts cannot enter risk context."""
    path = tmp_path / "history.csv"
    path.write_text(
        "user_id,past_claim_count,accept_claim,manual_review_claim,"
        "rejected_claim,last_90_days_claim_count,history_flags,history_summary\n"
        "user_1,-1,0,0,0,0,none,Invalid count\n",
        encoding="utf-8",
    )
    with pytest.raises(ToolDatasetError, match="integer"):
        HistoryTool(path)


def test_csv_reader_rejects_nul_rows_and_oversized_files(tmp_path: Path) -> None:
    """Binary injection and unbounded reference files must fail before indexing."""
    nul = tmp_path / "nul.csv"
    nul.write_bytes(b"a,b\nvalue,evil\x00payload\n")
    with pytest.raises(ToolDatasetError, match="invalid row"):
        tuple(read_csv_rows(nul, ("a", "b")))
    oversized = tmp_path / "oversized.csv"
    with oversized.open("wb") as stream:
        stream.truncate(5 * 1024 * 1024 + 1)
    with pytest.raises(ToolDatasetError, match="file contract"):
        tuple(read_csv_rows(oversized, ("a",)))


def test_reference_tools_validate_all_supplied_rows() -> None:
    """The production tables should load completely under strict contracts."""
    evidence = EvidenceTool(PROJECT_ROOT / "dataset/evidence_requirements.csv")
    history = HistoryTool(PROJECT_ROOT / "dataset/user_history.csv")
    assert sum(len(evidence.select(kind)) for kind in ClaimObject) >= 11
    assert all(history.lookup(f"user_{index:03d}") is not None
               for index in range(1, 48))
