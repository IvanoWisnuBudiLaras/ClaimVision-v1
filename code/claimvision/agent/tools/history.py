"""Callable graph tool for immutable claimant-history risk context."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import cast

from pydantic import ValidationError

from claimvision.agent.enums import ProcessingStage, RiskFlag
from claimvision.agent.state import ClaimState
from claimvision.agent.state_models import UserHistory
from claimvision.agent.state_records import StateIssue
from claimvision.agent.tools.csv_loader import parse_nonnegative_int, read_csv_rows
from claimvision.agent.tools.errors import ToolDatasetError

_COLUMNS = (
    "user_id", "past_claim_count", "accept_claim", "manual_review_claim",
    "rejected_claim", "last_90_days_claim_count", "history_flags",
    "history_summary",
)


class HistoryTool:
    """Own a read-only user-history index and emit explainable risk context."""

    __slots__ = ("_histories",)

    def __init__(self, path: Path) -> None:
        """Load and uniquely index validated history rows."""
        histories: dict[str, UserHistory] = {}
        for number, row in read_csv_rows(path, _COLUMNS):
            history = _parse_history(row, number)
            if history.user_id in histories:
                raise ToolDatasetError("User history contains duplicate user IDs")
            histories[history.user_id] = history
        if not histories:
            raise ToolDatasetError("User history is empty")
        self._histories = MappingProxyType(histories)

    def lookup(self, user_id: str) -> UserHistory | None:
        """Return immutable history for one exact claimant ID."""
        return self._histories.get(user_id)

    def __call__(self, state: ClaimState) -> ClaimState:
        """Return history, risks, or a conservative missing-history issue."""
        history = self.lookup(state["claim"].user_id)
        if history is not None:
            return cast(ClaimState, {
                "history": history, "risk_flags": history.history_flags,
            })
        issue = StateIssue(
            code="USER_HISTORY_NOT_FOUND",
            stage=ProcessingStage.HISTORY_CHECKED,
            message="No history row exists for this claimant.",
            retryable=False,
        )
        return cast(ClaimState, {
            "history": None,
            "risk_flags": (RiskFlag.MANUAL_REVIEW_REQUIRED,),
            "issues": (issue,),
        })


def _parse_history(row: dict[str, str], row_number: int) -> UserHistory:
    try:
        return UserHistory(
            user_id=row["user_id"],
            past_claim_count=_count(row, "past_claim_count"),
            accepted_claim_count=_count(row, "accept_claim"),
            manual_review_claim_count=_count(row, "manual_review_claim"),
            rejected_claim_count=_count(row, "rejected_claim"),
            last_90_days_claim_count=_count(row, "last_90_days_claim_count"),
            history_flags=tuple(
                RiskFlag(value) for value in row["history_flags"].split(";")
            ),
            history_summary=row["history_summary"],
        )
    except (KeyError, ValidationError, ValueError) as error:
        raise ToolDatasetError(f"User history row {row_number} is invalid") from error


def _count(row: dict[str, str], field_name: str) -> int:
    return parse_nonnegative_int(row[field_name], field_name)
