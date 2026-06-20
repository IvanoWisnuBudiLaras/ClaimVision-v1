"""Strict streaming reader shared by bounded reference-data tools."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

from claimvision.agent.tools.errors import ToolDatasetError
from claimvision.config import DEFAULT_WEB_RESPONSE_LIMIT_BYTES, MAX_TOOL_CSV_ROWS


def read_csv_rows(
    path: Path, expected_columns: tuple[str, ...]
) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield strict UTF-8 CSV rows under file-size and row-count limits."""
    _validate_file(path)
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if tuple(reader.fieldnames or ()) != expected_columns:
                raise ToolDatasetError("Reference CSV columns do not match contract")
            for row_number, raw in enumerate(reader, start=2):
                if row_number > MAX_TOOL_CSV_ROWS + 1:
                    raise ToolDatasetError("Reference CSV exceeds its row limit")
                yield row_number, _normalize_row(raw)
    except ToolDatasetError:
        raise
    except (csv.Error, OSError, UnicodeError) as error:
        raise ToolDatasetError("Reference CSV could not be read safely") from error


def parse_nonnegative_int(raw: str, field_name: str) -> int:
    """Parse one canonical unsigned decimal without permissive coercion."""
    if not raw or not raw.isascii() or not raw.isdecimal():
        raise ToolDatasetError(f"Reference CSV {field_name} is not an integer")
    return int(raw)


def _validate_file(path: Path) -> None:
    try:
        size = path.stat().st_size
    except OSError as error:
        raise ToolDatasetError("Reference CSV is unavailable") from error
    if not path.is_file() or size > DEFAULT_WEB_RESPONSE_LIMIT_BYTES:
        raise ToolDatasetError("Reference CSV violates its file contract")


def _normalize_row(raw: dict[str | None, str | None]) -> dict[str, str]:
    if None in raw or any(value is None or "\x00" in value for value in raw.values()):
        raise ToolDatasetError("Reference CSV contains an invalid row")
    return {
        key: value
        for key, value in raw.items()
        if key is not None and value is not None
    }
