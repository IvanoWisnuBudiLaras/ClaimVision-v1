"""Atomic bounded JSON checkpoints for crash recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from claimvision.pipeline.validator import ClaimOutput

_ROWS = TypeAdapter(tuple[ClaimOutput, ...])


class CheckpointError(RuntimeError):
    """Raised when checkpoint state is malformed or cannot be persisted."""


class CheckpointStore:
    """Own one checkpoint path with atomic save/load semantics."""

    __slots__ = ("_path",)

    def __init__(self, path: Path) -> None:
        """Resolve the checkpoint path without creating it eagerly."""
        self._path = path.resolve()

    def load(self) -> tuple[ClaimOutput, ...]:
        """Load validated rows or return an empty state when absent."""
        if not self._path.exists():
            return ()
        try:
            if self._path.stat().st_size > 10 * 1024 * 1024:
                raise CheckpointError("Checkpoint exceeds 10 MiB")
            with self._path.open("r", encoding="utf-8") as stream:
                value: Any = json.load(stream)
            return _ROWS.validate_python(value, strict=True)
        except (OSError, json.JSONDecodeError, ValidationError) as error:
            raise CheckpointError("Checkpoint is unreadable or invalid") from error

    def save(self, rows: tuple[ClaimOutput, ...]) -> None:
        """Durably replace checkpoint content after each completed claim."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                json.dump([row.model_dump(mode="json") for row in rows], stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self._path)
        except OSError as error:
            raise CheckpointError("Checkpoint could not be persisted") from error
        finally:
            temporary.unlink(missing_ok=True)

    def clear(self) -> None:
        """Remove a successful run checkpoint."""
        self._path.unlink(missing_ok=True)
