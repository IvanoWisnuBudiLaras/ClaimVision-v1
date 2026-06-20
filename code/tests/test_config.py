"""Tests for immutable ClaimVision configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from claimvision.config import (
    DEFAULT_BUFFER_LIMIT_BYTES,
    DEFAULT_GEMINI_MODEL,
    PROJECT_ROOT,
    DatasetConfigurationError,
    Settings,
    load_settings,
)


def test_defaults_resolve_repository_dataset() -> None:
    """Default settings should point at the supplied repository dataset."""
    settings = load_settings()
    settings.validate_dataset_files()
    assert settings.gemini_model == DEFAULT_GEMINI_MODEL
    assert settings.max_transient_buffer_bytes == DEFAULT_BUFFER_LIMIT_BYTES
    assert settings.output_file == PROJECT_ROOT / "output.csv"


def test_environment_overrides_and_masks_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Environment values should override defaults without leaking keys."""
    token = "test-only-secret"
    monkeypatch.setenv("GEMINI_API_KEY", token)
    monkeypatch.setenv("GEMINI_REQUESTS_PER_MINUTE", "7")
    settings = load_settings()
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == token
    assert settings.gemini_requests_per_minute == 7
    assert token not in repr(settings)


def test_relative_paths_resolve_from_project_root() -> None:
    """Relative environment paths should not depend on the caller's cwd."""
    settings = Settings(claims_file=Path("dataset/claims.csv"))
    assert settings.claims_file == PROJECT_ROOT / "dataset/claims.csv"


def test_invalid_memory_budget_is_rejected() -> None:
    """A buffer cannot consume the complete process memory allowance."""
    with pytest.raises(ValidationError, match="Transient buffer limit"):
        Settings(
            max_transient_buffer_bytes=DEFAULT_BUFFER_LIMIT_BYTES,
            max_process_rss_bytes=DEFAULT_BUFFER_LIMIT_BYTES,
        )


def test_missing_dataset_raises_typed_error(tmp_path: Path) -> None:
    """Missing inputs should produce a typed and inspectable exception."""
    missing = tmp_path / "missing.csv"
    settings = Settings(claims_file=missing)
    with pytest.raises(DatasetConfigurationError) as raised:
        settings.validate_dataset_files()
    assert raised.value.missing_paths == (missing,)
