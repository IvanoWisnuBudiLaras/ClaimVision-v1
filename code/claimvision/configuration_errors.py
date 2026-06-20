"""Typed failures for ClaimVision configuration validation."""

from pathlib import Path


class ConfigurationError(RuntimeError):
    """Base exception for invalid runtime configuration."""


class DatasetConfigurationError(ConfigurationError):
    """Raised when one or more required dataset files are unavailable."""

    __slots__ = ("missing_paths",)

    def __init__(self, missing_paths: tuple[Path, ...]) -> None:
        """Store missing paths and create a deterministic error message."""
        self.missing_paths = missing_paths
        joined = ", ".join(str(path) for path in missing_paths)
        super().__init__(f"Required dataset files are missing: {joined}")
