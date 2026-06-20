"""Smoke tests for the ClaimVision project scaffold."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import claimvision

CODE_ROOT = Path(__file__).resolve().parents[1]


def test_package_has_semantic_version() -> None:
    """The package should expose its initial semantic version."""
    assert claimvision.__version__ == "0.1.0"


def test_main_entrypoint_runs() -> None:
    """The scaffold entry point should execute without hidden dependencies."""
    result = subprocess.run(
        [sys.executable, str(CODE_ROOT / "main.py")],
        cwd=CODE_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0
    assert "project scaffold is ready" in result.stdout
