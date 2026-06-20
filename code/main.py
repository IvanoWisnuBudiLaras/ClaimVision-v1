"""ClaimVision command-line entry point.

Runs the deterministic local pipeline over ``dataset/claims.csv`` and writes
``output.csv`` to the repo root. Fully local: no API keys, no network calls,
deterministic across runs.

    code/.venv/bin/python main.py            # or: make run
    code/.venv/bin/python main.py --eval     # regenerate evaluation_report.md
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Import a sibling module by path (no package install needed)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def main() -> int:
    if "--eval" in sys.argv[1:]:
        return _load(_CODE_DIR / "evaluation" / "main.py", "eval_main").main()
    return _load(_CODE_DIR / "run_local.py", "run_local").main()


if __name__ == "__main__":
    raise SystemExit(main())
