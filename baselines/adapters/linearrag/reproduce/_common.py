"""Shared helpers for the LinearRAG reproduce steps."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = PROJECT_ROOT.parents[2]
ENV_FILE = BENCHMARK_ROOT / ".env"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if name.startswith("export "):
            name = name[len("export ") :].strip()
        value = value.strip()
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name:
            values[name] = value
    return values


def load_env() -> dict[str, str]:
    values = read_env()
    for name, value in values.items():
        os.environ.setdefault(name, value)
    return values


def pin_venv() -> None:
    """Re-exec under `baselines/adapters/linearrag/.venv` when it exists."""
    if not VENV_PYTHON.exists():
        return
    current = Path(sys.executable).resolve()
    if current == VENV_PYTHON.resolve():
        return
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])


def log(message: str) -> None:
    print(message, flush=True)
