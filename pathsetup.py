"""Put the repository's module directories on ``sys.path``.

Modules in this repository are imported by bare name (``import sag2``,
``from harness.config import ...``).  This module adds every directory that holds
them, so an entry point only needs::

    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    import pathsetup  # noqa: F401

The same list is repeated in ``[tool.pytest.ini_options] pythonpath`` for the tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODULE_DIRS = (
    "sag2/retrieval",
    "sag2/indexing",
    "sag2/generation",
    "sag2/utils",
    "benchmark/datasets",
    "benchmark/evaluation",
    "experiments",
    "baselines/adapters",
)

for _relative in reversed(MODULE_DIRS):
    _directory = str(ROOT / _relative)
    if _directory not in sys.path:
        sys.path.insert(0, _directory)
