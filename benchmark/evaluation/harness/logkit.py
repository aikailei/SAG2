"""Logging: one namespace, a console stream and an append-only file.

The pipeline keeps its state in SQLite and its *narrative* in these logs: the
active configuration first, then each stage's statistics as they are produced,
so a lost terminal never loses the numbers.
"""

from __future__ import annotations

import logging
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

LOGGER_NAME = "harness"
FORMAT = "%(asctime)s  %(levelname)-7s  %(name)-22s  %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"
RULE = "-" * 88


def setup_logging(
    log_file: str | Path,
    *,
    level: str | int = "INFO",
    console: bool = True,
) -> logging.Logger:
    """Configure the ``harness`` logger and return it. Idempotent."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(FORMAT, DATEFMT)
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if console:
        stream_handler = logging.StreamHandler(stream=sys.stderr)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def banner(logger: logging.Logger, title: str, *, char: str = "=") -> None:
    """A section header that stands out in a long log."""
    line = char * 88
    logger.info(line)
    logger.info(title)
    logger.info(line)


def display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def pad(text: str, width: int, *, align: str = "left") -> str:
    filler = " " * max(0, width - display_width(text))
    return text + filler if align == "left" else filler + text


def log_rows(
    logger: logging.Logger,
    rows: Iterable[tuple[str, object]],
    *,
    indent: int = 2,
    label_width: int | None = None,
    level: int = logging.INFO,
) -> None:
    rows = [(label, "" if value is None else str(value)) for label, value in rows]
    if not rows:
        return
    width = label_width or max(display_width(label) for label, _ in rows)
    for label, value in rows:
        logger.log(level, "%s%s   %s", " " * indent, pad(label, width), value)


def log_list(
    logger: logging.Logger,
    title: str,
    items: Sequence[str],
    *,
    indent: int = 2,
    limit: int = 20,
    level: int = logging.INFO,
) -> None:
    logger.log(level, "%s%s (%d)", " " * indent, title, len(items))
    for item in items[:limit]:
        logger.log(level, "%s  - %s", " " * indent, item)
    if len(items) > limit:
        logger.log(level, "%s  ... %d more", " " * indent, len(items) - limit)
