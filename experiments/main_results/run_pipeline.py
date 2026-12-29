#!/usr/bin/env python3
"""Command line for the main_table_baselines pipeline.

The pipeline is :class:`harness.experiment.Experiment`; this file only maps argv
onto it.  ``configs/pipeline.yaml`` is the single control file — copy it, edit
the copy (dataset, baselines, output directory), then point ``--config`` at it::

    cp configs/pipeline.yaml configs/musique.yaml    # then edit the copy
    python run_pipeline.py run      --config configs/musique.yaml
    python run_pipeline.py build    --config configs/musique.yaml
    python run_pipeline.py retrieve --config configs/musique.yaml
    python run_pipeline.py summary  --config configs/musique.yaml
    python run_pipeline.py status   --config configs/musique.yaml
    python run_pipeline.py rerun    --config configs/musique.yaml

Use ``summary --output-dir DIR`` to summarize a K/L/C sensitivity sweep
without opening the default harness experiment. Other invocations default to
the shared control file when ``--config`` is omitted.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import traceback
from pathlib import Path
from typing import Sequence

# Allow invoking the script from any working directory.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

from harness.config import ConfigError  # noqa: E402
from harness.experiment import Experiment  # noqa: E402
from harness.logkit import get_logger  # noqa: E402

COMMANDS = ("run", "build", "retrieve", "summary", "status", "rerun")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="main-table baseline evaluation pipeline (KiRAG, CIRAG, SAG2)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("command", choices=COMMANDS, help="which step to run")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=str, default=None, help="path to the experiment YAML")
    source.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="summary only: aggregate K/L/C runs inside DIR into DIR/summary.csv and JSON",
    )
    parser.add_argument("--datasets", nargs="*", default=None, help="subset of datasets")
    parser.add_argument("--baselines", nargs="*", default=None, help="subset of baselines")
    parser.add_argument("--limit", type=int, default=None, help="cap questions per pair (smoke tests)")
    parser.add_argument("--concurrency", type=int, default=None, help="override run.concurrency")
    parser.add_argument("--force", action="store_true", help="rebuild even when the fingerprint matches")
    parser.add_argument("--include-empty", action="store_true", help="also replay rows with an empty answer")
    parser.add_argument("--only-failed", action="store_true", help="only replay rows currently marked failed")
    parser.add_argument("--qid", nargs="*", default=None, help="explicit question ids for rerun")
    parser.add_argument("--log-level", default="INFO", help="console log level")
    args = parser.parse_args(argv)
    if args.output_dir is not None:
        if args.command != "summary":
            parser.error("--output-dir is only valid for summary")
        if args.datasets is not None or args.baselines is not None:
            parser.error("--datasets and --baselines do not apply to a sensitivity sweep")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output_dir is not None:
        # Avoid constructing Experiment: it would load the default harness config
        # and open a log in a separate experiment's output directory.
        from parameter_sensitivity.summarize import summarize_directory

        try:
            root = args.output_dir.expanduser().resolve()
            rows = summarize_directory(root)
        except (ConfigError, OSError, ValueError, sqlite3.Error) as error:
            print(f"summary error: {error}", file=sys.stderr)
            return 2
        complete = sum(row["status"] == "complete" for row in rows)
        print(f"{complete}/{len(rows)} configurations complete. Summary: {root / 'summary.csv'}")
        return 0

    try:
        experiment = Experiment.from_yaml(
            args.config,
            datasets=args.datasets,
            baselines=args.baselines,
            limit=args.limit,
            concurrency=args.concurrency,
            force=args.force,
            include_empty=args.include_empty,
            only_failed=args.only_failed,
            log_level=args.log_level,
        )
    except ConfigError as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return 2

    log = get_logger("main")
    try:
        if args.command == "run":
            return experiment.run()
        if args.command == "build":
            return experiment.build()
        if args.command == "retrieve":
            return experiment.retrieve()
        if args.command == "summary":
            experiment.summary()
            return 0
        if args.command == "status":
            experiment.status()
            return 0
        if args.command == "rerun":
            return experiment.rerun(qids=args.qid)
    except KeyboardInterrupt:
        log.warning("interrupted; the journal keeps everything recorded so far")
        return 130
    except ConfigError as error:
        log.error("configuration error: %s", error)
        return 2
    except BaseException:  # noqa: BLE001 - a crash must leave a readable trace
        log.error("pipeline failed:\n%s", traceback.format_exc())
        return 1
    finally:
        experiment.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
