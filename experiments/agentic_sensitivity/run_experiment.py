#!/usr/bin/env python3
"""Run the agentic / IRCoT retrieval-layer sensitivity experiments.

Examples:
    # 只看配置，不跑
    python scripts/agentic_sensitivity/run_experiment.py --dry-run

    # 单数据集冒烟（前 20 题），只跑 BM25 与 SAG2
    python scripts/agentic_sensitivity/run_experiment.py \
        --datasets musique --methods bm25 sag2 --limit 20

    # 全量：5 种检索 × 2 种 agent × 论文档位
    python scripts/agentic_sensitivity/run_experiment.py --datasets musique

    # 建库后只建表
    python scripts/agentic_sensitivity/run_experiment.py --report-only <output_dir>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
ROOT = SCRIPTS_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

from agentic_sensitivity.hyperparams import (  # noqa: E402
    DEFAULT_CELLS,
    SAG2_ROOT,
    cell_list,
    flatten,
    load,
    load_cells,
)
from agentic_sensitivity.report import write_report  # noqa: E402
from agentic_sensitivity.runner import ExperimentRunner  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["musique"])
    parser.add_argument("--methods", nargs="+", help="bm25 bge graphrag linearrag sag2")
    parser.add_argument("--agents", nargs="+", help="agentic ircot")
    parser.add_argument("--presets", nargs="+", help="presets from --cells, default from cells.json")
    parser.add_argument("--cells", type=Path, default=DEFAULT_CELLS)
    parser.add_argument("--hyperparams", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=SAG2_ROOT / "datasets")
    parser.add_argument("--cache-dir", type=Path, default=SAG2_ROOT / ".cache")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--rebuild", action="store_true", help="rebuild selected indexes and measure build time")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument(
        "--rerun-failed",
        action="store_true",
        help="re-execute stored questions whose row has an error or an agent fallback",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-hyperparams", action="store_true")
    parser.add_argument("--report-only", type=Path)
    return parser


def _resolve_output(args) -> Path:
    if args.report_only:
        return args.report_only
    if args.resume:
        return args.resume
    if args.output_dir:
        return args.output_dir
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    return SAG2_ROOT / "output" / "agentic_sensitivity" / stamp


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    hp = load(args.hyperparams)
    if args.print_hyperparams:
        print(json.dumps(flatten(hp.raw), ensure_ascii=False, indent=2))
        return
    cells_config = load_cells(args.cells)
    if args.report_only:
        summary_path = args.report_only / "summary.json"
        if not summary_path.is_file():
            parser.error(f"{summary_path} 不存在")
        result = json.loads(summary_path.read_text(encoding="utf-8"))
        print(json.dumps(write_report(args.report_only, result.get("cells", [])), indent=2))
        return
    cells = cell_list(
        hp,
        cells_config,
        presets=args.presets,
        methods=args.methods,
        agents=args.agents,
    )
    for cell in cells:
        cell["dataset"] = args.datasets[0] if len(args.datasets) == 1 else None
    cells = [
        {**cell, "dataset": dataset}
        for dataset in args.datasets
        for cell in cells
        if cell["dataset"] in (None, dataset)
    ]
    output = _resolve_output(args)
    if args.dry_run:
        print(f"output: {output}")
        print(f"datasets: {args.datasets}")
        for cell in cells:
            print(
                f"  {cell['dataset']}/{cell['agent']}/{cell['method']}: "
                f"return_k={cell['return_k']} rank_k={cell['rank_k']}"
            )
        print(json.dumps(flatten(hp.raw), ensure_ascii=False, indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    concurrency = args.concurrency or int(hp.section("runtime")["concurrency"])
    runner = ExperimentRunner(
        hp,
        cells,
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        output_root=output,
        concurrency=concurrency,
        limit=args.limit,
        offset=args.offset,
        rebuild=args.rebuild,
        build_only=args.build_only,
        rerun_failed=args.rerun_failed,
    )
    result = asyncio.run(runner.run(args.datasets))
    if args.build_only:
        print(f"[build-only] 建库完成：{output}")
        return
    report = write_report(output, result.get("cells", []))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"结果目录：{output}")


if __name__ == "__main__":
    main()
