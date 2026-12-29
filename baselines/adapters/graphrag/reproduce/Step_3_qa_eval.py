#!/usr/bin/env python3
"""Step 3 — QA 评估（完整图上下文版）。

复用 SAG2 基准的统一 reader（experiments/agentic_sensitivity/qa_from_search_results.py），
与 agentic_sensitivity 的其它检索层同一口径。
输入：Step_2 产物 graphrag_<ds>_result.json；输出：outputs/<ds>/qa/qa_results.json。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from _common import (
    OUTPUT_ROOT,
    REPOSITORY_ROOT,
    load_env,
    log,
    pin_venv,
)

SAG2_ROOT = REPOSITORY_ROOT
SAG2_PYTHON = SAG2_ROOT / ".venv" / "bin" / "python"


def run_qa(ds, input_file, out_dir, limit):
    """调 SAG2 的统一 reader 给检索结果打分，返回 returncode。"""
    python = os.getenv("SAG2_PYTHON") or str(SAG2_PYTHON)
    if not Path(python).exists():
        raise SystemExit(
            f"sag2 venv not found at {python}; set SAG2_PYTHON or run uv sync in {SAG2_ROOT}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python,
        "-m",
        "agentic_sensitivity.qa_from_search_results",
        "--dataset",
        ds,
        "--dataset-dir",
        str(SAG2_ROOT / "datasets"),
        "--search-results",
        str(input_file),
        "--output",
        str(out_dir / "qa_results.json"),
    ]
    if limit:
        cmd.extend(["--limit", str(limit)])
    return subprocess.call(cmd, cwd=str(SAG2_ROOT / "experiments"), env=os.environ.copy())


def print_summary(out_dir: Path) -> None:
    """打印 EM/F1 摘要。"""
    p = out_dir / "qa_results.json"
    if not p.exists():
        return
    try:
        summary = json.loads(p.read_text(encoding="utf-8")).get("summary", {})
        print(f"  [QA] EM={summary.get('EM')}  F1={summary.get('F1')}")
    except (OSError, ValueError) as e:
        print(f"  [QA] 读取失败: {e!r}")


def main():
    load_env()
    pin_venv()

    ap = argparse.ArgumentParser(description="Step 3: QA 评估（EM/F1）")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题，0=全部")
    args = ap.parse_args()

    ds = args.dataset
    out_dir = OUTPUT_ROOT / ds
    input_file = out_dir / "response" / f"graphrag_{ds}_result.json"
    if not input_file.exists():
        log(f"缺少 {input_file}，请先运行 Step_2_retrieve.py")
        sys.exit(1)

    t0 = time.perf_counter()
    log(f"[qa] {ds} 开始")
    rc = run_qa(ds, input_file, out_dir / "qa", args.limit)
    if rc != 0:
        log(f"QA 失败 rc={rc}")
        sys.exit(rc)
    log(f"[qa] {ds} 完成，用时 {time.perf_counter() - t0:.0f}s")

    print_summary(out_dir / "qa")
    log(f"[qa_eval] {ds}: 完成 → {out_dir / 'qa'}")


if __name__ == "__main__":
    main()
