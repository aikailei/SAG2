"""Figure 3 重跑驱动：统一到 BM25-Wins-at-Scale 口径，逐档「建索引 → BM25 → SAG2 检索 → 问答判分」。

口径（与 Figure 3 一致）：
- 语料：prepare_enterprise_corpus.py 生成的数据集目录（parquet 的 text 列，冻结档位）；
- 切块：两边都是 1,200 个 o200k token、重叠 100（SAG2 用 wang-o200k-1200-100 策略）；
- 检索单位：前 k 个片段、不去重；R@5 = 前 5 个片段覆盖的 gold 文档比例；
- 问答：两边都把前 5 个片段交给 reader（--context chunk --top-k 5），judge 显式 DeepSeek-V4.1-Flash-1017（论文 §4）；
- SAG2 参数沿用 run_enterprise.py 的 PARAMETERS（K=10、H=2、L=20、inline），并发 10。

每一步都能断点续跑：建索引看 summary.json 的 status，检索靠 run_enterprise.py 的逐题 resume，
问答靠 enterprise_combined_judge.py 跳过已有的 qst_*.json。

目录：<root>/<N>/{index,evaluation,evaluation_unlabeled,evaluation_paper_bm25,combined/{sag2_k5,paper_bm25_k5}}

冒烟：--smoke 把根目录换成 <root>-smoke，只跑 --limit 题（默认 20），不跑 unlabeled，
并在检索后打印每次 JEV 请求的平均输入 token（旧切块约 49k；新切块可能到 135k 以上，要确认没超端点上限）。
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
NINE = [1144, 2254, 6980, 21614, 42587, 66932, 131876, 259837, 511959]
POLICY = "wang-o200k-1200-100"
READER = "Qwen3.6-35B-A3B-FP8"  # 2026-12-03 改为 35B，两边同一 reader
JUDGE = "deepseek-v4.1-flash-1017"


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


class Driver:
    def __init__(self, args):
        self.args = args
        self.root = args.root.with_name(args.root.name + "-smoke") if args.smoke else args.root
        self.root.mkdir(parents=True, exist_ok=True)
        self.python = str(args.python)
        self.scripts = ROOT / "experiments" / "enterprise"

    def log(self, line):
        text = f"{now()} {line}"
        print(text, flush=True)
        with (self.root / "driver.log").open("a") as stream:
            stream.write(text + "\n")

    def record(self, row):
        with (self.root / "status.jsonl").open("a") as stream:
            stream.write(json.dumps({"at": now(), **row}) + "\n")

    def run(self, tier, step, command, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        self.log(f"tier {tier} {step}: start")
        with log_path.open("a") as stream:
            stream.write(f"\n=== {now()} {' '.join(map(str, command))}\n")
            stream.flush()
            code = subprocess.run(
                [str(part) for part in command],
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                env={**__import__("os").environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"},
            ).returncode
        seconds = round(time.perf_counter() - started, 1)
        self.log(f"tier {tier} {step}: {'ok' if code == 0 else f'FAILED exit {code}'} ({seconds}s)")
        self.record({"tier": tier, "step": step, "exit": code, "seconds": seconds})
        return code == 0

    # ---- steps ----
    def build(self, tier, tier_dir):
        summary = tier_dir / "index" / "summary.json"
        if summary.is_file() and json.loads(summary.read_text()).get("status") == "complete":
            self.log(f"tier {tier} build: 已完成，跳过")
            return True
        a = self.args
        cache = a.index_cache_dir
        cache.mkdir(parents=True, exist_ok=True)
        return self.run(
            tier,
            "build",
            [
                self.python, self.scripts / "build_enterprise_index.py",
                "--dataset-dir", a.wang_dir,
                "--documents-jsonl", a.wang_dir / "tiers" / str(tier) / "documents.jsonl",
                "--chunk-policy", POLICY,
                "--chunk-chars", 1200,
                "--index-workers", a.index_workers,
                "--index-path", cache / f"enterprise-wang-tier-{tier}.sqlite",
                "--output-dir", tier_dir / "index",
            ],
            tier_dir / "build.log",
        )

    def bm25(self, tier, tier_dir):
        out = tier_dir / "evaluation_paper_bm25"
        if (out / "summary.json").is_file():
            self.log(f"tier {tier} bm25: 已完成，跳过")
            return True
        return self.run(
            tier,
            "bm25",
            [
                self.python, self.scripts / "enterprise_paper_bm25.py",
                "--tier", tier,
                "--corpus-meta", self.args.corpus_meta,
                "--dataset-dir", self.args.dataset_dir,
                "--output-dir", out,
            ],
            tier_dir / "bm25.log",
        )

    def retrieve(self, tier, tier_dir, unlabeled):
        name = "evaluation_unlabeled" if unlabeled else "evaluation"
        out = tier_dir / name
        summary = out / "summary.json"
        if summary.is_file() and json.loads(summary.read_text()).get("phase") == "complete" and not self.args.smoke:
            self.log(f"tier {tier} {name}: 已完成，跳过")
            return True
        a = self.args
        command = [
            self.python, self.scripts / "run_enterprise.py",
            "--tier", tier,
            "--unit", "chunk",
            "--index-summary", tier_dir / "index" / "summary.json",
            "--output-dir", out,
            "--concurrency", a.concurrency,
            "--env-file", a.env_file,
            "--dataset-dir", a.wang_dir,
        ]
        if unlabeled:
            command.append("--unlabeled")
        if a.smoke:
            command += ["--limit", a.limit]
        ok = self.run(tier, name, command, tier_dir / f"{name}.log")
        if ok and summary.is_file():
            data = json.loads(summary.read_text())
            jev = data["jev"]
            if jev["requests"]:
                self.log(
                    f"tier {tier} {name}: {data['completed']}/{data['total']} 题, JEV 请求 {jev['requests']}, "
                    f"平均输入 {jev['input_tokens'] / jev['requests']:,.0f} token/请求, "
                    f"费用 ${data['reported_cost_usd']:.3f}, 实际模型 {data['actual_models']}"
                )
        return ok

    def combined(self, tier, tier_dir, method):
        a = self.args
        name = "sag2_k5" if method == "sag2" else "paper_bm25_k5"
        out = tier_dir / "combined" / name
        command = [
            self.python, self.scripts / "enterprise_combined_judge.py",
            "--tier", tier,
            "--method", method,
            "--top-k", 5,
            "--context", "chunk",
            "--judge-model", JUDGE,
            "--reader-concurrency", a.reader_concurrency,
            "--env-file", a.judge_env_file,
            "--dataset-dir", a.dataset_dir,
            "--retrieval-dir", tier_dir,
            "--manifest-dir", tier_dir,
            "--output-dir", out,
        ]
        if a.smoke:
            command += ["--limit", a.limit]
        ok = self.run(tier, f"combined-{method}", command, tier_dir / f"combined-{method}.log")
        if ok:
            summary = json.loads((out / "summary.json").read_text())
            if summary["reader_model"] != READER or summary["judge_model"] != JUDGE:
                raise SystemExit(
                    f"tier {tier} {method}: reader/judge 是 {summary['reader_model']}/{summary['judge_model']}，"
                    f"应为 {READER}/{JUDGE}；检查 {a.judge_env_file} 的 ANSWER_LLM_* / JUDGE_LLM_*"
                )
            self.log(f"tier {tier} {method}: {summary['overall']}")
        return ok

    def tier(self, tier):
        tier_dir = self.root / str(tier)
        phases = self.args.phases
        if "build" in phases and not self.build(tier, tier_dir):
            return
        if "bm25" in phases and not self.bm25(tier, tier_dir):
            return
        if "retrieve" in phases:
            if not self.retrieve(tier, tier_dir, unlabeled=False):
                return
            if not self.args.smoke and not self.retrieve(tier, tier_dir, unlabeled=True):
                return
        if "combined" in phases:
            for method in ("sag2", "paper_bm25"):
                if not self.combined(tier, tier_dir, method):
                    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wang-dir", type=Path, required=True, help="prepare_enterprise_corpus.py 的 --out-dir")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="原 EnterpriseRAG-Bench（questions、脚手架）")
    parser.add_argument("--corpus-meta", type=Path, required=True, help="enterprise_corpus_meta.parquet")
    parser.add_argument("--root", type=Path, default=ROOT / "output/enterprise-wang/tiers")
    parser.add_argument("--tier", type=int, action="append", default=None, help="只跑这些档（默认九档）")
    parser.add_argument("--phases", default="build,bm25,retrieve,combined", help="逗号分隔，可选 build,bm25,retrieve,combined")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env", help="JEV 的 .env")
    parser.add_argument("--judge-env-file", type=Path, default=None, help="含 ANSWER_LLM_*（Qwen3.6-35B-A3B-FP8）与 JUDGE_LLM_* 的 .env，默认同 --env-file")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--reader-concurrency", type=int, default=10)
    parser.add_argument("--index-workers", type=int, default=8)
    parser.add_argument("--index-cache-dir", type=Path, default=ROOT / ".cache/sag2")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--smoke", action="store_true", help="冒烟：根目录加 -smoke，只跑 --limit 题，不跑 unlabeled")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    args.phases = set(args.phases.split(","))
    unknown = args.phases - {"build", "bm25", "retrieve", "combined"}
    if unknown:
        parser.error(f"未知阶段: {sorted(unknown)}")
    args.judge_env_file = args.judge_env_file or args.env_file
    tiers = args.tier or NINE
    if set(tiers) - set(NINE):
        parser.error(f"不是九档之一: {sorted(set(tiers) - set(NINE))}")
    driver = Driver(args)
    driver.log(f"driver start: tiers {tiers}, phases {sorted(args.phases)}, smoke={args.smoke}, root {driver.root}")
    for tier in sorted(tiers):
        driver.tier(tier)
    driver.log("driver done")


if __name__ == "__main__":
    sys.exit(main())
