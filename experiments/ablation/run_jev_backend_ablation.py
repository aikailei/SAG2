#!/usr/bin/env python3
"""JEV 后端消融（MuSiQue）：jev_only（JEV 单轮大池）与 naive_hops（最朴素两跳 JEV 循环）。

两种变体都只在 MuSiQue 上与 v3 Table 2 的 jev-1.16 批同索引、同判分条件：
- jev_only: BM25 一次取 top ``--candidate-k``（330 / 408 等），JEV 空上下文打一次分，
  按 (-jev_score, -fusion_score, id) 取前 10 篇。无多跳、无词项激活、无词项扩展、无共享上下文。
- naive_hops: 第 0 轮同 SAG2（BM25 前 candidate-k → JEV）；之后每轮把
  「问题词 + 当轮 top-seed-k 种子正文全部去重词」直接 OR 成一条 BM25 查询取新候选，
  JEV 空上下文独立打分，旧候选不重评；不选词、不限 L、不加权、不交错。

用法（在 sag2/ 目录下）：
  .venv/bin/python experiments/ablation/run_jev_backend_ablation.py --variant jev_only \
      --candidate-k 330 --output-dir output/sag2/ablations-20261222-jev-backend/jev_only_b330

  .venv/bin/python experiments/ablation/run_jev_backend_ablation.py --variant naive_hops \
      --candidate-k 100 --seed-k 10 --max-hops 2 \
      --output-dir output/sag2/ablations-20261222-jev-backend/naive_hops_b100
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

import sag2  # noqa: E402
from benchmark_data import DatasetLoader  # noqa: E402
from sag2_common import jev_settings, make_jev_client, RecordingJev  # noqa: E402

DATASETS = ("musique", "2wikimultihopqa", "hotpotqa")
FULL_BM25_MUSIQUE = {"Recall@10": 0.5450}


def index_filename(dataset: str, chunk_policy: str, chunk_chars: int) -> str:
    """one-passage 沿用 run_sag2_benchmark 的命名（musique.one-passage.sqlite）。"""
    if chunk_policy == sag2.ONE_PASSAGE_CHUNK_POLICY:
        return f"{dataset}.{chunk_policy}.sqlite"
    return f"{dataset}.chunk{chunk_chars}.sqlite"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(sag2.compact_json(value), encoding="utf-8")
    temporary.replace(path)


def recall_metrics(gold, docs, k_values):
    gold_set = set(gold)
    return {f"Recall@{k}": len(gold_set & set(docs[:k])) / len(gold_set) for k in k_values}


def all_evidence_metrics(gold, docs, k_values):
    gold_set = set(gold)
    return {f"AllEvidence@{k}": int(gold_set <= set(docs[:k])) for k in k_values}


def unique_documents(candidates, top_k):
    documents = {}
    for candidate in candidates:
        documents.setdefault(candidate["document_id"], candidate)
    return list(documents.values())[:top_k]


def ranked(candidates):
    return sorted(candidates, key=lambda c: (-c["jev_score"], -c["fusion_score"], c["id"]))


def merge_usage(usages):
    return {
        "requests": sum(u["requests"] for u in usages),
        "judgments": sum(u["judgments"] for u in usages),
        "input_tokens": sum(u["input_tokens"] for u in usages),
        "output_tokens": sum(u["output_tokens"] for u in usages),
        "provider_cost_usd": (
            sum(u["provider_cost_usd"] for u in usages)
            if usages and all(u.get("provider_cost_usd") is not None for u in usages)
            else None
        ),
        "batches": [batch for u in usages for batch in u.get("batches", [])],
    }


async def score_round(scorer, args, query, candidates):
    """一次 JEV 打分：空上下文，判分选项固定取自 CLI。"""
    return await scorer.score(
        query,
        candidates,
        [],
        payload_style=args.jev_payload_style,
        criterion=args.jev_criterion,
    )


async def run_jev_only(index, scorer, args, query):
    """消融 A：BM25 一次取 top candidate_k，JEV 空上下文打一次分，终排取前 10。"""
    started = time.perf_counter()
    expression = index.match_query(query)
    hits = index.retrieve(expression, set(), args.candidate_k) if expression else []
    candidates = [{**hit, "hop": 0, "fusion_score": 1 / (61 + i)} for i, hit in enumerate(hits)]
    trace = [
        {
            "stage": "bm25",
            "hop": 0,
            "count": len(candidates),
            "candidate_ids": [c["id"] for c in candidates],
            "expression_sha256": hashlib.sha256(expression.encode()).hexdigest() if expression else None,
        }
    ]
    usages = []
    if candidates:
        scored, usage = await score_round(scorer, args, query, candidates)
        usages.append(usage)
        final = ranked(scored)
        trace.append(
            {
                "stage": "jev",
                "hop": 0,
                "count": len(scored),
                "evidence_ids": [],
                "scores": [{"id": c["id"], "score": c["jev_score"]} for c in final],
                "usage": usage,
            }
        )
    else:
        final = []
    return {
        "candidates": final,
        "baseline": hits,
        "trace": trace,
        "usages": usages,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
    }


async def run_naive_hops(index, scorer, args, query):
    """对照 B：最朴素两跳 JEV 循环（无选词、无加权、无交错、无上下文、不重评）。"""
    started = time.perf_counter()
    seen: set[int] = set()
    pooled: dict[int, dict] = {}
    trace: list[dict] = []
    usages: list[dict] = []
    question_terms = list(dict.fromkeys(sag2.tokenize(query)))
    expression = index.match_query(query)
    seeds: list[dict] = []
    baseline: list[dict] = []
    for hop in range(args.max_hops + 1):
        if hop == 0:
            terms = None
            expr = expression
        else:
            terms = list(
                dict.fromkeys(
                    [
                        *question_terms,
                        *(t for seed in seeds for t in sag2.tokenize(seed["content"])),
                    ]
                )
            )
            if not terms:
                break
            expr = " OR ".join(sag2.quote_term(t) for t in terms)
        hits = index.retrieve(expr, seen, args.candidate_k) if expr else []
        candidates = [{**hit, "hop": hop, "fusion_score": 1 / (61 + i)} for i, hit in enumerate(hits)]
        if hop == 0:
            baseline = candidates
        trace.append(
            {
                "stage": "bm25_naive" if hop else "bm25",
                "hop": hop,
                "count": len(candidates),
                "candidate_ids": [c["id"] for c in candidates],
                "term_count": len(terms) if terms is not None else None,
                "expression_sha256": hashlib.sha256(expr.encode()).hexdigest() if expr else None,
            }
        )
        if not candidates:
            break
        seen.update(c["id"] for c in candidates)
        scored, usage = await score_round(scorer, args, query, candidates)
        usages.append(usage)
        pooled.update({c["id"]: c for c in scored})
        this_round = ranked(scored)
        trace.append(
            {
                "stage": "jev",
                "hop": hop,
                "count": len(scored),
                "evidence_ids": [],
                "scores": [{"id": c["id"], "score": c["jev_score"]} for c in this_round],
                "usage": usage,
            }
        )
        seeds = this_round[: args.seed_k]
    final = ranked(list(pooled.values()))
    return {
        "candidates": final,
        "baseline": baseline,
        "trace": trace,
        "usages": usages,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["jev_only", "naive_hops"], required=True)
    parser.add_argument("--dataset", choices=list(DATASETS), default="musique")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "sag2-ablations")
    parser.add_argument("--chunk-chars", type=int, default=2200)
    parser.add_argument(
        "--chunk-policy",
        choices=["desktop-sentences-v1", sag2.ONE_PASSAGE_CHUNK_POLICY],
        default="desktop-sentences-v1",
    )
    parser.add_argument("--index-workers", type=int, default=8)
    parser.add_argument(
        "--candidate-k",
        type=int,
        required=True,
        help="jev_only: 单轮池深 B′；naive_hops: 每轮候选上限 B",
    )
    parser.add_argument("--seed-k", type=int, default=10, help="naive_hops: 每轮种子数 K")
    parser.add_argument("--max-hops", type=int, default=2, help="naive_hops: 扩展轮数 H")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--k-list", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=10, help="题级 worker 数")
    parser.add_argument("--jev-concurrency", type=int, default=10, help="在飞 JEV 请求上限")
    parser.add_argument(
        "--jev-payload-style", choices=["inline", "stateful"], default="inline"
    )
    parser.add_argument("--jev-criterion", default="necessity")
    parser.add_argument("--jev-question-type", default="noul")
    parser.add_argument("--jev-base-url")
    parser.add_argument("--jev-model")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument(
        "--expect-actual-model",
        default=None,
        help="summary 写出前校验响应 model 字段（如 typesafe/jev-1.16-20261216）",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


async def main_async(args: argparse.Namespace) -> None:
    loader = DatasetLoader(args.dataset, str(args.dataset_dir))
    loader.validate_source_pair()
    corpus = loader.load_corpus()
    records = loader.get_question_records()
    selected = records[args.offset : None if args.limit is None else args.offset + args.limit]
    if not selected:
        raise ValueError("请求的题目范围为空")
    fingerprint = sag2.corpus_fingerprint(args.dataset_dir / f"{args.dataset}_corpus.json")
    index_path = args.cache_dir / index_filename(args.dataset, args.chunk_policy, args.chunk_chars)
    index = sag2.CorpusIndex(
        index_path,
        corpus,
        fingerprint,
        args.chunk_chars,
        index_workers=args.index_workers,
        chunk_policy=args.chunk_policy,
    )
    print(
        f"{args.dataset}: {index.document_count} 篇原文 / {index.total} 个索引块 / {len(selected)} 题",
        flush=True,
    )

    output = args.output_dir
    questions_dir = output / "questions"
    questions_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": args.dataset,
        "variant": args.variant,
        "candidate_k": args.candidate_k,
        "seed_k": args.seed_k if args.variant == "naive_hops" else None,
        "max_hops": args.max_hops if args.variant == "naive_hops" else 0,
        "top_k": args.top_k,
        "k_list": args.k_list,
        "offset": args.offset,
        "limit": args.limit,
        "chunk_chars": args.chunk_chars,
        "chunk_policy": args.chunk_policy,
        "index_path": str(index_path),
        "index_chunks": index.total,
        "corpus_sha256": fingerprint,
        "questions_sha256": sag2.corpus_fingerprint(args.dataset_dir / f"{args.dataset}.json"),
        "sag2_sha256": sha256_of(ROOT / "sag2" / "retrieval" / "sag2.py"),
        "sag2_common_sha256": sha256_of(ROOT / "sag2" / "retrieval" / "sag2_common.py"),
        "script_sha256": sha256_of(Path(__file__).resolve()),
        "jev_payload_style": args.jev_payload_style,
        "jev_criterion": args.jev_criterion,
        "jev_instruction_style": "numbered",
        "jev_question_type": args.jev_question_type,
        "jev_model_requested": args.jev_model,
        "jev_base_url": args.jev_base_url,
        "concurrency": args.concurrency,
        "jev_concurrency": args.jev_concurrency,
        "final_ranking": "(-jev_score,-fusion_score,id); no DPP; unique_documents top_k",
        "score_context": "empty evidence in every round (E=[])",
        "protected_top_f": 0,
        "protected_top_note": "no protected/carried paragraphs; every candidate (incl. hop-0 top-5) is scored only by JEV",
        "reselection": "none",
        "naive_query_rule": "hop>=1: OR(question tokens + all deduplicated seed content tokens); single BM25 query; no weighting/interleaving",
        "naive_seed_rule": "top seed_k of that round's JEV ranking over new candidates",
        "expected_actual_model": args.expect_actual_model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    config_path = output / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        previous.pop("created_at", None)
        current = dict(config)
        current.pop("created_at", None)
        if previous != current:
            raise SystemExit(f"config.json 与本次参数不一致，请换输出目录：{config_path}")
    else:
        write_json(config_path, config)

    completed = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in questions_dir.glob("*.json")
    }
    pending = [
        (args.offset + i, record)
        for i, record in enumerate(selected)
        if f"{args.offset + i:06d}" not in completed
    ]
    print(f"待跑 {len(pending)} 题（已完成 {len(completed)}）", flush=True)

    settings = jev_settings(args.env_file)
    settings["max_concurrency"] = args.jev_concurrency
    if args.jev_base_url:
        settings["base_url"] = args.jev_base_url
    if args.jev_model:
        settings["model"] = args.jev_model

    started = time.perf_counter()
    pending_iter = iter(pending)
    counter = {"done": len(completed)}

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=args.timeout)
    ) as session:
        client = make_jev_client(session, settings, question_type=args.jev_question_type)

        async def worker() -> None:
            while True:
                try:
                    question_index, record = next(pending_iter)
                except StopIteration:
                    return
                scorer = RecordingJev(client)
                if args.variant == "jev_only":
                    result = await run_jev_only(index, scorer, args, record["question"])
                else:
                    result = await run_naive_hops(index, scorer, args, record["question"])
                candidates = result.pop("candidates")
                baseline = result.pop("baseline")
                usages = result.pop("usages")
                usage = merge_usage(usages)
                retrieved = unique_documents(candidates, args.top_k)
                baseline_retrieved = unique_documents(baseline, args.top_k)
                gold = record["gold_docs"]
                docs = [c["full_doc"] for c in retrieved]
                baseline_docs = [c["full_doc"] for c in baseline_retrieved]
                row = {
                    "question_index": question_index,
                    "dataset_sample_id": record["id"],
                    "question": record["question"],
                    "variant": args.variant,
                    "candidate_k": args.candidate_k,
                    "retrieved_docs": docs,
                    "retrieved_source_ids": [c["source_id"] for c in retrieved],
                    "bm25_docs": baseline_docs,
                    "metrics": recall_metrics(gold, docs, args.k_list),
                    "all_evidence_metrics": all_evidence_metrics(gold, docs, args.k_list),
                    "bm25_metrics": recall_metrics(gold, baseline_docs, args.k_list),
                    "trace": result["trace"],
                    "jev_usage": usage,
                    "elapsed_ms": result["elapsed_ms"],
                }
                write_json(questions_dir / f"{question_index:06d}.json", row)
                counter["done"] += 1
                if counter["done"] % 10 == 0 or counter["done"] == len(selected):
                    print(
                        f"{args.variant}: 已完成 {counter['done']}/{len(selected)}，"
                        f"累计 {time.perf_counter() - started:.0f} 秒",
                        flush=True,
                    )

        async with asyncio.TaskGroup() as group:
            for _ in range(args.concurrency):
                group.create_task(worker())

    ordered = [
        json.loads((questions_dir / f"{args.offset + i:06d}.json").read_text(encoding="utf-8"))
        for i in range(len(selected))
    ]
    with (output / "details.jsonl").open("w", encoding="utf-8") as stream:
        for row in ordered:
            stream.write(sag2.compact_json(row) + "\n")
    models = sorted(
        {batch["model"] for row in ordered for batch in row["jev_usage"]["batches"]}
    )
    costs = [row["jev_usage"]["provider_cost_usd"] for row in ordered]
    summary = {
        "dataset": args.dataset,
        "variant": args.variant,
        "status": "completed",
        "question_count": len(ordered),
        "candidate_k": args.candidate_k,
        "seed_k": args.seed_k if args.variant == "naive_hops" else None,
        "max_hops": args.max_hops if args.variant == "naive_hops" else 0,
        "metrics": {
            key: round(sum(row["metrics"][key] for row in ordered) / len(ordered), 4)
            for key in ordered[0]["metrics"]
        },
        "all_evidence_metrics": {
            key: round(sum(row["all_evidence_metrics"][key] for row in ordered) / len(ordered), 4)
            for key in ordered[0]["all_evidence_metrics"]
        },
        "bm25_metrics": {
            key: round(sum(row["bm25_metrics"][key] for row in ordered) / len(ordered), 4)
            for key in ordered[0]["bm25_metrics"]
        },
        "candidate_judgments": sum(row["jev_usage"]["judgments"] for row in ordered),
        "requests": sum(row["jev_usage"]["requests"] for row in ordered),
        "input_tokens": sum(row["jev_usage"]["input_tokens"] for row in ordered),
        "output_tokens": sum(row["jev_usage"]["output_tokens"] for row in ordered),
        "provider_cost_usd": sum(costs) if all(c is not None for c in costs) else None,
        "actual_jev_models": models,
        "mean_query_ms": round(sum(row["elapsed_ms"] for row in ordered) / len(ordered)),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    # 安全门：全部通过才落 summary.json
    if args.expect_actual_model and models != [args.expect_actual_model]:
        raise SystemExit(f"实际 JEV 模型不符：{models} != [{args.expect_actual_model}]")
    if args.variant == "naive_hops":
        cap = len(ordered) * (args.max_hops + 1) * args.candidate_k
        if summary["candidate_judgments"] > cap:
            raise SystemExit(f"judgments {summary['candidate_judgments']} 超过 3×B 上限 {cap}")
    if (
        args.offset == 0
        and args.limit is None
        and args.dataset == "musique"
        and len(ordered) == 1000
    ):
        for key, value in FULL_BM25_MUSIQUE.items():
            got = summary["bm25_metrics"].get(key)
            if got is None or abs(got - value) > 0.0015:
                raise SystemExit(f"BM25 基准复算不符：{key} = {got}，预期 {value}")
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = build_parser().parse_args()
    if args.candidate_k <= 0 or args.seed_k <= 0 or args.concurrency <= 0 or args.jev_concurrency <= 0:
        raise SystemExit("candidate-k / seed-k / concurrency / jev-concurrency 必须为正")
    if args.variant == "naive_hops" and not 1 <= args.max_hops <= 4:
        raise SystemExit("naive_hops 的 max-hops 须在 1..4")
    if args.seed_k > args.candidate_k or args.top_k > args.candidate_k:
        raise SystemExit("seed-k 与 top-k 不能超过 candidate-k")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
