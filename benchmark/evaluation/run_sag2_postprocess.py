#!/usr/bin/env python3
"""Run the downstream Reader, QA metrics and paired statistics.

This script deliberately consumes a completed ``run_sag2_benchmark.py`` suite and
does not import or call ``search_sag2``.  The SAG2/JEV retrieval decision path is
therefore unchanged; this is only the answer/evaluation hand-off:

    details.jsonl -> Reader answers -> EM/F1 -> paired bootstrap/Holm

The Reader defaults come from the existing ``.env`` role settings:
``SEARCH_LLM_*`` (then ``READER_*`` and ``OPENAI_*``).  Successful identical
Reader requests are journaled and reused on reruns.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import aiohttp
import tiktoken
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

from benchmark_data import DatasetLoader
from chat_client import ChatClient, LLMMessage, LLMRole
from model_api import RequestJournal
from sag2 import compact_json


DATASETS = ("musique", "2wikimultihopqa", "hotpotqa", "narrativeqa")
METHOD_FIELDS = {"sag2": "retrieved_docs", "bm25": "bm25_docs"}
DEFAULT_METHODS = ("sag2", "bm25")
DEFAULT_BOOTSTRAP_REPLICATES = 10_000
DEFAULT_BOOTSTRAP_SEED = 2_026_11_25
DEFAULT_CONTEXT_TOKENS = 4_096
DEFAULT_READER_MAX_TOKENS = 4_096
READER_SYSTEM_PROMPT = (
    "You are a retrieval-based question answering assistant. Answer the QUESTION "
    "using only the EVIDENCE. Do not use outside knowledge or invent facts. "
    "Return a concise answer, not an explanation. If the evidence does not answer "
    "the question, return an empty answer."
)


def normalize_answer(text: str) -> str:
    """The SQuAD/Hotpot normalization used by the three QA benchmarks."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _tokens(text: str) -> list[str]:
    return normalize_answer(text).split()


def exact_match(golds: Iterable[str], prediction: str) -> float:
    pred = normalize_answer(prediction)
    return float(any(normalize_answer(gold) == pred for gold in golds))


def token_f1(gold: str, prediction: str, *, yes_no_strict: bool = False) -> float:
    gold_norm, pred_norm = normalize_answer(gold), normalize_answer(prediction)
    if yes_no_strict and (
        gold_norm in {"yes", "no"} or pred_norm in {"yes", "no"}
    ):
        return float(gold_norm == pred_norm)
    gold_tokens, pred_tokens = gold_norm.split(), pred_norm.split()
    if not gold_tokens or not pred_tokens:
        return float(gold_norm == pred_norm)
    common = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
    if not common:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def answer_metrics(dataset: str, golds: list[str], prediction: str) -> dict[str, float]:
    """Score one answer; 2Wiki/Hotpot preserve the official yes/no rule."""
    yes_no_strict = dataset in {"2wikimultihopqa", "hotpotqa"}
    return {
        "exact_match": exact_match(golds, prediction),
        "f1": max(
            (token_f1(gold, prediction, yes_no_strict=yes_no_strict) for gold in golds),
            default=0.0,
        ),
    }


def load_details(dataset_dir: Path, suite: Path, dataset: str) -> list[dict[str, Any]]:
    path = suite / dataset / "details.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 SAG2 结果：{path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"SAG2 结果为空：{path}")
    loader = DatasetLoader(dataset, dataset_dir)
    loader.validate_source_pair()
    records = {record["id"]: record for record in loader.get_question_records()}
    missing = [row.get("dataset_sample_id") for row in rows if row.get("dataset_sample_id") not in records]
    if missing:
        raise ValueError(f"{dataset}: details 中有 {len(missing)} 个题目 ID 不在数据集里；首个 {missing[0]}")
    return rows


def _split_document(document: str) -> tuple[str, str]:
    title, separator, content = document.partition("\n")
    return title, content if separator else document


def build_evidence(documents: list[str], top_k: int, token_budget: int, encoding) -> str:
    """Deduplicate the first top-k passages and cap evidence tokens only."""
    unique: list[str] = []
    seen: set[str] = set()
    for document in documents:
        if document in seen:
            continue
        seen.add(document)
        unique.append(document)
        if len(unique) == top_k:
            break
    pieces: list[str] = []
    used = 0
    for document in unique:
        title, content = _split_document(document)
        piece = f"Wikipedia Title: {title}\n{content}"
        ids = encoding.encode(piece, disallowed_special=())
        remaining = token_budget - used
        if remaining <= 0:
            break
        if len(ids) > remaining:
            piece = encoding.decode(ids[:remaining])
        pieces.append(piece)
        used += min(len(ids), remaining)
        if len(ids) > remaining:
            break
    return "\n\n".join(pieces)


def reader_prompt(question: str, evidence: str) -> list[LLMMessage]:
    return [
        LLMMessage(role=LLMRole.SYSTEM, content=READER_SYSTEM_PROMPT),
        LLMMessage(
            role=LLMRole.USER,
            content=f"QUESTION:\n{question}\n\nEVIDENCE:\n{evidence}\n\nAnswer:",
        ),
    ]


def extract_reader_answer(text: str) -> str:
    """Use the last Answer: marker, matching the agreed Reader protocol."""
    pieces = re.split(r"answer\s*:", text, flags=re.IGNORECASE)
    answer = pieces[-1].strip() if len(pieces) > 1 else text.strip()
    answer = re.sub(r"^```(?:text|json)?\s*|\s*```$", "", answer, flags=re.IGNORECASE).strip()
    return answer


def _env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


def reader_settings(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.reader_base_url or _env_first(
        "SEARCH_LLM_BASE_URL", "READER_BASE_URL", "OPENAI_BASE_URL"
    )
    model = args.reader_model or _env_first(
        "SEARCH_LLM_MODEL", "READER_MODEL", "OPENAI_MODEL"
    )
    api_key = _env_first("SEARCH_LLM_API_KEY", "READER_API_KEY", "OPENAI_API_KEY", default="")
    if not base_url or not model:
        raise ValueError(
            "请设置 SEARCH_LLM_BASE_URL/SEARCH_LLM_MODEL（或 READER_*/OPENAI_*）"
        )
    extra_body = _env_first("SEARCH_LLM_EXTRA_BODY", "READER_EXTRA_BODY", "OPENAI_EXTRA_BODY", default="")
    extra: dict[str, Any] = {}
    if extra_body:
        try:
            extra = json.loads(extra_body)
        except json.JSONDecodeError as error:
            raise ValueError("SEARCH_LLM_EXTRA_BODY 必须是 JSON 对象") from error
        if not isinstance(extra, dict):
            raise ValueError("SEARCH_LLM_EXTRA_BODY 必须是 JSON 对象")
    return {
        "base_url": base_url,
        "model": model,
        "api_key": api_key,
        "concurrency": args.reader_concurrency or int(_env_first("SEARCH_LLM_CONCURRENCY", "READER_LLM_MAX_ASYNC", default="10")),
        "timeout": args.reader_timeout or float(_env_first("SEARCH_LLM_TIMEOUT", "READER_LLM_TIMEOUT", default="300")),
        "max_tokens": args.reader_max_tokens or int(_env_first("SEARCH_LLM_MAX_TOKENS", "READER_LLM_MAX_TOKENS", default=str(DEFAULT_READER_MAX_TOKENS))),
        "extra": extra,
    }


def _stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256((str(seed) + "\0" + "\0".join(parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired_bootstrap(values_a: list[float], values_b: list[float], *, seed: int, replicates: int, confidence: float) -> dict[str, float]:
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("paired bootstrap requires equally sized, non-empty samples")
    differences = [a - b for a, b in zip(values_a, values_b)]
    observed = sum(differences) / len(differences)
    rng = random.Random(seed)
    boot = [
        sum(differences[rng.randrange(len(differences))] for _ in differences) / len(differences)
        for _ in range(replicates)
    ]
    sign_flips = [
        sum(d * (1 if rng.getrandbits(1) else -1) for d in differences) / len(differences)
        for _ in range(replicates)
    ]
    tail = sum(abs(value) >= abs(observed) for value in sign_flips)
    alpha = 1 - confidence
    return {
        "n": len(differences),
        "observed_delta": observed,
        "ci_low": percentile(boot, alpha / 2),
        "ci_high": percentile(boot, 1 - alpha / 2),
        "p_value": (tail + 1) / (replicates + 1),
        "replicates": replicates,
        "seed": seed,
        "confidence": confidence,
    }


def holm_adjust(comparisons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(comparisons, key=lambda row: (row["p_value"], row["comparison_id"]))
    total = len(ordered)
    running = 0.0
    adjusted: dict[str, float] = {}
    for index, row in enumerate(ordered):
        running = max(running, min(1.0, (total - index) * row["p_value"]))
        adjusted[row["comparison_id"]] = running
    return [
        {**row, "holm_adjusted_p_value": adjusted[row["comparison_id"]]}
        for row in comparisons
    ]


def _retrieval_values(row: dict[str, Any], metric: str) -> float | None:
    for field in ("metrics", "bm25_metrics"):
        if metric in row.get(field, {}):
            return float(row[field][metric])
    return None


def _reader_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {
        row["dataset_sample_id"]: row
        for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    }


async def run_reader(args: argparse.Namespace, settings: dict[str, Any], dataset: str, rows: list[dict[str, Any]], method: str) -> Path:
    field = METHOD_FIELDS[method]
    output = args.suite / dataset / "reader" / method
    output.mkdir(parents=True, exist_ok=True)
    target = output / "answers.jsonl"
    encoding = tiktoken.get_encoding("o200k_base")
    started = time.perf_counter()
    answers: dict[int, dict[str, Any]] = {}
    connector = aiohttp.TCPConnector(limit=settings["concurrency"])
    async with aiohttp.ClientSession(
        connector=connector, timeout=aiohttp.ClientTimeout(total=settings["timeout"])
    ) as session:
        journal = RequestJournal(session, output / "requests")
        client = ChatClient(
            journal,
            "reader",
            settings["base_url"],
            settings["model"],
            settings["api_key"],
            max_concurrency=settings["concurrency"],
            max_tokens=settings["max_tokens"],
            enable_thinking=False,
            extra=settings["extra"],
        )

        async def worker(index: int, row: dict[str, Any]) -> None:
            evidence = build_evidence(
                row.get(field, []), args.reader_top_k, args.reader_context_tokens, encoding
            )
            try:
                response = await client.chat(
                    reader_prompt(row["question"], evidence), temperature=0
                )
            except Exception as error:  # failures are retained and scored as empty answers
                answers[index] = {
                    "question_index": row["question_index"],
                    "dataset_sample_id": row["dataset_sample_id"],
                    "question": row["question"],
                    "evidence": evidence,
                    "answer": "",
                    "reader_status": "failed",
                    "reader_error": f"{type(error).__name__}: {error}",
                }
            else:
                answers[index] = {
                    "question_index": row["question_index"],
                    "dataset_sample_id": row["dataset_sample_id"],
                    "question": row["question"],
                    "evidence": evidence,
                    "answer": extract_reader_answer(response.content),
                    "raw_answer": response.content,
                    "reader_status": "ok",
                    "answer_model": response.model,
                }
            done = len(answers)
            if done % 10 == 0 or done == len(rows):
                print(f"{dataset}/{method}: Reader {done}/{len(rows)}", flush=True)

        async with asyncio.TaskGroup() as group:
            for index, row in enumerate(rows):
                group.create_task(worker(index, row))
        usage = journal.summary("reader")
    ordered = [answers[index] for index in range(len(rows))]
    with target.open("w", encoding="utf-8") as stream:
        for row in ordered:
            stream.write(compact_json(row) + "\n")
    meta = {
        "dataset": dataset,
        "method": method,
        "question_count": len(ordered),
        "failed_count": sum(row["reader_status"] != "ok" for row in ordered),
        "reader_model": settings["model"],
        "reader_base_url": settings["base_url"],
        "reader_top_k": args.reader_top_k,
        "reader_context_tokens": args.reader_context_tokens,
        "reader_max_tokens": settings["max_tokens"],
        "temperature": 0,
        "thinking": False,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "usage": usage,
    }
    (output / "meta.json").write_text(compact_json(meta), encoding="utf-8")
    return target


def score_reader(args: argparse.Namespace, dataset: str, details: list[dict[str, Any]], method: str) -> Path:
    loader = DatasetLoader(dataset, args.dataset_dir)
    records = {record["id"]: record for record in loader.get_question_records()}
    answer_path = args.suite / dataset / "reader" / method / "answers.jsonl"
    answers = _reader_rows(answer_path)
    output = args.suite / dataset / "reader" / method
    target = output / "metrics.jsonl"
    scored: list[dict[str, Any]] = []
    for detail in details:
        sample_id = detail["dataset_sample_id"]
        answer = answers.get(sample_id, {}).get("answer", "")
        scores = answer_metrics(dataset, records[sample_id].get("gold_answers", []), answer)
        scored.append(
            {
                "question_index": detail["question_index"],
                "dataset_sample_id": sample_id,
                "question": detail["question"],
                "predicted_answer": answer,
                "gold_answers": records[sample_id].get("gold_answers", []),
                **scores,
                "reader_status": answers.get(sample_id, {}).get("reader_status", "missing"),
            }
        )
    with target.open("w", encoding="utf-8") as stream:
        for row in scored:
            stream.write(compact_json(row) + "\n")
    summary = {
        "dataset": dataset,
        "method": method,
        "question_count": len(scored),
        "failed_reader_count": sum(row["reader_status"] != "ok" for row in scored),
        "exact_match": sum(row["exact_match"] for row in scored) / len(scored),
        "f1": sum(row["f1"] for row in scored) / len(scored),
        "metrics_denominator_includes_failures": True,
        "per_question": str(target),
    }
    summary_path = output / "metrics.json"
    summary_path.write_text(compact_json(summary), encoding="utf-8")
    failures = [row for row in scored if row["reader_status"] != "ok"]
    with (output / "failures.jsonl").open("w", encoding="utf-8") as stream:
        for row in failures:
            stream.write(compact_json(row) + "\n")
    return summary_path


def build_statistics(args: argparse.Namespace, details_by_dataset: dict[str, list[dict[str, Any]]]) -> Path:
    comparisons: list[dict[str, Any]] = []
    for dataset, details in details_by_dataset.items():
        reader_rows = {
            method: _reader_rows(args.suite / dataset / "reader" / method / "metrics.jsonl")
            for method in args.methods
        }
        metrics = ["exact_match", "f1", *[f"Recall@{k}" for k in (1, 2, 5, 10)]]
        for metric in metrics:
            for left, right in zip(args.methods, args.methods[1:]):
                pairs: list[tuple[float, float]] = []
                for detail in details:
                    sample_id = detail["dataset_sample_id"]
                    if metric in {"exact_match", "f1"}:
                        a = reader_rows[left][sample_id][metric]
                        b = reader_rows[right][sample_id][metric]
                    else:
                        metric_field = {
                            "sag2": "metrics",
                            "bm25": "bm25_metrics",
                        }
                        a = detail.get(metric_field[left], {}).get(metric)
                        b = detail.get(metric_field[right], {}).get(metric)
                        if a is None or b is None:
                            continue
                    pairs.append((float(a), float(b)))
                if not pairs:
                    continue
                comparison_id = f"{dataset}:{metric}:{left}-vs-{right}"
                stats = paired_bootstrap(
                    [a for a, _ in pairs],
                    [b for _, b in pairs],
                    seed=_stable_seed(args.bootstrap_seed, comparison_id),
                    replicates=args.bootstrap_replicates,
                    confidence=args.confidence,
                )
                comparisons.append(
                    {
                        "comparison_id": comparison_id,
                        "dataset": dataset,
                        "metric": metric,
                        "method_a": left,
                        "method_b": right,
                        **stats,
                    }
                )
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for comparison in comparisons:
        groups[comparison["metric"]].append(comparison)
    holm: list[dict[str, Any]] = []
    for group_name, group in groups.items():
        for row in holm_adjust(group):
            holm.append({"holm_group": group_name, **row})
    by_id = {row["comparison_id"]: row for row in holm}
    for row in comparisons:
        row["holm_group"] = by_id[row["comparison_id"]]["holm_group"]
        row["holm_adjusted_p_value"] = by_id[row["comparison_id"]]["holm_adjusted_p_value"]
    result = {
        "datasets": list(details_by_dataset),
        "methods": list(args.methods),
        "bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
            "confidence": args.confidence,
            "paired_delta": "method_a - method_b; same question IDs are resampled together",
        },
        "holm": {
            "correction": "holm",
            "groups": "one predeclared group per metric across the requested datasets",
        },
        "comparisons": comparisons,
    }
    target = args.suite / "postprocess_statistics.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


async def run(args: argparse.Namespace) -> None:
    load_dotenv(args.env_file)
    settings = reader_settings(args)
    details_by_dataset = {
        dataset: load_details(args.dataset_dir, args.suite, dataset) for dataset in args.datasets
    }
    for dataset, details in details_by_dataset.items():
        for method in args.methods:
            await run_reader(args, settings, dataset, details, method)
            score_reader(args, dataset, details, method)
    statistics_path = build_statistics(args, details_by_dataset)
    result = {"statistics": str(statistics_path)}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="run_sag2_benchmark 的输出目录")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--methods", nargs="+", choices=tuple(METHOD_FIELDS), default=list(DEFAULT_METHODS))
    parser.add_argument("--reader-top-k", type=int, default=10)
    parser.add_argument("--reader-context-tokens", type=int, default=DEFAULT_CONTEXT_TOKENS)
    parser.add_argument("--reader-concurrency", type=int)
    parser.add_argument("--reader-timeout", type=float)
    parser.add_argument("--reader-max-tokens", type=int)
    parser.add_argument("--reader-base-url")
    parser.add_argument("--reader-model")
    parser.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0 < args.confidence < 1:
        raise ValueError("--confidence must be between 0 and 1")
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")
    if args.reader_top_k < 1 or args.reader_context_tokens < 1:
        raise ValueError("Reader top-k and context token budget must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
