"""Retrieval and answer metrics.

Retrieval follows the SAG2 paper: Recall@k is the fraction of gold passages that
appear in the first k *distinct* documents, AllEvidence@k is 1 only when all of
them do. Answer metrics follow the alignment sheet: MuSiQue uses SQuAD-v2 style
F1, 2Wiki/HotpotQA use the official yes/no rule, and every gold answer (aliases
included) is scored with the best match winning.
"""

from __future__ import annotations

import math
import random
import re
import string
from typing import Iterable, Sequence


def dedupe_documents(documents: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(documents))


def recall_at_k(gold: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    return len(gold_set & set(dedupe_documents(retrieved)[:k])) / len(gold_set)


def all_evidence_at_k(gold: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    return float(gold_set <= set(dedupe_documents(retrieved)[:k]))


def rank_metrics(gold: Sequence[str], retrieved: Sequence[str], k_values: Sequence[int]) -> dict:
    """Hit@k and binary-relevance nDCG@k; repeated documents count once."""
    gold_set = set(gold)
    docs = dedupe_documents(retrieved)
    result = {}
    for k in k_values:
        seen, dcg = set(), 0.0
        for rank, doc in enumerate(docs[:k]):
            if doc in gold_set and doc not in seen:
                seen.add(doc)
                dcg += 1 / math.log2(rank + 2)
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(gold_set), k)))
        result[f"Hit@{k}"] = float(bool(seen))
        result[f"nDCG@{k}"] = dcg / ideal if ideal else 0.0
    return result


def retrieval_metrics(
    gold: Sequence[str], ranked: Sequence[str], k_list: Sequence[int], ae_k: int
) -> dict:
    documents = dedupe_documents(ranked)
    metrics: dict[str, float] = {}
    for k in k_list:
        metrics[f"R@{k}"] = round(recall_at_k(gold, documents, k), 6)
        metrics[f"AE@{k}"] = all_evidence_at_k(gold, documents, k)
    if ae_k not in k_list:
        metrics[f"AE@{ae_k}"] = all_evidence_at_k(gold, documents, ae_k)
    metrics.update(rank_metrics(gold, documents, k_list))
    return metrics


# --------------------------------------------------------------------- answers


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lowercase, strip articles, punctuation, spaces."""

    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        return "".join(char for char in value if char not in set(string.punctuation))

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = {}
    for token in pred_tokens:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in gold_tokens:
        if common.get(token, 0) > 0:
            common[token] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


YES_NO_DATASETS = frozenset({"hotpotqa", "2wikimultihopqa", "2wiki"})


def answer_metrics(
    prediction: str,
    gold_answers: Sequence[str],
    dataset: str,
) -> dict:
    """EM / F1 for one question. Empty gold or empty prediction scores 0.

    Every gold answer counts, aliases included, and the best match wins. That is
    the rule the shared QA evaluator uses, so these columns are comparable with
    the other method tables.
    """
    gold = list(gold_answers)
    if not gold:
        return {"EM": None, "F1": None}
    normalized_gold = [normalize_answer(item) for item in gold]
    normalized_pred = normalize_answer(prediction or "")
    if dataset in YES_NO_DATASETS:
        first = normalized_gold[0]
        if first in ("yes", "no"):
            return {
                "EM": float(normalized_pred == first),
                "F1": float(normalized_pred == first),
            }
    exact = max(float(normalized_pred == item) for item in normalized_gold)
    f1 = max(token_f1(prediction or "", item) for item in gold)
    return {"EM": exact, "F1": f1}


# ------------------------------------------------------------------ statistics


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n: int = 10_000,
    seed: int = 20261125,
    ci: float = 0.95,
) -> dict:
    """Mean paired difference `mean(a - b)` with a percentile bootstrap CI."""
    if len(a) != len(b) or not a:
        raise ValueError("paired bootstrap needs two non-empty equal-length sequences")
    differences = [float(x) - float(y) for x, y in zip(a, b)]
    rng = random.Random(seed)
    count = len(differences)
    means = sorted(
        sum(rng.choices(differences, k=count)) / count for _ in range(n)
    )
    low = means[int((1 - ci) / 2 * n)]
    high = means[min(n - 1, int((1 + ci) / 2 * n))]
    return {
        "mean": sum(differences) / count,
        "ci_low": low,
        "ci_high": high,
        "n_resamples": n,
        "seed": seed,
        "ci": ci,
    }


def mean(values: Sequence[float]) -> float | None:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None
