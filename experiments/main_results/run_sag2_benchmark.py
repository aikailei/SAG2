#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "aiohttp>=3.9", "jieba==0.42.1", "regex>=2024.0", "tiktoken>=0.12",
#   "python-dotenv>=1.0", "pyuca==1.2",
# ]
# ///
"""Run SAG2 or Agentic SAG2 on the three paper benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

from benchmark_data import DatasetLoader
from agentic_sag2 import run_agentic
from dense_retriever import DENSE_EXPANSION_METHOD, DenseRetriever
from dense_onepassage_es import OnePassageESDense
from chunking_bge import (
    DEFAULT_BODY_TOKENS as DEFAULT_BGE_BODY_TOKENS,
    DEFAULT_CONTENT_TOKENS as DEFAULT_BGE_CONTENT_TOKENS,
    DEFAULT_OVERLAP_TOKENS as DEFAULT_BGE_OVERLAP_TOKENS,
    TokenCounter as BgeTokenCounter,
)
import fileio
from model_api import RecordedJev, RequestJournal
import sag2_common
from sag2 import (
    BGE_CHUNK_POLICY,
    CHUNK_POLICY,
    DEFAULT_CHUNK_CHARS,
    EXPANSION_METHOD,
    RETRIEVAL_METHOD,
    CorpusIndex,
    JevClient,
    JEV_CRITERIA_VARIANTS,
    JEV_PAYLOAD_STYLES,
    HOP2_INCOMING_CAP,
    JEV_INSTRUCTION_STYLES,
    NER_MODEL,
    ONE_PASSAGE_CHUNK_POLICY,
    TOKENIZERS,
    compact_json,
    corpus_fingerprint,
    load_ner,
    search_sag2,
    set_tokenizer,
)
from sample_identity import index_unique_records, validate_question_identity

HIPPORAG2_DATASETS = ("musique", "2wikimultihopqa", "hotpotqa")
# 默认按 one-passage 整段不切块的数据集；NarrativeQA 语料本身已是切好的片段。
ONE_PASSAGE_DATASETS = (*HIPPORAG2_DATASETS, "narrativeqa")
DATASETS = (
    *HIPPORAG2_DATASETS,
    "narrativeqa",
)

# 无 gold 证据段落的纯生成数据集：recall/Hit/nDCG 无定义，只出 Reader EM/F1。
NO_EVIDENCE_DATASETS = frozenset({"narrativeqa"})
DATA_RELEASE = "5ec05b38deecc3318bb432c69865959c56058990"
# NarrativeQA 不在 HippoRAG 2 发布里：10 篇文档、293 题、4,111 个段落，取自 SAG 的公开转换仓库。
NARRATIVEQA_RELEASE = "950eb9dbc20049b115ce3ed7a241ea1728f3abe8"
DATA_SOURCES = {
    **{
        name: f"https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/{DATA_RELEASE}"
        for name in HIPPORAG2_DATASETS
    },
    "narrativeqa": f"https://huggingface.co/datasets/XiaoGuaiLi/RAG-dataset/resolve/{NARRATIVEQA_RELEASE}",
}

# This exact sag2.py revision only added the opt-in one-passage chunker.
# Other code changes still require a new run directory.
PRE_ONE_PASSAGE_SHA256 = "21a548e6caa7ab714e12d32cfe8242edee24fdf121408f793a761123ec51adcf"
ONE_PASSAGE_REVISION_SHA256 = "e723056a339b66915628aa90cdd4d5325bcbaac99c2f0f50ae4572f67bb8ac3a"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["sag2", "agentic", "local"], default="sag2")
    parser.add_argument(
        "--scorer",
        choices=["jev", "embedding", "qwen-chat", "qwen-rank"],
        default="jev",
        help="sag2 模式的判分器：jev 走 LLM 判分（默认）；embedding 用 BGE 余弦相似度排序；jev-concurrency 此时同时控制 embedding 请求并发"
        "；qwen-chat 用本地 chat 模型打分，忽略 --jev-concurrency"
        "；qwen-rank 同 qwen-chat，但要求模型输出候选排序（JSON 数组），按名次换算分数",
    )
    parser.add_argument(
        "--model-path", type=Path, help="Local reranker directory; no downloads at runtime"
    )
    parser.add_argument("--reranker", choices=["jina", "qwen"], default="qwen")
    parser.add_argument(
        "--backend",
        choices=["transformers", "mlx", "http"],
        default="transformers",
        help="http: score through an HTTP /rerank service (--rerank-base-url / RERANK_BASE_URL)",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=4, help="Local Qwen inference batch size")
    parser.add_argument(
        "--rerank-base-url",
        help="HTTP /rerank endpoint for --backend http; defaults to RERANK_BASE_URL",
    )
    parser.add_argument(
        "--rerank-model",
        help="Served model name for --backend http; defaults to RERANK_MODEL_NAME "
        "(or Qwen/Qwen3-Reranker-8B)",
    )
    parser.add_argument(
        "--rerank-protocol",
        choices=["sag2", "standard"],
        default="sag2",
        help="standard: original query, no expansion; local mode only",
    )
    parser.add_argument(
        "--datasets",
        "--dataset",
        nargs="+",
        default=["all"],
        choices=["all", *DATASETS],
    )
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing source files from the pinned upstream releases (HippoRAG 2; NarrativeQA from XiaoGuaiLi/RAG-dataset)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Run the first N questions of each dataset; corpus remains complete",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument(
        "--jev-concurrency",
        type=int,
        help="Maximum Jev requests in flight across all questions; defaults to JEV_MAX_CONCURRENCY, JEV_CONCURRENCY, or 10",
    )
    parser.add_argument(
        "--index-workers",
        type=int,
        default=8,
        help="Parallel indexing processes; independent of query concurrency",
    )
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--seed-k", type=int, default=10)
    parser.add_argument(
        "--max-hops",
        "--expansions",
        type=int,
        help="Expansion rounds per SAG2 call (0-4): default 2 in sag2 mode, 1 in agentic mode",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=6,
        help="agentic 模式下每题最多成功执行的检索次数（默认 6）",
    )
    parser.add_argument(
        "--agentic-search",
        choices=["sag2", "bm25", "dense", "bm25-dm", "dense-dm"],
        default="sag2",
        help="agentic 工具用的搜索引擎：sag2 用完整 SAG2（默认）；bm25 只按 "
        "FTS5 BM25 的顺序返回；dense 按 BGE 余弦相似度返回；后两者不调用 JEV；"
        "bm25-dm / dense-dm 取 BM25 / BGE 前 --candidate-k 段由 JEV 打一次分（需 --max-hops 0）",
    )
    parser.add_argument(
        "--dense-es-url",
        default="http://localhost:9200",
        help="agentic dense / dense-dm：存 bge-large-onepassage-<dataset> 索引的 Elasticsearch 地址",
    )
    parser.add_argument(
        "--return-k", type=int, default=20, help="Passages returned per agent tool call"
    )
    parser.add_argument("--llm-base-url", help="OpenAI-compatible API base URL, including /v1")
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-api", choices=["responses", "chat"])
    parser.add_argument("--llm-api-key-env", default="LLM_API_KEY")
    parser.add_argument(
        "--reasoning-effort", choices=["default", "none", "low", "medium", "high", "xhigh", "max"]
    )
    parser.add_argument("--expansion-term-limit", type=int, default=20)
    parser.add_argument(
        "--name-extractor",
        choices=["regex", "spacy"],
        default="regex",
        help=(
            "扩展词里名称短语的抽法：regex=连续大写词（默认）；"
            "spacy=spaCy NER 实体，需要 uv sync --extra ner 并装模型 wheel"
        ),
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--k-list", type=int, nargs="+", default=list(sag2_common.K_LIST))
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument(
        "--chunk-policy",
        choices=[CHUNK_POLICY, BGE_CHUNK_POLICY, ONE_PASSAGE_CHUNK_POLICY],
        default=None,
        help=(
            "切块方法；未指定时，MuSiQue/2Wiki/HotpotQA 使用 one-passage，"
            "其他数据集使用默认句子切块；one-passage 将每条语料原样作为一个块；"
            "bge-tokens-v1 按 BGE token 数切，需要 uv sync --extra bge"
        ),
    )
    parser.add_argument(
        "--tokenizer",
        choices=list(TOKENIZERS),
        default="current",
        help=(
            "切词方案整组替换（含自建停用词表与标题别名修复一并去掉）：current=现行整套"
            "（默认）；regex=朴素正则 [a-z0-9]+；spacy=spaCy 切词；jieba_official="
            "jieba 官方默认 re_skip。后三者都不去停用词"
        ),
    )
    parser.add_argument(
        "--bge-body-tokens",
        type=int,
        default=DEFAULT_BGE_BODY_TOKENS,
        help="仅 --chunk-policy bge-tokens-v1：每段正文的 token 上限",
    )
    parser.add_argument(
        "--bge-overlap-tokens",
        type=int,
        default=DEFAULT_BGE_OVERLAP_TOKENS,
        help="仅 bge-tokens-v1：段间重叠的 token 上限",
    )
    parser.add_argument(
        "--bge-content-tokens",
        type=int,
        default=DEFAULT_BGE_CONTENT_TOKENS,
        help="仅 bge-tokens-v1：重叠加正文的 token 上限",
    )
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume an existing suite output directory using identical settings",
    )
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env"))
    )
    parser.add_argument("--jev-base-url", help="Jev base URL or the complete /decisions endpoint")
    parser.add_argument("--jev-model")
    parser.add_argument(
        "--jev-question-type",
        choices=["noul", "choice"],
        default="noul",
        help="noul 取 0-1 分数；choice 取 true 档概率（换题型整体替换，流程其余不变）",
    )
    parser.add_argument(
        "--jev-payload-style",
        choices=JEV_PAYLOAD_STYLES,
        default="inline",
        help=(
            "JEV 判分请求的装法：inline 把候选正文写进每条 instructions（论文与默认）；"
            "stateful 把候选编号放进 state，instructions 只留编号（sag2.py 库层默认）"
        ),
    )
    parser.add_argument(
        "--jev-criterion",
        choices=JEV_CRITERIA_VARIANTS,
        default="necessity",
        help=(
            "JEV 判分用的判据：necessity 判答案链必要证据（默认）；"
            "relevance 只判主题相关；no_entity_constraint 保留必要性但去掉实体/关系约束"
        ),
    )
    parser.add_argument(
        "--hop2-incoming-cap",
        type=int,
        default=HOP2_INCOMING_CAP,
        help="第 2 跳（第三轮判分）最多放进评分池的新候选数",
    )
    parser.add_argument(
        "--hop2-no-rescore-history",
        action="store_true",
        help="第三轮只判新候选，历史候选不重评，保留各自第二轮的分数参与最终排序",
    )
    parser.add_argument(
        "--hop2-no-score-context",
        action="store_true",
        help="第三轮的证据段落不带上一轮的暂定分数，也不写暂定分数的说明",
    )
    parser.add_argument(
        "--expansion-seed-query",
        action="store_true",
        help=(
            "消融选词模块：扩展轮不再由 expansion_terms 从起点里选 20 个词项，"
            "而是把当轮 ranked() 前 seed_k 个起点正文的全部去重词元直接当查询词"
        ),
    )
    parser.add_argument(
        "--jev-instruction-style",
        choices=JEV_INSTRUCTION_STYLES,
        default="numbered",
        help=(
            "stateful 装法下问题的问法：numbered 用 CRITERION+编号的对象结构"
            "（默认）；natural 用 d1 官方示例的自然语言句子"
        ),
    )
    parser.add_argument(
        "--local-address", help="Bind model connections to a local IP, e.g. a VPN interface"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP 总超时秒数；未指定时读取 JEV_TIMEOUT_SECONDS，默认 300",
    )
    parser.add_argument(
        "--first-stage",
        choices=["bm25", "dense"],
        default="bm25",
        help=(
            "第 0 跳候选来源：bm25 走本地 FTS5（默认）；dense 把问题原文送 "
            "embedding 服务，用 ES kNN 取候选，第 1 跳起的扩展检索不变"
        ),
    )
    parser.add_argument(
        "--expansion-retrieval",
        choices=["bm25", "dense"],
        default="bm25",
        help=(
            "扩展轮（第 1 跳起）候选来源：bm25 走本地 FTS5（默认）；dense 让每个扩展词"
            "各走一次 embedding + ES kNN，按名次轮转交错合并；扩展词的挑选和 IDF 仍用 BM25 统计"
        ),
    )
    parser.add_argument(
        "--dense-expansion-text",
        choices=["term", "query_term"],
        default="term",
        help=(
            "仅 --expansion-retrieval dense：每个扩展词送 embedding 的文本；"
            "term 只送词本身，query_term 送「问题 + 词」"
        ),
    )
    parser.add_argument(
        "--embedding-model",
        help=(
            "dense 模式（--first-stage 或 --expansion-retrieval）与 --scorer embedding "
            "都用它覆盖 .env 里 EMBEDDING_MODEL_NAME 的模型名。"
            "名字要与 embedding 服务挂载的模型名完全一致，例如 "
            "text-embedding-bge-large-en-v1.5"
        ),
    )
    parser.add_argument(
        "--es-index",
        default="source_chunks",
        help="dense 模式（--first-stage 或 --expansion-retrieval）：存向量的 ES 索引名",
    )
    parser.add_argument(
        "--es-data-source-id",
        help=(
            "dense 模式（--first-stage 或 --expansion-retrieval）：ES 里这批向量的 "
            "data_source_id 过滤值，必填（防止跨语料混进别的向量）"
        ),
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Prepare and validate every dataset without calling Jev",
    )
    return parser


async def download_missing(args: argparse.Namespace, names: list[str]) -> None:
    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        for name in names:
            base = DATA_SOURCES.get(name)
            if base is None:
                continue
            for suffix in (".json", "_corpus.json"):
                path = args.dataset_dir / f"{name}{suffix}"
                if path.is_file():
                    continue
                url = f"{base}/{name}{suffix}"
                print(f"下载 {path.name}", flush=True)
                async with session.get(url) as response:
                    response.raise_for_status()
                    with path.with_suffix(".part").open("wb") as stream:
                        async for block in response.content.iter_chunked(1024 * 1024):
                            stream.write(block)
                path.with_suffix(".part").replace(path)


def load_dataset(name: str, directory: Path) -> tuple[list[dict], list[dict], str]:
    loader = DatasetLoader(name, str(directory))
    loader.validate_source_pair()
    corpus = loader.load_corpus()
    records = loader.get_question_records()
    for record in records:
        if not record["gold_docs"] and name not in NO_EVIDENCE_DATASETS:
            raise ValueError(f"Question {record['id']} has no gold retrieval documents")
    docs = set(loader.get_docs())
    missing = sum(doc not in docs for record in records for doc in record["gold_docs"])
    if missing:
        logging.warning(
            "%s: %s gold passages do not exactly match the corpus; Benchmark counts them as misses",
            name,
            missing,
        )
    return corpus, records, "passage"


def recall_metrics(
    gold: list[str], retrieved: list[str], k_values: list[int], prefix: str = "Recall"
) -> dict:
    gold_set = set(gold)
    return {f"{prefix}@{k}": len(gold_set & set(retrieved[:k])) / len(gold_set) for k in k_values}


def rank_metrics(gold: list[str], retrieved: list[str], k_values: list[int]) -> dict:
    """Hit@k（前 k 名里至少命中一个 gold）和二值相关的 nDCG@k；重复文档只算第一次出现。"""
    gold_set = set(gold)
    result = {}
    for k in k_values:
        head = retrieved[:k]
        seen, dcg = set(), 0.0
        for rank, doc in enumerate(head):
            if doc in gold_set and doc not in seen:
                seen.add(doc)
                dcg += 1 / math.log2(rank + 2)
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(gold_set), k)))
        result[f"Hit@{k}"] = float(bool(seen))
        result[f"nDCG@{k}"] = dcg / ideal
    return result


def unique_documents(candidates: list[dict], top_k: int) -> list[dict]:
    documents = {}
    for candidate in candidates:
        documents.setdefault(candidate["document_id"], candidate)
    return list(documents.values())[:top_k]


def resolve_embedding_scorer_settings(args: argparse.Namespace) -> dict[str, str]:
    base_url = os.getenv("EMBEDDING_BASE_URL")
    model = args.embedding_model or os.getenv("EMBEDDING_MODEL_NAME")
    api_key = os.getenv("EMBEDDING_API_KEY")
    missing = [
        name
        for name, value in (
            ("EMBEDDING_BASE_URL", base_url),
            ("EMBEDDING_MODEL_NAME", model),
            ("EMBEDDING_API_KEY", api_key),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"embedding 打分模式缺少环境变量：{', '.join(missing)}")
    return {
        "embedding_base_url": base_url,
        "embedding_model": model,
        "embedding_api_key": api_key,
    }


def resolve_qwen_scorer_settings() -> dict[str, str]:
    base_url = os.getenv("QWEN_BASE_URL")
    model = os.getenv("QWEN_MODEL")
    api_key = os.getenv("QWEN_API_KEY")
    missing = [
        name
        for name, value in (
            ("QWEN_BASE_URL", base_url),
            ("QWEN_MODEL", model),
            ("QWEN_API_KEY", api_key),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"qwen-chat/qwen-rank 打分模式缺少环境变量：{', '.join(missing)}")
    return {
        "qwen_base_url": base_url,
        "qwen_model": model,
        "qwen_api_key": api_key,
    }


def chunker_settings(args, dataset_name: str) -> tuple[int, str, dict]:
    """返回 (切块预算, 切法名, 该切法的额外预算)。one-passage 忽略切块预算。"""
    policy = args.chunk_policy or (
        ONE_PASSAGE_CHUNK_POLICY if dataset_name in ONE_PASSAGE_DATASETS else CHUNK_POLICY
    )
    if policy == BGE_CHUNK_POLICY:
        return args.bge_body_tokens, policy, {
            "overlap_tokens": args.bge_overlap_tokens,
            "content_tokens": args.bge_content_tokens,
        }
    return args.chunk_chars, policy, {}


def index_suffix(policy: str, tokenizer: str = "current") -> str:
    """默认切法与默认切词档沿用原文件名，已经建好的索引不会被顶掉重建。"""
    suffix = "" if policy == CHUNK_POLICY else f".{policy}"
    if tokenizer != "current":
        suffix += f".tok-{tokenizer}"
    return suffix


def write_json(path: Path, value: object) -> None:
    fileio.write_json(path, value, indent=None, make_parents=False)


def env_first(*names: str, default: str) -> str:
    """Return the first non-empty environment setting, preserving CLI precedence."""
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


def resolve_env_defaults(args: argparse.Namespace) -> None:
    """Fill JEV defaults from .env after it has been loaded.

    ``JEV_MAX_CONCURRENCY`` is the documented name, while ``JEV_CONCURRENCY``
    is retained as a compatibility alias used by the project's existing .env.
    Explicit CLI values remain authoritative.
    """
    args.jev_base_url = args.jev_base_url or env_first(
        "JEV_BASE_URL", default=sag2_common.JEV_ENDPOINT
    )
    args.jev_model = args.jev_model or env_first("JEV_MODEL", default=sag2_common.JEV_MODEL)
    if args.jev_concurrency is None:
        args.jev_concurrency = int(
            env_first("JEV_MAX_CONCURRENCY", "JEV_CONCURRENCY", default="10")
        )
    if args.timeout is None:
        args.timeout = float(env_first("JEV_TIMEOUT_SECONDS", default="300"))


async def run_dataset(
    name: str, args: argparse.Namespace, client: JevClient | None, suite: Path
) -> dict:
    started = time.perf_counter()
    corpus, records, unit = load_dataset(name, args.dataset_dir)
    selected = records[args.offset : None if args.limit is None else args.offset + args.limit]
    if not selected:
        raise ValueError(f"{name}: requested question range is empty")
    fingerprint = corpus_fingerprint(args.dataset_dir / f"{name}_corpus.json")
    target, policy, options = chunker_settings(args, name)
    set_tokenizer(args.tokenizer)
    index = CorpusIndex(
        args.cache_dir / name / f"{name}{index_suffix(policy, args.tokenizer)}.sqlite",
        corpus,
        fingerprint,
        target,
        index_workers=args.index_workers,
        chunk_policy=policy,
        chunk_options=options,
        tokenizer=args.tokenizer,
    )
    # dense 检索器：每个数据集建一次，第 0 跳和扩展轮共用；开跑前先把 ES↔本地 id
    # 映射建全（建不全直接抛错，不带着残缺映射跑分）。BM25 模式下都是 None。
    first_dense = getattr(args, "first_stage", "bm25") == "dense"
    expansion_dense = getattr(args, "expansion_retrieval", "bm25") == "dense"
    dense = None
    agentic_dense = args.mode == "agentic" and args.agentic_search in ("dense", "dense-dm")
    if first_dense or expansion_dense or agentic_dense:
        dense = (
            OnePassageESDense(index, client.session, args.dense_settings, name)
            if agentic_dense
            else DenseRetriever(index, client.session, args.dense_settings)
        )
        mapped = await dense.prepare()
        used = [
            label
            for label, enabled in (("第 0 跳", first_dense), ("扩展轮", expansion_dense))
            if enabled
        ]
        print(
            f"{name}: {'、'.join(used)} dense，ES 映射 {mapped}/{index.total} 个片段，"
            f"模型 {args.dense_settings['embedding_model']}",
            flush=True,
        )
    hop0_retriever = dense if first_dense else None
    expansion_retriever = dense if expansion_dense else None
    output = suite / name
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": name,
        "algorithm": {"sag2": "SAG2", "agentic": "Agentic SAG2", "local": "Local SAG2"}[args.mode],
        "metric_unit": unit,
        "corpus_sha256": fingerprint,
        "questions_sha256": corpus_fingerprint(args.dataset_dir / f"{name}.json"),
        "algorithm_sha256": corpus_fingerprint(ROOT / "sag2" / "retrieval" / "sag2.py"),
        "chunking_sha256": corpus_fingerprint(ROOT / "sag2" / "indexing" / "chunking.py"),
        "candidate_k": args.candidate_k,
        "seed_k": args.seed_k,
        "max_hops": args.max_hops
        if args.max_hops is not None
        else (1 if args.mode == "agentic" else 2),
        "expansion_term_limit": args.expansion_term_limit,
        "chunk_chars": args.chunk_chars,
        "chunk_policy": policy,
        # bge-tokens-v1 独有的字段只在用它的时候才写，默认切法的 config.json 与
        # 历史跑分逐字节一致，--resume 继续认旧目录。
        **(
            {
                "chunk_body_tokens": target,
                "chunk_overlap_tokens": options["overlap_tokens"],
                "chunk_content_tokens": options["content_tokens"],
                "chunking_bge_sha256": corpus_fingerprint(ROOT / "sag2" / "indexing" / "chunking_bge.py"),
                "bge_vocab_sha256": corpus_fingerprint(BgeTokenCounter.resolve_vocab_path()),
            }
            if policy == BGE_CHUNK_POLICY
            else {}
        ),
        "top_k": args.top_k,
        "k_list": args.k_list,
        "offset": args.offset,
        "limit": args.limit,
        "jev_base_url": args.jev_base_url,
        "jev_model": args.jev_model,
        "jev_question_type": args.jev_question_type,
        "jev_criterion": args.jev_criterion,
        "jev_payload_style": args.jev_payload_style,
        "jev_instruction_style": args.jev_instruction_style,
        "expansion_term_method": EXPANSION_METHOD,
        "expansion_retrieval_method": RETRIEVAL_METHOD,
        "final_ranking": "history_top10_scores",
        "extra_final_rerank": False,
        "local_final_ranking": "none",
        "jev_filtering": "none",
        "tokenizer": "python-jieba-search/FTS5-unicode61; zero-hit title repair",
    }
    # agentic 的搜索引擎只在离开默认时写进 config，旧目录的 --resume 比对不受影响。
    if args.agentic_search != "sag2":
        config["agentic_search"] = args.agentic_search
    # 换切词档才覆盖 config 里的 tokenizer 描述，默认档与历史跑分逐字节一致。
    if args.tokenizer != "current":
        config["tokenizer"] = (
            f"{args.tokenizer}; no custom stopwords, no separator re-split, "
            "no vocab-gated n-grams, no zero-hit title repair"
        )
    # dense 检索只在启用时写进 config；两个开关都关时 config.json 与历史跑分
    # 的键和键序一致，--resume 继续认旧目录。
    if dense is not None:
        if hop0_retriever is not None:
            config.update(first_stage="dense", first_stage_retrieval="es_knn_cosine")
        config.update(
            es_index=dense.es_index if agentic_dense else args.es_index,
            es_data_source_id=None if agentic_dense else args.es_data_source_id,
            embedding_model=args.dense_settings["embedding_model"],
            embedding_base_url=args.dense_settings["embedding_base_url"],
            dense_retriever_sha256=corpus_fingerprint(
                ROOT / "sag2" / "retrieval" / ("dense_onepassage_es.py" if agentic_dense else "dense_retriever.py")
            ),
        )
        if agentic_dense:
            config.update(
                es_url=args.dense_settings["es_url"],
                dense_similarity="es_script_score_exact_cosine",
                dense_query_text="agent query as-is, no instruction prefix",
            )
        if expansion_retriever is not None:
            config.update(
                expansion_retrieval_method=DENSE_EXPANSION_METHOD,
                dense_expansion_text=args.dense_expansion_text,
            )
    # embedding 打分器只在启用时写进 config，默认路径的 config.json 与历史跑分
    # 逐字节一致，--resume 继续认旧目录。
    if args.scorer == "embedding":
        config.update(
            scorer="embedding",
            embedding_model=args.embedding_scorer_settings["embedding_model"],
            embedding_base_url=args.embedding_scorer_settings["embedding_base_url"],
            embedding_scorer_sha256=corpus_fingerprint(ROOT / "sag2" / "retrieval" / "embedding_scorer.py"),
            jev_base_url=None,
            jev_model=None,
            jev_question_type=None,
        )
    if args.scorer in ("qwen-chat", "qwen-rank"):
        config.update(
            scorer=args.scorer,
            qwen_model=args.qwen_scorer_settings["qwen_model"],
            qwen_base_url=args.qwen_scorer_settings["qwen_base_url"],
            qwen_chat_scorer_sha256=corpus_fingerprint(ROOT / "sag2" / "retrieval" / "qwen_chat_scorer.py"),
            jev_base_url=None,
            jev_model=None,
            jev_question_type=None,
        )
    # 只在偏离默认时记进 config，旧目录的 --resume 比对不受影响。spacy 模式顺带
    # 在写 config 前加载模型，装没装好当场报错，不等到第一题。
    if args.name_extractor != "regex":
        load_ner()
        config["name_extractor"] = args.name_extractor
        config["ner_model"] = NER_MODEL
    if args.hop2_incoming_cap != HOP2_INCOMING_CAP:
        config["hop2_incoming_cap"] = args.hop2_incoming_cap
    if args.hop2_no_rescore_history:
        config["hop2_rescore_history"] = False
    if args.hop2_no_score_context:
        config["hop2_score_context"] = False
    if args.expansion_seed_query:
        config["expansion_term_method"] = "none_seed_content_all_tokens_query"
        config["expansion_seed_query"] = True
    if args.mode == "agentic":
        config.update(
            llm=args.llm_config,
            max_tool_calls=args.max_tool_calls,
            return_k=args.return_k,
            final_ranking="llm_native_tool_calling",
            agent_code_sha256=corpus_fingerprint(ROOT / "sag2/generation/agentic_sag2.py"),
            api_code_sha256=corpus_fingerprint(ROOT / "sag2/generation/model_api.py"),
            agent_prompt_sha256=corpus_fingerprint(ROOT / "sag2/prompts/agentic_sag2.txt"),
            tool_schema_sha256=corpus_fingerprint(ROOT / "sag2/prompts/sag2_tool.json"),
            final_schema_sha256=corpus_fingerprint(ROOT / "sag2/prompts/agentic_result.json"),
        )
        # Agentic mode also passes --jev-payload-style and the other two JEV options to search_sag2;
        # 之前的 agentic 运行实际一律是 stateful（config 里记的 payload 不生效）。
        config["agentic_jev_style"] = "passthrough"
    if args.mode == "local":
        config.update(
            local_model=client.config if client is not None else None,
            rerank_protocol=args.rerank_protocol,
            scorer_code_sha256=corpus_fingerprint(ROOT / "sag2/retrieval/local_reranker.py"),
            jev_base_url=None,
            jev_model=None,
            jev_question_type=None,
            final_ranking="raw_reranker" if args.rerank_protocol == "standard" else "history_top10_scores",
            local_final_ranking="none",
        )
    config_path = output / "config.json"
    checkpoint_path = output / "details.jsonl"
    try:
        if config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            if (
                policy in (CHUNK_POLICY, BGE_CHUNK_POLICY, ONE_PASSAGE_CHUNK_POLICY)
                and previous.get("algorithm_sha256") == PRE_ONE_PASSAGE_SHA256
                and config["algorithm_sha256"] == ONE_PASSAGE_REVISION_SHA256
            ):
                previous["algorithm_sha256"] = config["algorithm_sha256"]
            if previous != config:
                raise ValueError(
                    f"{name}: resume settings/data/code differ from {config_path}; use identical arguments or a new output directory"
                )
        elif checkpoint_path.exists():
            raise ValueError(f"Checkpoint {checkpoint_path} has no configuration")
        else:
            write_json(config_path, config)
        print(
            f"{name}: {index.document_count} 段原文 / {index.total} 个索引片段 / {len(selected)} 题",
            flush=True,
        )
        if args.index_only:
            return {
                "dataset": name,
                "question_count": len(selected),
                "document_count": index.document_count,
                "chunk_count": index.total,
                "status": "indexed",
                "metric_unit": unit,
            }
        completed = []
        if checkpoint_path.exists():
            completed = [
                json.loads(line)
                for line in checkpoint_path.read_text(encoding="utf-8").splitlines()
            ]
        by_id = index_unique_records(completed, "dataset_sample_id", f"{name} checkpoint")
        selected_ids = {record["id"] for record in selected}
        if set(by_id) - selected_ids:
            raise ValueError(f"{name}: checkpoint contains questions outside the requested range")
        for record in selected:
            if record["id"] in by_id:
                validate_question_identity(
                    record["question"], by_id[record["id"]]["question"], record["id"], "checkpoint"
                )
        pending = iter(
            (args.offset + i, record)
            for i, record in enumerate(selected)
            if record["id"] not in by_id
        )
        prefix = "Recall"
        scored = name not in NO_EVIDENCE_DATASETS

        with checkpoint_path.open("a", encoding="utf-8") as checkpoint:

            async def worker() -> None:
                for question_index, record in pending:
                    if args.mode == "agentic":
                        journal = RequestJournal(
                            client.session, output / "requests" / str(question_index)
                        )
                        agent_jev = RecordedJev(
                            journal, args.jev_base_url, args.jev_model, args.jev_api_key
                        )
                        result = await run_agentic(
                            index,
                            agent_jev,
                            record["question"],
                            journal,
                            args.llm_config,
                            args.llm_api_key,
                            {
                                key: config[key]
                                for key in (
                                    "candidate_k",
                                    "seed_k",
                                    "max_hops",
                                    "expansion_term_limit",
                                    "top_k",
                                    "return_k",
                                    "max_tool_calls",
                                )
                            }
                            | {
                                "search_engine": args.agentic_search,
                                "dense_retriever": dense,
                                "jev_style": {
                                    "payload_style": args.jev_payload_style,
                                    "instruction_style": args.jev_instruction_style,
                                    "criterion": args.jev_criterion,
                                },
                            },
                        )
                    else:
                        scorer = client
                        if args.mode == "local":
                            from local_reranker import LocalScorer

                            scorer = LocalScorer(
                                client,
                                output / "requests" / str(question_index),
                                args.rerank_protocol,
                            )
                        if args.scorer in ("qwen-chat", "qwen-rank"):
                            scorer = client.for_question(output / "requests" / str(question_index))
                        result = await search_sag2(
                            index,
                            scorer,
                            record["question"],
                            candidate_k=args.candidate_k,
                            seed_k=args.seed_k,
                            max_hops=config["max_hops"],
                            expansion_term_limit=args.expansion_term_limit,
                            payload_style=args.jev_payload_style,
                            instruction_style=args.jev_instruction_style,
                            criterion=args.jev_criterion,
                            hop2_incoming_cap=args.hop2_incoming_cap,
                            hop2_rescore_history=not args.hop2_no_rescore_history,
                            hop2_score_context=not args.hop2_no_score_context,
                            name_extractor=args.name_extractor,
                            hop0_retriever=hop0_retriever,
                            expansion_seed_query=args.expansion_seed_query,
                            expansion_retriever=expansion_retriever,
                            dense_expansion_text=getattr(args, "dense_expansion_text", "term"),
                        )
                        if args.mode == "local":
                            result["algorithm"] = "Local SAG2"
                            result["reranker_usage"] = result.pop("jev_usage")
                            result["jev_requests"] = 0
                            for step in result["trace"]:
                                if step["stage"] == "jev":
                                    step["stage"] = "reranker"
                            if args.rerank_protocol == "standard":
                                result["candidates"].sort(
                                    key=lambda c: (-c["jev_score"], -c["fusion_score"], c["id"])
                                )
                    # candidates / baseline 从 result 里摘出来，让 details 行不带整份
                    # 候选正文。
                    candidates = result.pop("candidates")
                    baseline_docs = result.pop("baseline")
                    retrieved = unique_documents(candidates, args.top_k)
                    baseline = unique_documents(baseline_docs, args.top_k)
                    gold = record["gold_docs"]
                    field = "full_doc"
                    row = {
                        "question_index": question_index,
                        "dataset_sample_id": record["id"],
                        "question": record["question"],
                        "retrieved_docs": [c["full_doc"] for c in retrieved],
                        "bm25_docs": [c["full_doc"] for c in baseline],
                        "retrieved_source_ids": [c["source_id"] for c in retrieved],
                        "metrics": recall_metrics(
                            gold, [c[field] for c in retrieved], args.k_list, prefix
                        )
                        if scored
                        else {},
                        "all_evidence_metrics": {
                            f"AllEvidence@{k}": int(set(gold) <= {c[field] for c in retrieved[:k]})
                            for k in args.k_list
                        }
                        if scored
                        else {},
                        "rank_metrics": rank_metrics(
                            gold, [c[field] for c in retrieved], args.k_list
                        )
                        if scored
                        else {},
                        "bm25_rank_metrics": rank_metrics(
                            gold, [c[field] for c in baseline], args.k_list
                        )
                        if scored
                        else {},
                        "bm25_metrics": recall_metrics(
                            gold, [c[field] for c in baseline], args.k_list, prefix
                        )
                        if scored
                        else {},
                        **result,
                    }
                    checkpoint.write(compact_json(row) + "\n")
                    checkpoint.flush()
                    by_id[record["id"]] = row
                    if len(by_id) % 10 == 0 or len(by_id) == len(selected):
                        print(
                            f"{name}: 已完成 {len(by_id)}/{len(selected)}，累计 {time.perf_counter() - started:.1f} 秒",
                            flush=True,
                        )

            async with asyncio.TaskGroup() as group:
                for _ in range(args.concurrency):
                    group.create_task(worker())
        ordered = [by_id[record["id"]] for record in selected]
        search_rows = [
            {
                key: row[key]
                for key in ("question_index", "dataset_sample_id", "question", "retrieved_docs")
            }
            for row in ordered
        ]
        write_json(output / "search_results.json", search_rows)
        write_json(
            output / "bm25_results.json",
            [
                {**row, "retrieved_docs": detail["bm25_docs"]}
                for row, detail in zip(search_rows, ordered)
            ],
        )
        usage_field = "reranker_usage" if args.mode == "local" else "jev_usage"
        summary = {
            "dataset": name,
            "status": "completed",
            "question_count": len(ordered),
            "document_count": index.document_count,
            "chunk_count": index.total,
            "metric_unit": unit,
            "metrics": {
                key: sum(row["metrics"][key] for row in ordered) / len(ordered)
                for key in ordered[0]["metrics"]
            },
            "bm25_metrics": {
                key: round(sum(row["bm25_metrics"][key] for row in ordered) / len(ordered), 4)
                for key in ordered[0]["bm25_metrics"]
            },
            "mean_query_ms": round(sum(row["elapsed_ms"] for row in ordered) / len(ordered)),
            "wall_seconds_this_invocation": round(time.perf_counter() - started, 3),
            "requests": sum(row[usage_field]["requests"] for row in ordered),
            "judgments": sum(row[usage_field].get("judgments", 0) for row in ordered),
            "input_tokens": sum(row[usage_field]["input_tokens"] for row in ordered),
            "output_tokens": sum(row[usage_field]["output_tokens"] for row in ordered),
            "total_tokens": sum(
                row[usage_field]["input_tokens"] + row[usage_field]["output_tokens"]
                for row in ordered
            ),
            ("actual_reranker_models" if args.mode == "local" else "actual_jev_models"): sorted(
                {
                    model
                    for row in ordered
                    for model in (
                        row[usage_field]["actual_models"]
                        if args.mode == "agentic"
                        else [batch["model"] for batch in row[usage_field]["batches"]]
                    )
                }
            ),
            "search_results": str(output / "search_results.json"),
        }
        summary["algorithm"] = config["algorithm"]
        if args.mode == "sag2":
            costs = [row[usage_field]["provider_cost_usd"] for row in ordered]
            summary["jev_provider_cost_usd"] = (
                sum(costs) if all(cost is not None for cost in costs) else None
            )
        if args.mode == "local":
            summary.update(
                jev_requests=0,
                model_api_requests=0,
                model_api_cost_usd=0,
                rerank_protocol=args.rerank_protocol,
            )
            if args.backend == "http":
                summary.update(
                    model_api_requests=summary["requests"],
                    model_api_cost_usd=None,
                    evidence_trimmed_rounds=sum(
                        1
                        for row in ordered
                        for batch in row[usage_field].get("batches", [])
                        if "evidence_dropped" in batch
                    ),
                )
        summary["all_evidence_metrics"] = (
            {
                f"AllEvidence@{k}": sum(
                    row["all_evidence_metrics"][f"AllEvidence@{k}"] for row in ordered
                )
                / len(ordered)
                for k in args.k_list
            }
            if scored
            else {}
        )
        for field, ranking in (("rank_metrics", "retrieved_docs"), ("bm25_rank_metrics", "bm25_docs")):
            # Old checkpoints contain both rankings. Score them against the
            # fingerprint-checked gold so every metric uses the same questions.
            if scored:
                for record, row in zip(selected, ordered):
                    if field not in row:
                        row[field] = rank_metrics(record["gold_docs"], row[ranking], args.k_list)
            summary[field] = (
                {
                    key: sum(row[field][key] for row in ordered) / len(ordered)
                    for key in ordered[0][field]
                }
                if scored
                else {}
            )
        if args.mode == "agentic":
            summary["search_calls"] = sum(row["search_calls"] for row in ordered)
            summary["llm_usage"] = {
                field: sum(row["llm_usage"][field] for row in ordered)
                for field in (
                    "requests",
                    "reused_requests",
                    "input_tokens",
                    "cached_input_tokens",
                    "cache_write_input_tokens",
                    "output_tokens",
                    "reasoning_output_tokens",
                )
            }
            for service in ("llm", "jev"):
                costs = [row[f"{service}_usage"]["provider_cost_usd"] for row in ordered]
                summary[f"{service}_provider_cost_usd"] = (
                    sum(costs) if all(c is not None for c in costs) else None
                )
        write_json(output / "metrics.json", summary)
        print(
            f"{name}: {summary['metrics']}"
            if scored
            else f"{name}: 不算 recall，评分用 run_sag2_postprocess.py",
            flush=True,
        )
        if summary.get("rank_metrics"):
            print(f"{name}: {summary['rank_metrics']}", flush=True)
        print(
            f"{name}: JEV 请求 {summary['requests']}，判断 {summary['judgments']}，"
            f"输入 {summary['input_tokens']} / 输出 {summary['output_tokens']} tokens",
            flush=True,
        )
        return summary
    finally:
        index.close()


async def run(args: argparse.Namespace) -> None:
    if args.scorer == "embedding" and args.mode != "sag2":
        raise ValueError("--scorer embedding 仅支持 --mode sag2")
    if args.scorer in ("qwen-chat", "qwen-rank") and args.mode != "sag2":
        raise ValueError("--scorer qwen-chat/qwen-rank 仅支持 --mode sag2")
    names = list(DATASETS) if args.datasets == ["all"] else list(dict.fromkeys(args.datasets))
    if "all" in names:
        raise ValueError("--datasets all must be used alone")
    if args.download:
        await download_missing(args, names)
    # Validate all file pairs before any billable model calls.
    for name in names:
        DatasetLoader(name, str(args.dataset_dir)).validate_source_pair()
    suite = (
        args.resume
        or args.output_dir
        or ROOT
        / "output"
        / "sag2"
        / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    )
    if not args.resume and suite.exists():
        raise ValueError(f"Output directory already exists: {suite}; use --resume to continue")
    if args.resume and not suite.is_dir():
        raise FileNotFoundError(f"Resume directory does not exist: {suite}")
    suite.mkdir(parents=True, exist_ok=True)
    load_dotenv(args.env_file)
    if args.mode == "agentic" and args.agentic_search in ("dense", "dense-dm"):
        settings = {
            "es_url": args.dense_es_url,
            "embedding_base_url": os.getenv("EMBEDDING_BASE_URL"),
            "embedding_model": args.embedding_model or os.getenv("EMBEDDING_MODEL_NAME"),
            "embedding_api_key": os.getenv("EMBEDDING_API_KEY"),
        }
        missing = [key for key, value in settings.items() if not value]
        if missing:
            raise ValueError(f"agentic dense 缺少配置：{', '.join(missing)}")
        args.dense_settings = settings
    if args.first_stage == "dense" or args.expansion_retrieval == "dense":
        es_host = os.getenv("ES_HOST")
        es_username = os.getenv("ES_USERNAME")
        es_password = os.getenv("ELASTIC_PASSWORD")
        embedding_base_url = os.getenv("EMBEDDING_BASE_URL")
        embedding_model = args.embedding_model or os.getenv("EMBEDDING_MODEL_NAME")
        embedding_api_key = os.getenv("EMBEDDING_API_KEY")
        missing = [
            name
            for name, value in (
                ("ES_HOST", es_host),
                ("ES_USERNAME", es_username),
                ("ELASTIC_PASSWORD", es_password),
                ("EMBEDDING_BASE_URL", embedding_base_url),
                ("EMBEDDING_MODEL_NAME", embedding_model),
                ("EMBEDDING_API_KEY", embedding_api_key),
            )
            if not value
        ]
        if missing:
            raise ValueError(f"dense 模式缺少环境变量：{', '.join(missing)}")
        if not args.es_data_source_id:
            raise ValueError("dense 模式需要 --es-data-source-id")
        args.dense_settings = {
            "es_host": es_host,
            "es_port": int(os.getenv("ES_PORT", "9200")),
            "es_scheme": os.getenv("ES_SCHEME", "http"),
            "es_index": args.es_index,
            "es_username": es_username,
            "es_password": es_password,
            "es_data_source_id": args.es_data_source_id,
            "embedding_base_url": embedding_base_url,
            "embedding_model": embedding_model,
            "embedding_api_key": embedding_api_key,
        }
    if args.scorer == "embedding":
        args.embedding_scorer_settings = resolve_embedding_scorer_settings(args)
    if args.scorer in ("qwen-chat", "qwen-rank"):
        args.qwen_scorer_settings = resolve_qwen_scorer_settings()
    resolve_env_defaults(args)
    if args.jev_concurrency < 1:
        raise ValueError("--jev-concurrency must be at least 1")
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("JEV_API_KEY", "")
    args.jev_api_key = api_key
    if args.mode == "agentic":
        args.llm_config = {
            "base_url": args.llm_base_url or os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"),
            "model": args.llm_model or os.getenv("LLM_MODEL", "Qwen3.6-35B-A3B-FP8"),
            "api": args.llm_api or os.getenv("LLM_API", "responses"),
            "reasoning_effort": args.reasoning_effort or os.getenv("LLM_REASONING_EFFORT", "high"),
        }
        args.llm_api_key = os.getenv(args.llm_api_key_env) or os.getenv("OPENAI_API_KEY", "")
        if args.llm_config["api"] not in ("responses", "chat"):
            raise ValueError("LLM_API must be responses or chat")
        if not args.index_only and not args.llm_api_key:
            raise ValueError(f"Set {args.llm_api_key_env} or OPENAI_API_KEY for agentic mode")
    if (
        not args.index_only
        and args.mode != "local"
        and not (args.mode == "agentic" and args.agentic_search in ("bm25", "dense"))
        and args.scorer != "embedding"
        and args.scorer not in ("qwen-chat", "qwen-rank")
        and not api_key
    ):
        raise ValueError("请设置 JEV_API_KEY（项目 .env、--env-file 或环境变量）")
    local_model = None
    if args.mode == "local" and not args.index_only and args.backend != "http":
        from local_reranker import LocalReranker

        local_model = LocalReranker(
            args.model_path, args.reranker, args.backend, args.device, args.batch_size
        )
        print(
            f"本地推理：{args.reranker} / {args.backend} / {local_model.device}，模型API请求为0",
            flush=True,
        )
    rerank_base_url = args.rerank_base_url or os.getenv("RERANK_BASE_URL")
    rerank_model = args.rerank_model or os.getenv(
        "RERANK_MODEL_NAME", "Qwen/Qwen3-Reranker-8B"
    )
    rerank_api_key = os.getenv("RERANK_API_KEY", "")
    summaries = []
    connector = aiohttp.TCPConnector(
        limit=args.concurrency,
        local_addr=(args.local_address, 0) if args.local_address else None,
    )
    async with aiohttp.ClientSession(
        connector=connector, timeout=aiohttp.ClientTimeout(total=args.timeout)
    ) as session:
        if args.mode == "local" and not args.index_only and args.backend == "http":
            from local_reranker import HttpReranker

            if not rerank_base_url:
                raise ValueError("--backend http 需要 --rerank-base-url 或 .env 里的 RERANK_BASE_URL")
            local_model = await HttpReranker.connect(
                session, rerank_base_url, rerank_model, rerank_api_key, args.concurrency
            )
            print(
                f"HTTP 评分：{rerank_model} @ {rerank_base_url}，"
                f"max_model_len={local_model.max_model_len}",
                flush=True,
            )
        if args.scorer == "embedding":
            from embedding_scorer import EmbeddingScorer

            client = EmbeddingScorer(
                session,
                args.embedding_scorer_settings["embedding_base_url"],
                args.embedding_scorer_settings["embedding_model"],
                args.embedding_scorer_settings["embedding_api_key"],
                max_concurrency=args.jev_concurrency,
            )
            print(
                f"embedding 打分：{args.embedding_scorer_settings['embedding_model']} "
                f"@ {args.embedding_scorer_settings['embedding_base_url']}",
                flush=True,
            )
        elif args.scorer in ("qwen-chat", "qwen-rank"):
            from qwen_chat_scorer import QwenChatScorer

            client = QwenChatScorer(
                session,
                args.qwen_scorer_settings["qwen_base_url"],
                args.qwen_scorer_settings["qwen_model"],
                args.qwen_scorer_settings["qwen_api_key"],
                mode="rank" if args.scorer == "qwen-rank" else "score",
            )
            print(
                f"{args.scorer} 打分：{args.qwen_scorer_settings['qwen_model']} "
                f"@ {args.qwen_scorer_settings['qwen_base_url']}",
                flush=True,
            )
        else:
            client = (
                local_model
                if args.mode == "local"
                else JevClient(
                    session,
                    args.jev_base_url,
                    args.jev_model,
                    api_key,
                    question_type=args.jev_question_type,
                    max_concurrency=args.jev_concurrency,
                )
            )
        for name in names:
            summaries.append(await run_dataset(name, args, client, suite))
            write_json(
                suite / "summary.json",
                {
                    "algorithm": {"sag2": "SAG2", "agentic": "Agentic SAG2", "local": "Local SAG2"}[
                        args.mode
                    ],
                    "datasets": summaries,
                },
            )
    print(f"结果目录：{suite}", flush=True)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    load_dotenv(args.env_file)
    resolve_env_defaults(args)
    if args.max_hops is None:
        args.max_hops = 1 if args.mode == "agentic" else 2
    for name in (
        "concurrency",
        "index_workers",
        "candidate_k",
        "seed_k",
        "expansion_term_limit",
        "top_k",
        "chunk_chars",
        "bge_body_tokens",
        "bge_content_tokens",
        "timeout",
        "max_tool_calls",
        "return_k",
        "batch_size",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.chunk_chars < 2:
        parser.error("--chunk-chars must be at least 2")
    if args.bge_overlap_tokens < 0:
        parser.error("--bge-overlap-tokens must not be negative")
    if args.bge_overlap_tokens >= args.bge_body_tokens:
        parser.error("--bge-overlap-tokens must be smaller than --bge-body-tokens")
    if args.bge_content_tokens < args.bge_body_tokens:
        parser.error("--bge-content-tokens must be at least --bge-body-tokens")
    if (
        not 0 <= args.max_hops <= 4
        or args.offset < 0
        or (args.limit is not None and args.limit <= 0)
    ):
        parser.error("max-hops must be 0-4; offset must be nonnegative; limit must be positive")
    if args.mode == "agentic" and not 5 <= args.top_k <= args.return_k <= args.candidate_k:
        parser.error("agentic mode requires 5 <= top-k <= return-k <= candidate-k")
    if args.mode == "local" and not args.index_only and args.model_path is None and args.backend != "http":
        parser.error("local mode requires --model-path")
    if args.backend == "http" and args.mode != "local":
        parser.error("--backend http requires --mode local")
    if args.backend == "http" and args.reranker != "qwen":
        parser.error("--backend http requires --reranker qwen")
    if args.agentic_search != "sag2" and args.mode != "agentic":
        parser.error("--agentic-search 仅支持 --mode agentic")
    if args.agentic_search in ("bm25-dm", "dense-dm") and args.max_hops != 0:
        parser.error("--agentic-search bm25-dm / dense-dm 需显式 --max-hops 0（只打一次分，不扩展）")
    if args.agentic_search in ("dense", "dense-dm") and args.chunk_policy != ONE_PASSAGE_CHUNK_POLICY:
        parser.error("agentic dense 工具读 one-passage 的 ES 索引，需 --chunk-policy one-passage")
    if args.mode == "local" and args.backend == "mlx" and args.reranker != "jina":
        parser.error("--backend mlx requires --reranker jina")
    if args.first_stage == "dense" and args.mode != "sag2":
        parser.error("--first-stage dense 仅支持 --mode sag2")
    if args.expansion_seed_query and args.mode != "sag2":
        parser.error("--expansion-seed-query 仅支持 --mode sag2")
    if args.expansion_seed_query and args.first_stage == "dense":
        parser.error("--expansion-seed-query 与 --first-stage dense 不能同时用")
    if args.expansion_retrieval == "dense" and args.mode != "sag2":
        parser.error("--expansion-retrieval dense 仅支持 --mode sag2")
    if args.expansion_seed_query and args.expansion_retrieval == "dense":
        parser.error("--expansion-seed-query 与 --expansion-retrieval dense 不能同时用")
    if args.dense_expansion_text != "term" and args.expansion_retrieval != "dense":
        parser.error("--dense-expansion-text 仅在 --expansion-retrieval dense 时可用")
    if args.rerank_protocol == "standard" and (args.mode != "local" or args.max_hops != 0):
        parser.error("standard reranking requires --mode local --expansions 0")
    if args.seed_k > args.candidate_k or args.top_k > args.candidate_k:
        parser.error("seed-k and top-k cannot exceed candidate-k")
    if not args.k_list or min(args.k_list) <= 0 or max(args.k_list) > args.top_k:
        parser.error("k-list values must be positive and cannot exceed top-k")
    if args.resume and args.output_dir:
        parser.error("--resume and --output-dir cannot be used together")
    if args.scorer == "embedding":
        if args.mode != "sag2":
            parser.error("--scorer embedding 仅支持 --mode sag2")
        overridden = [
            f"--{name.replace('_', '-')}"
            for name in (
                "jev_question_type",
                "jev_payload_style",
                "jev_instruction_style",
                "jev_criterion",
                "hop2_no_score_context",
                "hop2_no_rescore_history",
            )
            if getattr(args, name) != parser.get_default(name)
        ]
        if overridden:
            parser.error(f"--scorer embedding 不接受 JEV 判分参数：{', '.join(overridden)}")
    if args.scorer in ("qwen-chat", "qwen-rank"):
        if args.mode != "sag2":
            parser.error("--scorer qwen-chat/qwen-rank 仅支持 --mode sag2")
        overridden = [
            f"--{name.replace('_', '-')}"
            for name in (
                "jev_question_type",
                "jev_payload_style",
                "jev_instruction_style",
                "jev_criterion",
                "hop2_no_score_context",
                "hop2_no_rescore_history",
            )
            if getattr(args, name) != parser.get_default(name)
        ]
        if overridden:
            parser.error(f"--scorer {args.scorer} 不接受 JEV 判分参数：{', '.join(overridden)}")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
