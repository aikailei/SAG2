#!/usr/bin/env python3
"""BGE-Large-EN-v1.5 稠密检索基线：向量写入 Elasticsearch（索引名 bge-large-onepassage-<dataset>），再从 ES 精确检索。

切分：one-passage —— 每条语料就是一个检索单元，文本 = "标题\\n正文"
（benchmark_data.DatasetLoader.get_docs()，只做完全相同文本的去重，不按字符切块）。
与 SAG2 主表同一份 dataset/、同一套 gold_docs 匹配，Recall@k / AE@k 口径一致。

每个数据集一个索引：
    bge-large-onepassage-musique
    bge-large-onepassage-2wikimultihopqa
    bge-large-onepassage-hotpotqa

检索：ES script_score + cosineSimilarity，对索引内全部段落算精确余弦（不是 HNSW 近似），取前 10。
同时用本地缓存向量做一遍 numpy 精确检索作交叉校验，重合率写进 metrics.json。

    uv run --no-sync python experiments/main_results/bge_es_retrieval.py --datasets musique --limit 20   # 冒烟
    uv run --no-sync python experiments/main_results/bge_es_retrieval.py                              # 三个数据集

输出 output/sag2/main-table-bge-es/<dataset>/：
  config.json、metrics.json、details.jsonl、search_results.json（供 reader 算 EM/F1）、
  corpus_emb.npy / question_emb.npy（向量缓存，重跑不重复编码）。
读仓库根 .env 的 EMBEDDING_BASE_URL / EMBEDDING_MODEL_NAME / EMBEDDING_API_KEY。ES 默认无鉴权。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401
from benchmark_data import DatasetLoader  # noqa: E402
from bge_embedder import Embedder, cached, sha  # noqa: E402

DATASETS = ("musique", "2wikimultihopqa", "hotpotqa")
KS = (1, 2, 5, 10)
MODEL = "text-embedding-bge-large-en-v1.5"
DIM = 1024


# --------------------------------------------------------------------------- ES


class ES:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def call(self, method: str, path: str, body=None, ndjson: str | None = None, timeout: int = 300):
        headers, data = {}, None
        if ndjson is not None:
            data, headers["Content-Type"] = ndjson.encode(), "application/x-ndjson"
        elif body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw)
            except ValueError:
                return e.code, {"raw": raw.decode(errors="replace")[:500]}

    def ok(self, method: str, path: str, **kw) -> dict:
        status, out = self.call(method, path, **kw)
        if status >= 300:
            raise RuntimeError(f"ES {method} {path} -> {status}: {json.dumps(out)[:800]}")
        return out


def guard(index: str) -> None:
    if not index.startswith("bge-large-onepassage-"):
        raise SystemExit(f"拒绝操作 {index}：只允许写 bge-large-onepassage- 开头的索引")


def index_name(dataset: str) -> str:
    return f"bge-large-onepassage-{dataset}"


def ensure_index(es: ES, index: str, docs: list[str], doc_vecs: np.ndarray, meta: dict, args) -> str:
    """建索引并灌入全部段落；已存在且内容一致就复用。返回 'reused' / 'uploaded'。"""
    guard(index)
    status, mapping = es.call("GET", f"/{index}/_mapping")
    if status == 200:
        old = mapping[index]["mappings"].get("_meta", {})
        count = es.ok("GET", f"/{index}/_count")["count"]
        same = all(old.get(k) == meta[k] for k in ("model", "chunk_policy", "corpus_sha256", "doc_count"))
        if same and count == len(docs) and not args.recreate:
            print(f"  [{index}] 已存在且一致（{count} 条），复用")
            return "reused"
        if not args.recreate:
            raise SystemExit(
                f"{index} 已存在但与本次不一致（count={count}, meta={old}）；确认后加 --recreate 重建"
            )
        print(f"  [{index}] --recreate：删除旧索引")
        es.ok("DELETE", f"/{index}")

    es.ok(
        "PUT",
        f"/{index}",
        body={
            "settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"},
            "mappings": {
                "_meta": meta,
                "dynamic": "strict",
                "properties": {
                    "dataset": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "doc_index": {"type": "integer"},
                    "title": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 1024}}},
                    "text": {"type": "text"},
                    "passage": {"type": "text", "index": False},
                    "passage_sha256": {"type": "keyword"},
                    "chunk_policy": {"type": "keyword"},
                    "embedding": {"type": "dense_vector", "dims": DIM, "index": True, "similarity": "cosine"},
                },
            },
        },
    )
    dataset = meta["dataset"]
    total = len(docs)
    for start in range(0, total, args.bulk_size):
        lines = []
        for i in range(start, min(start + args.bulk_size, total)):
            title, _, text = docs[i].partition("\n")
            doc_id = f"{dataset}-{i:06d}"
            lines.append(json.dumps({"index": {"_index": index, "_id": doc_id}}))
            lines.append(
                json.dumps(
                    {
                        "dataset": dataset,
                        "doc_id": doc_id,
                        "doc_index": i,
                        "title": title,
                        "text": text,
                        "passage": docs[i],
                        "passage_sha256": hashlib.sha256(docs[i].encode()).hexdigest(),
                        "chunk_policy": "one-passage",
                        "embedding": doc_vecs[i].tolist(),
                    },
                    ensure_ascii=False,
                )
            )
        out = es.ok("POST", "/_bulk", ndjson="\n".join(lines) + "\n")
        if out.get("errors"):
            bad = next(it for it in out["items"] if it["index"].get("error"))
            raise RuntimeError(f"bulk 写入失败：{json.dumps(bad)[:800]}")
        done = min(start + args.bulk_size, total)
        if (start // args.bulk_size) % 10 == 0 or done == total:
            print(f"  [{index}] 写入 {done}/{total}", flush=True)
    es.ok("PUT", f"/{index}/_settings", body={"index": {"refresh_interval": "1s"}})
    es.ok("POST", f"/{index}/_refresh")
    count = es.ok("GET", f"/{index}/_count")["count"]
    if count != total:
        raise RuntimeError(f"{index} 条数 {count} != 段落数 {total}")
    return "uploaded"


def verify_sample(es: ES, index: str, docs: list[str], doc_vecs: np.ndarray, n: int = 5) -> None:
    """抽几条回读：原文逐字相同、向量余弦≈1。"""
    for i in random.Random(0).sample(range(len(docs)), min(n, len(docs))):
        src = es.ok("GET", f"/{index}/_doc/{_doc_id(index, i)}")["_source"]
        assert src["passage"] == docs[i], f"{index} doc {i} 原文不一致"
        v = np.asarray(src["embedding"], dtype=np.float32)
        cos = float(v @ doc_vecs[i] / np.linalg.norm(v))
        assert cos > 0.99999, f"{index} doc {i} 向量回读余弦 {cos}"
    print(f"  [{index}] 抽查 {min(n, len(docs))} 条：原文一致、向量一致")


def _doc_id(index: str, i: int) -> str:
    dataset = index[len("bge-large-onepassage-") :]
    return f"{dataset}-{i:06d}"


def es_search(es: ES, index: str, q_vecs: np.ndarray, k: int, batch: int) -> tuple[list[list[int]], list[list[float]]]:
    ids, scores = [], []
    for start in range(0, len(q_vecs), batch):
        lines = []
        for v in q_vecs[start : start + batch]:
            lines.append(json.dumps({"index": index}))
            lines.append(
                json.dumps(
                    {
                        "size": k,
                        "_source": ["doc_index"],
                        "query": {
                            "script_score": {
                                "query": {"match_all": {}},
                                "script": {
                                    "source": "cosineSimilarity(params.q, 'embedding') + 1.0",
                                    "params": {"q": v.tolist()},
                                },
                            }
                        },
                    }
                )
            )
        out = es.ok("POST", "/_msearch", ndjson="\n".join(lines) + "\n")
        for resp in out["responses"]:
            if "error" in resp:
                raise RuntimeError(f"ES 检索失败：{json.dumps(resp['error'])[:800]}")
            hits = resp["hits"]["hits"]
            ids.append([h["_source"]["doc_index"] for h in hits])
            scores.append([h["_score"] - 1.0 for h in hits])
    return ids, scores


# --------------------------------------------------------------------------- run


def run(name: str, args, es: ES, embed: Embedder) -> dict:
    started = time.perf_counter()
    loader = DatasetLoader(name, str(args.dataset_dir))
    loader.validate_source_pair()
    docs = loader.get_docs()  # one-passage：每条语料一个单元，只去完全重复
    records = loader.get_question_records()
    records = records[args.offset : None if args.limit is None else args.offset + args.limit]
    out = args.output_dir / name
    out.mkdir(parents=True, exist_ok=True)
    index = index_name(name)
    print(f"== {name}: {len(docs)} 段（one-passage）, {len(records)} 题, 索引 {index}", flush=True)

    corpus_dir = (args.corpus_cache_dir / name) if args.corpus_cache_dir else out
    doc_vecs = cached(corpus_dir / "corpus_emb.npy", docs, embed, f"{name} 语料", MODEL)
    questions = [r["question"] for r in records]
    # BGE 官方检索用法：query 加 instruction 前缀，passage 不加
    q_vecs = cached(out / "question_emb.npy", [args.query_prefix + q for q in questions], embed, f"{name} 问题", MODEL)
    assert doc_vecs.shape == (len(docs), DIM) and q_vecs.shape[1] == DIM, (doc_vecs.shape, q_vecs.shape)

    meta = {
        "dataset": name,
        "model": MODEL,
        "dims": DIM,
        "chunk_policy": "one-passage",
        "passage_text": "title.strip() + '\\n' + text (DatasetLoader.get_docs, exact-duplicate dedup only)",
        "embedding_truncate_prompt_tokens": embed.truncate,
        "embedding_truncation": "server-side, keep first 512 tokens (right truncation); passage text itself is NOT split",
        "corpus_sha256": sha(docs),
        "doc_count": len(docs),
        "script": "experiments/main_results/bge_es_retrieval.py",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    index_action = ensure_index(es, index, docs, doc_vecs, meta, args)
    verify_sample(es, index, docs, doc_vecs)

    k = max(KS)
    top_ids, top_scores = es_search(es, index, q_vecs, k, args.search_batch)

    # 交叉校验：本地 numpy 精确余弦
    np_top = np.argsort(-(q_vecs @ doc_vecs.T), axis=1, kind="stable")[:, :k]
    overlap = float(np.mean([len(set(a) & set(b.tolist())) / k for a, b in zip(top_ids, np_top)]))
    identical = float(np.mean([list(a) == b.tolist() for a, b in zip(top_ids, np_top)]))

    rows, results = [], []
    sums, ae = dict.fromkeys(KS, 0.0), dict.fromkeys(KS, 0.0)
    for qi, (record, idx, sc) in enumerate(zip(records, top_ids, top_scores)):
        retrieved = [docs[j] for j in idx]
        gold = set(record["gold_docs"])
        rec = {f"Recall@{kk}": len(gold & set(retrieved[:kk])) / len(gold) for kk in KS}
        all_ev = {f"AllEvidence@{kk}": int(gold <= set(retrieved[:kk])) for kk in KS}
        for kk in KS:
            sums[kk] += rec[f"Recall@{kk}"]
            ae[kk] += all_ev[f"AllEvidence@{kk}"]
        base = {
            "question_index": args.offset + qi,
            "dataset_sample_id": record["id"],
            "question": record["question"],
            "retrieved_docs": retrieved,
        }
        results.append(base)
        rows.append(
            {
                **base,
                "retrieved_doc_ids": [f"{name}-{j:06d}" for j in idx],
                "retrieved_scores": [round(float(s), 6) for s in sc],
                "metrics": rec,
                "all_evidence_metrics": all_ev,
            }
        )
    with (out / "details.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "search_results.json").write_text(json.dumps(results, ensure_ascii=False))

    n = len(rows)
    metrics = {
        "dataset": name,
        # 冒烟（--limit/--offset）不标 completed：部分结果不是全量
        "status": "completed" if args.limit is None and args.offset == 0 else "partial",
        "algorithm": "BGE-dense-exact-es",
        "question_count": n,
        "document_count": len(docs),
        "chunk_count": len(docs),
        "metric_unit": "passage",
        "metrics": {f"Recall@{kk}": sums[kk] / n for kk in KS},
        "all_evidence_metrics": {f"AllEvidence@{kk}": ae[kk] / n for kk in KS},
        "es_index": index,
        "es_index_action": index_action,
        "numpy_top10_overlap": overlap,
        "numpy_top10_identical_order_rate": identical,
        "embedding_requests": embed.requests,
        "embedding_prompt_tokens": embed.tokens,
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=4))
    (out / "config.json").write_text(
        json.dumps(
            {
                **meta,
                "algorithm": "BGE-dense-exact-es",
                "es_url": es.url,
                "es_index": index,
                "embedding_base_url": embed.url,
                "query_text": "query_prefix + question.strip()",
                "query_prefix": args.query_prefix,
                "similarity": "ES script_score cosineSimilarity over all docs (exact, no HNSW/kNN)",
                "top_k": k,
                "k_list": list(KS),
                "offset": args.offset,
                "limit": args.limit,
                "batch_size": args.batch_size,
                "workers": args.workers,
                "bulk_size": args.bulk_size,
                "search_batch": args.search_batch,
                "questions_sha256": sha(questions),
            },
            ensure_ascii=False,
            indent=4,
        )
    )
    m = metrics["metrics"]
    print(
        f"  {name}: R@1 {100*m['Recall@1']:.2f}  R@2 {100*m['Recall@2']:.2f}  R@5 {100*m['Recall@5']:.2f}  "
        f"R@10 {100*m['Recall@10']:.2f}  AE@10 {100*metrics['all_evidence_metrics']['AllEvidence@10']:.2f}  "
        f"| ES vs numpy top10 重合 {100*overlap:.2f}%、顺序完全一致 {100*identical:.1f}%  ({metrics['wall_seconds']} s)",
        flush=True,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/sag2/main-table-bge-es")
    parser.add_argument("--es-url", default="http://localhost:9200")
    parser.add_argument("--recreate", action="store_true", help="删除并重建本数据集的索引")
    parser.add_argument(
        "--query-prefix",
        default="",
        help="query 前缀；BGE 官方检索指令为 'Represent this sentence for searching relevant passages: '（默认不加）",
    )
    parser.add_argument(
        "--corpus-cache-dir",
        type=Path,
        help="从这个目录的 <dataset>/corpus_emb.npy 读语料向量缓存（换 output-dir 时复用，免得重编码语料）",
    )
    parser.add_argument("--limit", type=int, help="只评前 N 题（冒烟用）；语料仍全量编码、全量入库")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32, help="每个 embedding 请求的文本数")
    parser.add_argument("--workers", type=int, default=4, help="并发 embedding 请求数")
    parser.add_argument("--bulk-size", type=int, default=200, help="每个 ES _bulk 请求的文档数")
    parser.add_argument("--search-batch", type=int, default=50, help="每个 ES _msearch 请求的问题数")
    args = parser.parse_args()
    if not args.output_dir.is_absolute():
        args.output_dir = ROOT / args.output_dir

    load_dotenv(ROOT / ".env")
    base = os.getenv("EMBEDDING_BASE_URL", "")
    model = os.getenv("EMBEDDING_MODEL_NAME", "")
    key = os.getenv("EMBEDDING_API_KEY", "")
    if not (base.startswith("http") and base.rstrip("/").endswith("/v1")):
        raise SystemExit("EMBEDDING_BASE_URL 应形如 http://host:port/v1")
    if model != MODEL:
        raise SystemExit(f"EMBEDDING_MODEL_NAME={model!r}，应为 {MODEL}")
    if not key:
        raise SystemExit("缺少 EMBEDDING_API_KEY")

    es = ES(args.es_url)
    ver = es.ok("GET", "/")["version"]["number"]
    embed = Embedder(base, model, key, args.batch_size, args.workers)
    print(
        f"model={model}  embedding={base}  es={args.es_url} (v{ver})  batch={args.batch_size}  "
        f"workers={args.workers}  output={args.output_dir}"
    )
    for name in args.datasets:
        run(name, args, es, embed)


if __name__ == "__main__":
    main()
