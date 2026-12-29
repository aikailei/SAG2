"""把 BM25-Wins-at-Scale 的语料（parquet 的 text 列）落成 SAG2 能建索引的目录，并核对块数。

做三件事：

1. 按冻结顺序（bedrock + ocean）读 parquet（sha256 必须等于论文固定值），把每篇文档写成
   ``<out-dir>/documents/<dsid>__<slug>.txt``；文件名沿用官方 EnterpriseRAG-Bench 目录的
   （SAG2 从文件名取标题），正文换成 parquet 的 text。两个脚手架文档按论文做法 strip 后写到 ``<out-dir>/scaffolds/``。
2. 用 chunking_wang.count_chunks（1,200 个 o200k token、重叠 100）数每档块数，必须等于
   ``reference_checks.json`` 的 ``reference_N_chunks``；同时核对 parquet 的 token_len。
3. 为每档写 ``<out-dir>/tiers/<N>/documents.jsonl``（dsid、path、sha256）和 ``tier.json``，
   供 ``build_enterprise_index.py --documents-jsonl ... --dataset-dir <out-dir>`` 使用。

``--dataset-dir`` 是官方 EnterpriseRAG-Bench 目录（``documents/``、``scaffolds/``、``questions.jsonl``）：
文件名（标题来源）取自 ``documents/<dsid>__<slug>.txt``；个别 dsid 在官方目录里有两个文件时，取正文
（parquet text 去掉首行标题）与 parquet text 一致的那个。questions.jsonl 以软链接放进 out-dir。

注意：SAG2 的 CorpusIndex 会跳过「标题加正文完全相同」的重复文档（1,144 档 1 篇），
所以 SAG2 索引块数可能比 reference_N_chunks 少这几篇的块数；BM25 一侧不去重。
本脚本只核对去重前的块数，重复文档数在 tier.json 里单独记 duplicate_documents。
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401
from chunking_wang import count_chunks, encoder  # noqa: E402

CORPUS_SHA256 = "41d8191e44616227a9be173a6e4a09340b873a07a8f03e3f283ecbde85547cd6"
SCAFFOLDS = ("__scaffold_company_overview", "__scaffold_initiatives")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(item):
    dsid, text, token_len = item
    tokens = len(encoder().encode(text, disallowed_special=()))
    if token_len is not None and tokens != token_len:
        return dsid, None, f"token_len {tokens} != parquet {token_len}"
    return dsid, count_chunks(text), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-meta", type=Path, required=True, help="enterprise_corpus_meta.parquet")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="官方 EnterpriseRAG-Bench 目录（documents/、scaffolds/、questions.jsonl）")
    parser.add_argument("--frozen-dir", type=Path, default=ROOT / "datasets" / "enterprise_frozen")
    parser.add_argument("--out-dir", type=Path, required=True, help="新数据集目录，例如 datasets/EnterpriseRAG-Wang")
    parser.add_argument("--tier", type=int, action="append", default=None, help="只写这些档（默认九档）")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    nine = [1144, 2254, 6980, 21614, 42587, 66932, 131876, 259837, 511959]
    tiers = sorted(args.tier or nine)
    if file_sha256(args.corpus_meta) != CORPUS_SHA256:
        raise ValueError("corpus parquet sha256 与论文固定值不一致")

    bedrock = [x for x in (args.frozen_dir / "bedrock_dsids.txt").read_text().split() if x]
    with gzip.open(args.frozen_dir / "ocean_order.txt.gz", "rt") as stream:
        ocean = [x for x in stream.read().split() if x]
    reference = {r["N_docs"]: r for r in json.loads((args.frozen_dir / "reference_checks.json").read_text())}
    unknown = set(tiers) - set(reference)
    if unknown:
        raise ValueError(f"不是冻结档位: {sorted(unknown)}")
    order = bedrock + ocean[: max(tiers) - len(bedrock)]
    wanted = set(order)

    documents_dir = args.out_dir / "documents"
    scaffolds_dir = args.out_dir / "scaffolds"
    documents_dir.mkdir(parents=True, exist_ok=True)
    scaffolds_dir.mkdir(parents=True, exist_ok=True)

    # 1. 读 parquet
    texts = {}
    for batch in pq.ParquetFile(args.corpus_meta).iter_batches(
        batch_size=2048, columns=["dsid", "token_len", "text"]
    ):
        for row in batch.to_pylist():
            if row["dsid"] in wanted:
                if row["dsid"] in texts:
                    raise ValueError(f"parquet 里 {row['dsid']} 重复")
                texts[row["dsid"]] = (row["text"], row["token_len"])
    # 文件名（标题来源）：官方 documents/<dsid>__<slug>.txt。
    candidates = {}
    for path in sorted((args.dataset_dir / "documents").glob("*.txt")):
        candidates.setdefault(path.name.split("__", 1)[0], []).append(path)
    missing = wanted - set(candidates) - set(SCAFFOLDS)
    if missing:
        raise ValueError(f"官方 documents/ 缺 {len(missing)} 个 dsid，例如 {sorted(missing)[:3]}")
    names = {}
    for dsid in SCAFFOLDS:
        matches = sorted((args.dataset_dir / "scaffolds").glob(f"{dsid}__*.txt"))
        if len(matches) != 1:
            raise ValueError(f"官方 scaffolds/ 里 {dsid} 应有 1 个文件，实际 {len(matches)}")
        names[dsid] = matches[0].name
    for dsid in wanted - set(SCAFFOLDS):
        paths = candidates[dsid]
        if len(paths) > 1:
            # 官方目录里少数 dsid 有两个文件；取正文（parquet text 去掉首行标题）一致的那个。
            body = texts[dsid][0].split("\n", 1)[1].strip()
            paths = [p for p in paths if p.read_text(encoding="utf-8").strip() == body]
            if len(paths) != 1:
                raise ValueError(f"{dsid}: 官方 documents/ 有多个候选文件，按正文无法唯一确定")
        names[dsid] = paths[0].name
    for dsid in SCAFFOLDS:
        original = args.dataset_dir / "scaffolds" / names[dsid]
        texts[dsid] = (original.read_text(encoding="utf-8").strip(), None)
    lacking = wanted - set(texts)
    if lacking:
        raise ValueError(f"parquet 缺 {len(lacking)} 个 dsid")
    print(f"parquet: {len(texts):,} 篇", flush=True)

    # 2. 数块数并核对 token_len
    counts, problems = {}, []
    with ProcessPoolExecutor(args.workers) as pool:
        items = ((d, texts[d][0], texts[d][1]) for d in order)
        for position, (dsid, count, problem) in enumerate(pool.map(measure, items, chunksize=256)):
            if problem:
                problems.append((dsid, problem))
            counts[dsid] = count
            if (position + 1) % 50000 == 0:
                print(f"counted {position + 1:,}/{len(order):,}", flush=True)
    if problems:
        raise ValueError(f"{len(problems)} 篇 token_len 对不上，例如 {problems[:3]}")

    # 3. 写文件与清单
    rows = {}
    for dsid in order:
        text = texts[dsid][0]
        if dsid in SCAFFOLDS:
            target = scaffolds_dir / names[dsid]
            rel = f"../scaffolds/{target.name}"
        else:
            target = documents_dir / names[dsid]
            rel = target.name
        raw = text.encode("utf-8")
        target.write_bytes(raw)
        rows[dsid] = {"dsid": dsid, "path": rel, "sha256": hashlib.sha256(raw).hexdigest()}
    questions = args.out_dir / "questions.jsonl"
    if not questions.exists():
        os.symlink((args.dataset_dir / "questions.jsonl").resolve(), questions)

    for tier in tiers:
        ids = order[:tier]
        chunks = sum(counts[d] for d in ids)
        expected = reference[tier]["reference_N_chunks"]
        if chunks != expected:
            raise ValueError(f"tier {tier}: {chunks} 块 != 论文 reference {expected}")
        order_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        if order_hash != reference[tier]["order_sha256"]:
            raise ValueError(f"tier {tier}: 顺序哈希与 reference 不一致")
        shas = [rows[d]["sha256"] for d in ids]
        tier_dir = args.out_dir / "tiers" / str(tier)
        tier_dir.mkdir(parents=True, exist_ok=True)
        with (tier_dir / "documents.jsonl").open("w") as stream:
            for dsid in ids:
                stream.write(json.dumps(rows[dsid], separators=(",", ":")) + "\n")
        (tier_dir / "tier.json").write_text(
            json.dumps(
                {
                    "tier_size": tier,
                    "documents": len(ids),
                    "reference_N_chunks": expected,
                    "chunks": chunks,
                    "duplicate_documents": len(shas) - len(set(shas)),
                    "order_sha256": order_hash,
                    "chunk_policy": "wang-o200k-1200-100",
                    "corpus_parquet_sha256": CORPUS_SHA256,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"tier {tier}: {len(ids):,} 篇, {chunks:,} 块 == reference ✓", flush=True)


if __name__ == "__main__":
    main()
