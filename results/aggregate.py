"""Figure 3 / Table 6 summary table: 逐档读 run_enterprise_scaling.py 的输出，生成论文表格和完整明细。

论文表列：Documents | Build (s) | Judgments | R@5 SAG2 | R@5 BM25
- Documents  = 档位大小（tier.json 的 documents；实际进索引的篇数另列 indexed_documents）
- Build (s)  = index/summary.json 的 build_seconds
- Judgments  = evaluation（470 题）+ evaluation_unlabeled（30 题）的 jev.judgments 之和，即 500 题；
               1,144 档 166,316 = 470 题 156,359 + 30 题，口径相同
- R@5 SAG2   = evaluation/summary.json overall Recall@5 ×100（--unit chunk：前 5 片段覆盖的 gold 文档比例）
- R@5 BM25   = evaluation_paper_bm25/summary.json 的 doc_recall（Wang 的 BM25，同口径）

明细 CSV 另含：同索引 BM25（SAG2 第 0 跳，SQLite FTS，不是 Wang 的 BM25）、JEV 请求/token/费用、
两边 combined/correctness/completeness、每档完成情况。任何一档不完整都会在 status 列标出，不会静默。

用法（在 sag2/ 下）：
    .venv/bin/python results/aggregate.py --root output/enterprise-wang/tiers \
        --wang-dir datasets/EnterpriseRAG-Wang --out-dir output/enterprise-wang/figure3
冒烟目录也能跑（--root output/enterprise-wang/tiers-smoke），此时没有 unlabeled，Judgments 只算已跑的题。
"""

import argparse
import csv
import json
from pathlib import Path

NINE = [1144, 2254, 6980, 21614, 42587, 66932, 131876, 259837, 511959]
EXPECTED = {"evaluation": 470, "evaluation_unlabeled": 30, "combined": 500}


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def pct(value):
    return None if value is None else round(100.0 * value, 2)


def collect(tier, tier_dir, wang_dir):
    notes = []
    row = {"tier": tier}

    tier_json = load(wang_dir / "tiers" / str(tier) / "tier.json")
    row["documents"] = tier_json["documents"] if tier_json else tier
    row["reference_chunks"] = tier_json["reference_N_chunks"] if tier_json else None

    index = load(tier_dir / "index" / "summary.json")
    if index is None or index.get("status") != "complete":
        notes.append("index 未完成")
        index = index or {}
    row["indexed_documents"] = index.get("indexed_documents")
    row["index_chunks"] = index.get("index_chunks")
    row["duplicates_skipped"] = index.get("duplicate_full_documents_skipped")
    missing = index.get("missing_gold_source_ids")
    row["missing_gold"] = None if missing is None else len(missing)
    if missing:
        notes.append(f"漏 gold {len(missing)}")
    row["build_seconds"] = index.get("build_seconds")
    row["index_mb"] = round(index["index_bytes"] / 2**20, 1) if index.get("index_bytes") else None

    totals = {"requests": 0, "judgments": 0, "input_tokens": 0, "output_tokens": 0}
    cost, questions = 0.0, 0
    models = set()
    for name in ("evaluation", "evaluation_unlabeled"):
        data = load(tier_dir / name / "summary.json")
        if data is None:
            notes.append(f"缺 {name}")
            row[f"{name}_completed"] = 0
            continue
        done = data.get("completed", 0)
        row[f"{name}_completed"] = done
        if data.get("phase") != "complete":
            notes.append(f"{name} {data.get('phase')}")
        if done < EXPECTED[name]:
            notes.append(f"{name} {done}/{EXPECTED[name]}")
        if data.get("failed"):
            notes.append(f"{name} failed {data['failed']}")
        for key in totals:
            totals[key] += (data.get("jev") or {}).get(key) or 0
        cost += data.get("reported_cost_usd") or 0.0
        questions += done
        models.update(data.get("actual_models") or [])
        if name == "evaluation":
            recall = data["by_category"]["overall"]["recall"]
            row["sag2_R@5"] = pct(recall["sag2"]["Recall@5"])
            row["sag2_R@10"] = pct(recall["sag2"]["Recall@10"])
            row["sameindex_bm25_R@5"] = pct(recall["bm25"]["Recall@5"])
            row["judgments_eval"] = (data.get("jev") or {}).get("judgments")
    row["judgments"] = totals["judgments"]
    row["jev_requests"] = totals["requests"]
    row["questions_retrieved"] = questions
    row["requests_per_question"] = round(totals["requests"] / questions, 2) if questions else None
    row["input_tokens_per_request"] = round(totals["input_tokens"] / totals["requests"]) if totals["requests"] else None
    row["input_tokens"] = totals["input_tokens"]
    row["output_tokens"] = totals["output_tokens"]
    row["jev_cost_usd"] = round(cost, 4)
    row["models"] = ",".join(sorted(models))
    if models and models != {"typesafe/jev-1.14-20261014"}:
        notes.append(f"JEV 模型 {sorted(models)}")

    bm25 = load(tier_dir / "evaluation_paper_bm25" / "summary.json")
    row["bm25_R@5"] = bm25["doc_recall"] if bm25 else None
    if bm25 is None:
        notes.append("缺 paper BM25")

    for method, name in (("sag2", "sag2_k5"), ("bm25", "paper_bm25_k5")):
        data = load(tier_dir / "combined" / name / "summary.json")
        if data is None:
            notes.append(f"缺 combined {method}")
            continue
        overall = data["overall"]
        if overall["n"] < EXPECTED["combined"]:
            notes.append(f"combined {method} {overall['n']}/500")
        if data.get("judge_model") != "gpt-5.4":
            notes.append(f"{method} judge={data.get('judge_model')}")
        row[f"{method}_combined"] = overall["combined"]
        row[f"{method}_correctness"] = overall["correctness"]
        row[f"{method}_completeness"] = overall["completeness"]
        row[f"{method}_combined_n"] = overall["n"]
        row["reader_model"] = data.get("reader_model")
        row["judge_model"] = data.get("judge_model")

    row["status"] = "ok" if not notes else "; ".join(notes)
    return row


def fmt(value, digits=2):
    if value is None:
        return "--"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="output/enterprise-wang/tiers（或 tiers-smoke）")
    parser.add_argument("--wang-dir", type=Path, required=True, help="datasets/EnterpriseRAG-Wang")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tier", type=int, action="append", default=None, help="只汇总这些档（默认九档里存在的）")
    args = parser.parse_args()

    tiers = args.tier or [t for t in NINE if (args.root / str(t)).is_dir()]
    rows = [collect(t, args.root / str(t), args.wang_dir) for t in tiers]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with (args.out_dir / "enterprise_scaling_full.csv").open("w", newline="") as stream:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    head = "| Documents | Build (s) | Judgments | R@5 SAG2 | R@5 BM25 | combined SAG2 | combined BM25 | 同索引 BM25 R@5 | JEV $ | status |"
    lines = [head, "|" + "---|" * 10]
    tex = []
    for r in rows:
        lines.append(
            f"| {fmt(r['documents'])} | {fmt(r['build_seconds'])} | {fmt(r['judgments'])} | "
            f"{fmt(r.get('sag2_R@5'))} | {fmt(r.get('bm25_R@5'))} | {fmt(r.get('sag2_combined'))} | "
            f"{fmt(r.get('bm25_combined'))} | {fmt(r.get('sameindex_bm25_R@5'))} | {fmt(r['jev_cost_usd'], 3)} | {r['status']} |"
        )
        tex.append(
            f"{fmt(r['documents'])} & {fmt(r['build_seconds'])} & {fmt(r['judgments'])} & "
            f"{fmt(r.get('sag2_R@5'))} & {fmt(r.get('bm25_R@5'))} \\\\"
        )
    (args.out_dir / "enterprise_scaling.md").write_text("\n".join(lines) + "\n")
    (args.out_dir / "enterprise_scaling_rows.tex").write_text(
        "% Documents & Build (s) & Judgments & R@5 SAG2 & R@5 BM25\n" + "\n".join(tex) + "\n"
    )
    print("\n".join(lines))
    print("\nLaTeX 行：")
    print("\n".join(tex))
    bad = [r["tier"] for r in rows if r["status"] != "ok"]
    if bad:
        print(f"\n注意：这些档不完整或有异常：{bad}（见 status 列）")


if __name__ == "__main__":
    main()
