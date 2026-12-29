"""Figure 3 统计与画图：配对 bootstrap、置信区间、三栏图（R@5、combined、费用）。

输入是 run_enterprise_scaling.py 的输出根目录（<root>/<N>/...）。耗时栏（第 4 栏）另做：
每档 100 题推算，本脚本不处理。

统计：
- 同一档里 SAG2 与 BM25 取共同题目（question_id 交集），逐题配对；
- 每档、每个指标各用 numpy.random.default_rng(seed) 重抽 10,000 次题目下标
  （seed 默认 20261125，对 SAG2、BM25、差值共用同一组下标），取 2.5% / 97.5% 分位作 95% CI；
- R@5 用 470 道有 gold 的题，combined 用 500 题。

图：本文实测画实线加 95% CI 带；Wang 论文报告的 BM25 曲线画细虚线，
只画 canonical_matrix.csv 里实际有的档位，不插值。费用栏默认纵轴从 0 起，
单位为每 1,000 题的 JEV 美元（= 500 题的费用 × 2，与旧图的算法一致）。

用法：
    python plot_enterprise_scaling.py --root output/enterprise-wang/tiers \
        --reported results/paper/canonical_matrix.csv --out-dir output/enterprise-wang/figure3
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

NINE = [1144, 2254, 6980, 21614, 42587, 66932, 131876, 259837, 511959]
SAG2_COLOR, BM25_COLOR = "#c0392b", "#2c6fbb"


def load_dir(directory, getter):
    rows = {}
    for path in sorted(directory.glob("qst_*.json")):
        if path.name.endswith(".error.json"):
            continue
        row = json.loads(path.read_text())
        value = getter(row)
        if value is not None:
            rows[row["question_id"]] = float(value)
    return rows


def recall_sag2(row):
    value = row["metrics"]["sag2"]["Recall@5"]
    return None if value is None else 100.0 * value


def load_tier(tier_dir):
    out = {}
    out["r5_sag2"] = load_dir(tier_dir / "evaluation", recall_sag2)
    out["r5_bm25"] = load_dir(tier_dir / "evaluation_paper_bm25", lambda r: r["doc_recall_pct"])
    for key, name in (("combined_sag2", "sag2_k5"), ("combined_bm25", "paper_bm25_k5")):
        out[key] = load_dir(tier_dir / "combined" / name, lambda r: r["combined"])
    cost, questions = 0.0, 0
    for name in ("evaluation", "evaluation_unlabeled"):
        path = tier_dir / name / "summary.json"
        if path.is_file():
            data = json.loads(path.read_text())
            if data.get("phase") == "complete":
                cost += data["reported_cost_usd"]
                questions += data["completed"]
    out["cost"] = (cost, questions)
    return out


def paired_bootstrap(a, b, draws, seed):
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    x = np.array([a[i] for i in ids])
    y = np.array([b[i] for i in ids])
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(ids), size=(draws, len(ids)))
    mx, my = x[index].mean(axis=1), y[index].mean(axis=1)
    quant = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {
        "n": len(ids),
        "a": float(x.mean()), "a_ci": quant(mx),
        "b": float(y.mean()), "b_ci": quant(my),
        "diff": float((x - y).mean()), "diff_ci": quant(mx - my),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reported", type=Path, default=None, help="paper_results/canonical_matrix.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--cost-axis", choices=("zero", "auto"), default="zero")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stats, costs = [], []
    for tier in NINE:
        tier_dir = args.root / str(tier)
        if not tier_dir.is_dir():
            continue
        data = load_tier(tier_dir)
        for metric, a_key, b_key in (("R@5", "r5_sag2", "r5_bm25"), ("combined", "combined_sag2", "combined_bm25")):
            result = paired_bootstrap(data[a_key], data[b_key], args.draws, args.seed)
            if result is None:
                continue
            stats.append({"tier": tier, "metric": metric, **result})
        cost, questions = data["cost"]
        if questions:
            costs.append({"tier": tier, "jev_cost_usd": cost, "questions": questions,
                          "usd_per_1000_questions": cost / questions * 1000})
    with (args.out_dir / "enterprise_scaling_stats.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tier", "metric", "n", "sag2", "sag2_lo", "sag2_hi", "bm25", "bm25_lo", "bm25_hi",
                         "diff", "diff_lo", "diff_hi"])
        for r in stats:
            writer.writerow([r["tier"], r["metric"], r["n"], f"{r['a']:.2f}", f"{r['a_ci'][0]:.2f}", f"{r['a_ci'][1]:.2f}",
                             f"{r['b']:.2f}", f"{r['b_ci'][0]:.2f}", f"{r['b_ci'][1]:.2f}",
                             f"{r['diff']:.2f}", f"{r['diff_ci'][0]:.2f}", f"{r['diff_ci'][1]:.2f}"])
    with (args.out_dir / "enterprise_scaling_cost.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tier", "questions", "jev_cost_usd", "usd_per_1000_questions"])
        for r in costs:
            writer.writerow([r["tier"], r["questions"], f"{r['jev_cost_usd']:.4f}", f"{r['usd_per_1000_questions']:.3f}"])
    for r in stats:
        print(f"{r['tier']:>7} {r['metric']:<8} n={r['n']} SAG2 {r['a']:.2f}  BM25 {r['b']:.2f}  "
              f"Δ {r['diff']:+.2f} [{r['diff_ci'][0]:+.2f}, {r['diff_ci'][1]:+.2f}]")
    if args.no_plot or not stats:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reported = {}
    if args.reported is not None and args.reported.is_file():
        with args.reported.open() as stream:
            for row in csv.DictReader(stream):
                if row["family"] == "bm25":
                    reported[int(row["scale"])] = (float(row["doc_recall"]), float(row["combined"]))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for axis, metric, position, title in (
        (axes[0], "R@5", 0, "Recall@5 (top-5 chunks)"),
        (axes[1], "combined", 1, "Combined score"),
    ):
        rows = [r for r in stats if r["metric"] == metric]
        tiers = [r["tier"] for r in rows]
        for key, color, label in (("a", SAG2_COLOR, "SAG2"), ("b", BM25_COLOR, "BM25 (ours, same chunks)")):
            axis.plot(tiers, [r[key] for r in rows], "-o", color=color, label=label, markersize=4, linewidth=1.8)
            axis.fill_between(tiers, [r[key + "_ci"][0] for r in rows], [r[key + "_ci"][1] for r in rows],
                              color=color, alpha=0.18, linewidth=0)
        if reported:
            scales = sorted(reported)
            axis.plot(scales, [reported[s][position] for s in scales], "--", color=BM25_COLOR, linewidth=0.9,
                      alpha=0.8, label="BM25 (reported, Wang et al.)")
        axis.set_xscale("log")
        axis.set_xlabel("Corpus size (documents)")
        axis.set_ylabel(metric)
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    if costs:
        axes[2].plot([r["tier"] for r in costs], [r["usd_per_1000_questions"] for r in costs], "-o",
                     color=SAG2_COLOR, markersize=4, linewidth=1.8)
        if args.cost_axis == "zero":
            axes[2].set_ylim(bottom=0)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Corpus size (documents)")
    axes[2].set_ylabel("JEV cost (USD / 1,000 questions)")
    axes[2].set_title("SAG2 cost")
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(args.out_dir / f"enterprise_scaling.{suffix}", dpi=200)
    print(f"图已写入 {args.out_dir}/enterprise_scaling.png|pdf（第 4 栏耗时不在本图里）")


if __name__ == "__main__":
    main()
