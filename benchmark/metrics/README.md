# benchmark/metrics

Metric implementations live next to the code that computes them:

| Metric | Where |
|---|---|
| R@k, AE@10 (retrieval) | `sag2/retrieval/sag2_common.py` `stage_metrics`; `experiments/main_results/run_sag2_benchmark.py` `recall_metrics`; `experiments/ablation/run_paper_controls.py` `metrics` |
| EM / F1 + paired bootstrap / Holm | `benchmark/evaluation/run_sag2_postprocess.py` |
| Answer EM / F1 for the baseline harness | `benchmark/evaluation/harness/metrics.py` |
| Agentic-sensitivity metrics | `experiments/agentic_sensitivity/metrics.py` |
| EnterpriseRAG-Bench combined score | `experiments/enterprise/enterprise_combined_judge.py` |
| EnterpriseRAG-Bench document recall | `experiments/enterprise/run_enterprise.py`, `enterprise_paper_bm25.py` |

The three retrieval-recall functions are deliberately separate (they differ in
rounding and in the empty-gold case); see `docs/MODULES.md`.
