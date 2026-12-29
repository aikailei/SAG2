# Experiments

Every self-run experiment of the paper lives under `experiments/`. Each directory holds
the entry points, configs and package code of one experiment; outputs go to `output/`
(gitignored). The mapping from paper tables and figures to these directories is in
[REPRODUCTION.md](REPRODUCTION.md); the short version is the table in the root
[README](../README.md#paper-results--code-map).

| Directory | Paper result | Entry point | Config | Output |
|---|---|---|---|---|
| `main_results/` | Table 1 — SAG2, BM25, BGE rows; KiRAG / CIRAG rows | `run_sag2_benchmark.py`, `benchmark/evaluation/run_sag2_postprocess.py`, `run_pipeline.py`, `bge_es_retrieval.py` | CLI defaults; `baselines/configs/pipeline.yaml`, `baselines/configs/sag2_solo.yaml` | `output/sag2/<run>/`, `output/main_table_baselines/` |
| `enterprise/` | EnterpriseRAG-Bench single-index runs (Table 6 inputs) | `build_enterprise_index.py`, `run_enterprise.py`, `enterprise_combined_judge.py`, `enterprise_paper_bm25.py`, `prepare_enterprise_corpus.py` | `datasets/enterprise_frozen/` | `output/enterprise/`, `output/enterprise-wang/` |
| `ablation/` | Table 2 — Jev backend ablation, paper controls | `run_jev_backend_ablation.py`, `run_paper_controls.py` | CLI flags; `results/paper/request_caps.json` | `output/sag2/ablations-*/`, `output/paper-controls/` |
| `parameter_sensitivity/` | Table 5 — K / L / M sweep | `run_sensitivity.py`, `summarize.py` | `configs/*.yaml` (14 cells) | `output/parameter_sensitivity/<cell>/`, `summary.json/.csv` |
| `agentic_sensitivity/` | Table 7 — Agentic SAG2 and IRCoT over five retrieval layers | `run_experiment.py` (see its README) | `config/cells.json`, `config/hyperparams.json` | `output/agentic_sensitivity/<run>/` |
| `scalability/` | Table 6 / Figure 3 — nine-tier EnterpriseRAG-Bench scaling | `run_enterprise_scaling.py` | `datasets/enterprise_frozen/` | `output/enterprise-wang/tiers/<N>/` |
| `efficiency/` | Table 3 — efficiency (derived) | no dedicated script (see its README) | — | `metrics.json` of the Table 1 run |

## Shared entry points

`scripts/` holds thin forwarders so a reviewer does not need to remember the paths:

| Script | Forwards to |
|---|---|
| `scripts/prepare_data.py` | `datasets/download.py` (QA datasets) or `datasets/prepare.py` (`--enterprise`) |
| `scripts/build_index.py` | `experiments/main_results/run_sag2_benchmark.py --index-only` or `experiments/enterprise/build_enterprise_index.py` (`--enterprise`) |
| `scripts/run_experiment.py <name> [-- args]` | any entry point in the table above (plus `aggregate`, `plot`, `postprocess`, `bge`, `enterprise-*`, `controls`) |
| `scripts/reproduce.py --list / --smoke` | prints the paper-result index, or runs a 10-question end-to-end example |

## Notes

- `experiments/main_results/run_pipeline.py` (the KiRAG / CIRAG / SAG2 main-table pipeline)
  is built on the evaluation harness in `benchmark/evaluation/harness/`, which
  `experiments/parameter_sensitivity/` also reuses.
- `experiments/agentic_sensitivity/` needs the adapters in `baselines/adapters/` for the
  GraphRAG and LinearRAG retrieval layers; see [BASELINES.md](BASELINES.md).
- The per-module catalog is in [MODULES.md](MODULES.md).
