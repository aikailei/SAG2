# Changelog

Notable changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version numbers
follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Aligned with the 2026-12-29 paper revision: Table 1 significance marker is now ‡
  (vs SAG, p < 0.05); Table 2 BGE row is 64.08‡ / 34.80; Table 6 uses the paper's
  three cost columns (Index / Retrieval / Total) and the updated totals; Table 5 is
  the H / B / K / L / M sweep (19 cells, `h_*` / `b_*` / `k_*` / `l_*` / `m_*`;
  `c_*` configs renamed to `m_*`); the scorer ablation is Table 10 (no d1-ultra row),
  and the analysis tables are Tables 8, 9, 11, 12.
- Model roles follow the paper: the agent (Agentic SAG2 and IRCoT) is
  `Qwen3.6-35B-A3B-FP8`, the EnterpriseRAG-Bench judge is
  `deepseek-v4.1-flash-1017` (`--judge-model` now defaults to `JUDGE_LLM_MODEL` from
  the env file, else this value), and `configs/models.yaml` records the
  Qwen3-Embedding-0.6B EnterpriseRAG embedding and the Table 10 rerankers.
- The decision-model payload style defaults to `inline` everywhere in the paper
  paths (`--jev-payload-style`, the harness configs and `sag2_worker.py`), matching
  the paper's runs; `sag2/retrieval/sag2.py` keeps `stateful` as its library default.
- README result tables aligned with the paper: Table 1 / Table 2 / Table 3 and the full
  nine-system Table 6 and ten-row Table 7, with the paper's significance markers and
  best/second-best formatting; table and appendix references renumbered (Table 5
  parameter sweeps, Tables 8-10 and 12-13 analyses).
- Removed the project logo, the demo videos and all images from `assets/`; the
  directory is left empty (the paper overview figure will be added back later).
- Repository layout reorganised for the paper release: `sag2/` holds the SAG2 core
  (`retrieval/`, `indexing/`, `generation/`, `prompts/`, `utils/`), `benchmark/` the
  evaluation framework (`datasets/`, `evaluation/`, `metrics/`, `cost/`), `experiments/`
  every self-run experiment, `baselines/` the third-party adapters (no upstream source),
  `datasets/` the data scripts and fixed manifests, `configs/` the frozen paper
  settings, `results/` the paper reference data with `aggregate.py` and `plot.py`,
  `scripts/` thin entry points, `tests/` the test suite and `docs/` the documentation.
- The main-table pipeline moved to `experiments/main_results/run_pipeline.py`, the
  evaluation harness to `benchmark/evaluation/harness/`, the frozen reference results
  to `results/paper/` and the third-party adapters to `baselines/adapters/`.

## [0.2.0] - 2026-12-25

Release prepared for the SAG2 paper.

### Changed

- Datasets narrowed to the four QA datasets used in the paper (MuSiQue,
  2WikiMultiHopQA, HotpotQA, NarrativeQA) and EnterpriseRAG-Bench.
- Removed the protection of the first five BM25 passages (F=5); the parameter
  sensitivity experiment keeps only the K / L / C axes.
- Rewrote the READMEs and the per-directory documentation; numbers follow the paper.

### Added

- Main-table Reader post-processing (`run_sag2_postprocess.py`): EM/F1 and paired
  bootstrap/Holm.
- Jev-backend ablation (`run_jev_backend_ablation.py`) and K/L/C parameter sensitivity
  (`parameter_sensitivity/`).
- Agentic / IRCoT retrieval-layer sensitivity (`agentic_sensitivity/`), main-table
  baseline adapters (`main_table_baselines/`) and the EnterpriseRAG-Bench nine-tier
  scaling scripts.

### Removed

- Dataset conversion and evaluation scripts not used in the paper (CRUD, DecisionRAG,
  LIMIT), v2 frozen results and verification scripts, MLflow records, one-off
  diagnostics and batch launchers.

## [0.1.0] - 2026-11-06

First version recorded in the repository: the SAG2 and Agentic SAG2 retrieval
implementations and evaluation on MuSiQue / 2WikiMultiHopQA / HotpotQA and
EnterpriseRAG-Bench.
