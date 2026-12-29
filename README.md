# SAG2

**SAG2: Embedding-Free Multi-Hop Retrieval with BM25 and Decision Models** — companion repository for the paper: code, data instructions and evaluation scripts for every table and figure.

**Paper:** SAG2: Embedding-Free Multi-Hop Retrieval with BM25 and Decision Models ([arXiv:2610.22588](https://arxiv.org/abs/2610.22588))

**SAG2: embedding-free multi-hop evidence retrieval.** SQLite FTS5, BM25 and a decision model follow **question → passages → terms → new passages** at query time. Dynamic Term Activation and Expansion (DTAE) activates bridge terms from high-scoring seed passages, and Shared-Context Association Scoring (SCAS) rescores candidates against the original question using retrieved evidence as shared context. Indexing builds a local lexical index only: no corpus embeddings and no offline entity extraction.

All commands on this page are run from the repository root (`SAG2/`).

**Contents**

- [Repository layout](#repository-layout)
- [Paper results → code map](#paper-results--code-map)
- [Quick Start](#quick-start)
- [Main results](#main-results)
- [Method](#method)
- [Datasets](#datasets)
- [Retrieval Configuration](#retrieval-configuration)
- [Outputs and Resume](#outputs-and-resume)
- [Implementation Details](#implementation-details)
- [Development](#development)

## Repository layout

```text
SAG2/
├── README.md                    # this file: overview, quick start, paper → code map
├── pyproject.toml / uv.lock / requirements.txt / .env.example
├── LICENSE / THIRD_PARTY_NOTICES.md / CITATION.cff
├── docs/                        # REPRODUCTION.md, DATASETS.md, EXPERIMENTS.md, BASELINES.md, LIMITATIONS.md, MODULES.md
├── sag2/                        # SAG2 core algorithm
│   ├── retrieval/               # sag2.py (index + search + Jev client), dense / scorer / reranker modules
│   ├── indexing/                # chunkers, FTS5 rank extension (native/), BGE vocabulary (assets/)
│   ├── generation/              # agentic_sag2.py, chat_client.py, model_api.py
│   ├── prompts/                 # SAG2 and Agentic prompts
│   └── utils/                   # fileio.py, sample_identity.py
├── benchmark/                   # unified evaluation framework
│   ├── datasets/                # benchmark_data.py (DatasetLoader)
│   ├── evaluation/              # harness (pipeline, store, reader, summary), run_sag2_postprocess.py
│   ├── metrics/                 # index of metric implementations
│   └── cost/                    # cost-accounting index
├── datasets/                    # data acquisition and fixed manifests
│   ├── download.py, prepare.py, manifests/, enterprise_frozen/
├── baselines/                   # third-party baselines: adapters only, no upstream source
│   ├── adapters/{graphrag,linearrag,kirag,cirag}/, configs/, patches/, versions.yaml
├── experiments/                 # every self-run paper experiment
│   ├── main_results/            # Table 1 rows (SAG2, BM25, BGE, KiRAG / CIRAG pipeline)
│   ├── enterprise/              # EnterpriseRAG-Bench index, evaluation, judge, BM25
│   ├── ablation/                # Table 2 (Jev backend ablation, paper controls)
│   ├── parameter_sensitivity/   # Table 5 (K / L / M sweep)
│   ├── agentic_sensitivity/     # Table 7 (Agentic SAG2 / IRCoT over five retrieval layers)
│   ├── scalability/             # Table 6 / Figure 3 (nine-tier scaling driver)
│   └── efficiency/              # Table 3 (derived)
├── configs/                     # frozen paper settings: models.yaml, retrieval.yaml, evaluation.yaml
├── results/                     # paper reference data and aggregation
│   ├── paper/                   # frozen reference results (canonical_matrix.csv, ..., request_caps.json)
│   ├── aggregate.py             # per-tier statistics and cost tables (Table 6 / Figure 3)
│   └── plot.py                  # scaling figures
├── scripts/                     # thin entry points: prepare_data.py, build_index.py, run_experiment.py, reproduce.py
├── tests/                       # pytest suite
└── output/ .cache/              # run artifacts and indexes (gitignored)
```

Modules are imported by bare name (`import sag2`, `from harness.config import ...`); `pathsetup.py` and the
`pythonpath` list in `pyproject.toml` put every module directory on `sys.path`.

## Paper results → code map

Each table and figure in the paper maps to a directory under `experiments/` (or `benchmark/`, `results/`),
a configuration file, and an output path written by the run. `output/` paths are created at runtime and are
not committed. Full command lines, data manifests, comparison calibers and cost accounting are in
[docs/REPRODUCTION.md](docs/REPRODUCTION.md); the entry-point catalog is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

| Paper result | Code | Config | Result |
|---|---|---|---|
| Table 1 — SAG2 / BM25 rows | `experiments/main_results/run_sag2_benchmark.py` (retrieval), `benchmark/evaluation/run_sag2_postprocess.py` (reader EM/F1, bootstrap) | CLI defaults (see [Implementation Details](#implementation-details)); `.env.example` | `output/sag2/<run>/<dataset>/metrics.json`; `reader/<method>/metrics.json`; `postprocess_statistics.json` |
| Table 1 — BGE-Large-EN-v1.5 row | `experiments/main_results/bge_es_retrieval.py` | same `.env` (`EMBEDDING_*`), Elasticsearch | `output/sag2/main-table-bge-es/<dataset>/metrics.json` |
| Table 1 — KiRAG / CIRAG rows | `experiments/main_results/run_pipeline.py` (`baselines/adapters/kirag/`, `baselines/adapters/cirag/`) | `baselines/configs/pipeline.yaml` | `output/main_table_baselines/<dataset>/state.sqlite3` → `summary.json` / `summary.csv` |
| Table 2 — ablation | `experiments/main_results/run_sag2_benchmark.py` (component flags), `experiments/ablation/run_jev_backend_ablation.py` (Jev backend), `experiments/ablation/run_paper_controls.py` (controls) | CLI flags; `results/paper/request_caps.json` | `output/sag2/<variant>/<dataset>/metrics.json`; `output/paper-controls/<variant>/` |
| Table 3 — efficiency (SAG2 row) | derived, no dedicated script: `metrics.json` + `.cache/musique/*.sqlite` | cost formula in [docs/REPRODUCTION.md](docs/REPRODUCTION.md) §5 | `metrics.json` fields `requests`, `judgments`, `input_tokens`, `output_tokens`, `mean_query_ms` |
| Table 4 — default settings | not a result table | `configs/retrieval.yaml`, [Implementation Details](#implementation-details), `sag2/retrieval/sag2.py` | — |
| Table 5 — K / L / M parameter sensitivity | `experiments/parameter_sensitivity/run_sensitivity.py`, `summarize.py` | `experiments/parameter_sensitivity/configs/*.yaml` (14 cells) | `output/parameter_sensitivity/<cell>/`, `summary.json` / `summary.csv` |
| Table 6 + Figure 3 — EnterpriseRAG-Bench nine tiers | `experiments/enterprise/prepare_enterprise_corpus.py` → `experiments/scalability/run_enterprise_scaling.py` → `results/aggregate.py`, `results/plot.py`; `experiments/enterprise/enterprise_combined_judge.py`; `experiments/enterprise/enterprise_paper_bm25.py` | `datasets/enterprise_frozen/` (tier manifests, `tier_sizes.json`, `reference_checks.json`) | `output/enterprise-wang/tiers/<N>/`; frozen reference `results/paper/` |
| Table 7 — Agentic SAG2 / IRCoT over five retrieval layers | `experiments/agentic_sensitivity/run_experiment.py` (`agentic_sag2.py`, `agents/`, `backends/`) | `experiments/agentic_sensitivity/config/cells.json`, `config/hyperparams.json` | `output/agentic_sensitivity/<run>/summary.json`, `table.csv` / `.xlsx` / `.md` |
| Table 11 — scoring models | `experiments/main_results/run_sag2_benchmark.py --scorer embedding\|qwen-chat\|qwen-rank`, `--mode local --reranker qwen\|jina`; `sag2/retrieval/{embedding_scorer,qwen_chat_scorer,local_reranker}.py` | CLI flags | `metrics.json` per scorer under `output/sag2/<run>/` |
| Tables 8, 9, 10, 12, 13 — analyses | computed from the main-run / agentic `details.jsonl`; no dedicated script | — | `details.jsonl` of the corresponding run |

Rows marked *cited* in [docs/LIMITATIONS.md](docs/LIMITATIONS.md) (the other Table 1 baselines, the other
Table 3 and Table 6 systems) are not recomputed here. Third-party adapters and their pinned upstream
versions are listed in [baselines/README.md](baselines/README.md) and `baselines/versions.yaml`.

## Quick Start

### 1. Install

Requirements: Python **3.11+**, [uv](https://docs.astral.sh/uv/getting-started/installation/) and a C compiler. The SQLite scoring extension compiles on first use: Xcode Command Line Tools on macOS, GCC or Clang on Linux, or MSVC Build Tools on Windows. Default SAG2 needs no Docker, MySQL, Elasticsearch or GPU. Shell examples use Bash (Linux, macOS or WSL). Paper-control scripts require a Unix-like environment.

```bash
git clone <repository-url> SAG2
cd SAG2
uv sync --frozen
```

### 2. Configure Jev

Create the configuration once, preserving an existing file:

```bash
test -f .env || cp .env.example .env
```

Set these values in `.env`:

```dotenv
OPENROUTER_API_KEY=your_api_key
JEV_BASE_URL=https://openrouter.ai/api/alpha/decisions
JEV_MODEL=typesafe/jev-1.16
```

The default answer type is `noul`. Provider versions may change, so record the actual returned model. Keys are read from environment variables or `--env-file`, never passed as command-line arguments.

### 3. Prepare Data and Indexes

```bash
# Download the pinned QA datasets into datasets/ and verify their checksums
uv run python scripts/prepare_data.py

# Index the four QA datasets; no model requests
uv run python scripts/build_index.py --datasets musique 2wikimultihopqa hotpotqa narrativeqa
```

`scripts/prepare_data.py` forwards to `datasets/download.py`; `scripts/build_index.py` forwards to
`experiments/main_results/run_sag2_benchmark.py --index-only`. An index with the same corpus and chunking
configuration is reused. Indexes default to `.cache/<dataset>/`. NarrativeQA is not part of the HippoRAG 2
release; `--download` fetches it from `XiaoGuaiLi/RAG-dataset` at a pinned revision. See [Datasets](#datasets).

### 4. Run Ten Questions First

```bash
# End-to-end smoke: download -> index -> retrieve -> reader -> metrics (~$0.04 for 10 MuSiQue questions)
uv run python scripts/reproduce.py --smoke

# Or explicitly:
uv run python experiments/main_results/run_sag2_benchmark.py \
  --dataset musique --limit 10 --concurrency 10 \
  --output-dir output/sag2/musique-smoke
```

`--limit` changes the question count, not the corpus size. This step uses the Jev API. The terminal prints recall metrics; per-question results are in `output/sag2/musique-smoke/musique/details.jsonl`, with `metrics.json` in the same directory.

### 5. Run the Full Benchmarks

```bash
# 1,000 questions per dataset (293 for NarrativeQA)
uv run python experiments/main_results/run_sag2_benchmark.py --datasets musique 2wikimultihopqa hotpotqa --concurrency 10

# Or choose specific datasets
uv run python experiments/main_results/run_sag2_benchmark.py \
  --datasets hotpotqa 2wikimultihopqa --concurrency 10
```

### 6. Downstream Reader EM/F1

`run_sag2_postprocess.py` consumes a finished suite: it sends the top-10 deduplicated passages to the Reader, computes EM/F1 per question, and writes paired bootstrap and Holm-adjusted statistics.

```bash
uv run python benchmark/evaluation/run_sag2_postprocess.py \
  --suite output/sag2/<run> \
  --datasets musique 2wikimultihopqa hotpotqa narrativeqa \
  --methods sag2 bm25 \
  --reader-concurrency 10
```

The Reader endpoint comes from `SEARCH_LLM_*` (then `READER_*` and `OPENAI_*`) in `.env`. Successful identical Reader requests are journaled and reused on reruns.

## Main results

### Table 1 — Passage retrieval and downstream QA

SAG2 was evaluated on **1,000 questions each** from MuSiQue, 2WikiMultiHopQA and HotpotQA, and on **293 questions** from NarrativeQA. NarrativeQA has no annotated supporting passages, so it is scored by reader EM/F1 only. R@k is the mean fraction of gold supporting passages retrieved among the top k distinct passages. EM and F1 are downstream QA scores with one shared reader (Qwen3.6-35B-A3B-FP8) across all methods.

Values are percentages; bold and underlined scores denote the best and second-best results, respectively. GraphRAG does not report passage recall and is marked with a dash. † marks significant gains over a separate run of SAG (Holm-adjusted p < 0.05).

| Method | MuSiQue R@5 | R@10 | EM | F1 | 2WikiMultiHopQA R@5 | R@10 | EM | F1 | HotpotQA R@5 | R@10 | EM | F1 | NarrativeQA EM | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Sparse and dense retrieval* | | | | | | | | | | | | | | |
| BM25 | 47.66 | 54.50 | 24.40 | 33.45 | 67.08 | 71.58 | 54.00 | 58.03 | 74.45 | 86.95 | 52.40 | 64.69 | 4.44 | 16.42 |
| BGE-Large-EN-v1.5 | 56.32 | 64.08 | 33.00 | 42.80 | 69.83 | 73.75 | 56.10 | 61.49 | 89.20 | 93.35 | 62.40 | 74.81 | 6.83 | 20.66 |
| NV-Embed-v2 | 68.84 | 77.27 | 41.70 | 52.88 | 77.00 | 80.75 | 62.50 | 68.45 | 95.25 | <u>97.70</u> | 65.40 | 78.00 | 8.87 | 25.59 |
| *Structured retrieval* | | | | | | | | | | | | | | |
| HippoRAG 2 | 65.13 | 73.76 | 37.90 | 47.49 | 90.35 | 93.40 | 67.00 | 74.34 | 94.35 | 97.15 | 65.20 | 77.24 | 6.48 | 22.34 |
| GraphRAG | – | – | 43.20 | 54.14 | – | – | 64.70 | 72.08 | – | – | 63.70 | 76.29 | 9.90 | 27.90 |
| LinearRAG | 49.14 | 61.46 | 29.00 | 38.01 | 84.88 | 94.35 | 64.60 | 71.98 | 77.85 | 89.25 | 56.00 | 68.42 | 5.80 | 17.67 |
| SAG | <u>80.36</u> | <u>83.37</u> | <u>50.20</u> | <u>61.15</u> | 93.34 | 93.57 | 70.50 | 78.06 | <u>96.50</u> | <u>97.70</u> | **67.90** | <u>79.66</u> | **12.29** | <u>31.90</u> |
| HGRAG | 58.98 | 68.56 | 37.30 | 45.69 | 90.42 | 95.75 | 68.70 | 77.30 | 86.40 | 94.30 | 60.50 | 72.37 | 6.83 | 19.67 |
| *Iterative RAG* | | | | | | | | | | | | | | |
| IRCoT | 55.32 | 73.17 | 32.00 | 40.97 | 72.00 | 92.92 | 57.80 | 63.15 | 89.00 | 96.20 | 60.40 | 73.14 | 6.48 | 20.70 |
| KiRAG | 73.76 | 80.09 | 46.80 | 57.00 | <u>95.25</u> | <u>96.62</u> | **72.80** | **80.52** | 95.85 | 97.15 | 66.40 | 79.57 | 8.19 | 24.99 |
| CIRAG | 58.31 | 64.38 | 35.00 | 44.78 | 73.32 | 75.88 | 57.90 | 63.71 | 91.65 | 94.30 | 62.00 | 74.59 | 7.17 | 23.21 |
| **SAG2 (ours)** | **85.45**† | **89.04**† | **53.30** | **64.40** | **97.42**† | **97.47**† | <u>72.40</u> | <u>79.97</u> | **98.90**† | **99.05**† | <u>67.20</u> | **80.02** | **12.97** | **34.76** |

### Table 2 — Ablations on MuSiQue

Ablations on the same 1,000 MuSiQue questions as the main experiment. AE@10 (AllEvidence@10) is the percentage of questions with all supporting passages in the top ten; Judgments counts passage-level assessments and includes repeated assessments. ‡ marks significant R@10 differences from the full system in the original paired ablation tests (p < 0.05).

| Configuration | R@10 | AE@10 | Judgments |
|---|---:|---:|---:|
| *(a) Choice of retriever* | | | |
| BM25 | 54.50‡ | 17.50 | 0 |
| BGE | 65.93‡ | 34.80 | 0 |
| SAG2 (BGE) | 91.28‡ | 78.30 | 328,800 |
| *(b) Ablations and controls* | | | |
| w/o expansion | 69.34‡ | 37.60 | 99,925 |
| w/o expansion (matched budget) | 72.78 | 43.60 | 327,526 |
| w/o term selection (all tokens) | 86.98‡ | 69.60 | 329,500 |
| w/o shared context | 80.29‡ | 58.50 | 326,700 |
| w/o final rescoring of prior passages | 87.63‡ | 71.70 | 228,100 |
| JEV only (two hops) | 77.43 | 51.90 | 299,925 |
| **SAG2 (ours)** | **89.04** | **73.40** | **327,340** |

The switches behind the rows live in `experiments/main_results/run_sag2_benchmark.py` (`--max-hops 0` for w/o expansion, `--expansion-seed-query` for w/o term selection, `--hop2-no-rescore-history` for w/o final rescoring), in `experiments/ablation/run_jev_backend_ablation.py` (`jev_only` at the matched budget and `naive_hops` for JEV only), and in `experiments/ablation/run_paper_controls.py` (no-context control).

### Table 3 — Indexing and retrieval costs

Indexing and retrieval on MuSiQue (one index build and 1,000 queries; answer generation excluded). SAG2 indexing time is 2.36 seconds and its retrieval latency is estimated from token and request counts (Appendix D). Costs exclude answer generation.

| Method | Index time | Storage (MiB) | Index tokens (M) | Retrieval time (s/query) | Retrieval tokens (M) | Total cost ($) |
|---|---:|---:|---:|---:|---:|---:|
| RAG (BGE) | 0.00 h | 237.09 | 0 | 0.10 | 0 | 0.00 |
| GraphRAG | 10.15 h | 615.86 | 125.12 | 0.23 | 0 | 50.55 |
| LightRAG | 25.94 h | 1,267.95 | 103.14 | 11.97 | 0.52 | 41.77 |
| HyperGraphRAG | 16.21 h | 1,445.59 | 216.11 | 4.45 | 0.50 | 61.46 |
| HippoRAG 2 | 2.30 h | 970.26 | 15.93 | 0.66 | 3.05 | 7.94 |
| HGRAG | 0.14 h | 177.00 | 4.62 | 0.66 | 0.12 | 2.04 |
| SAG | 4.57 h | 5,143.19 | 28.26 | 18.67 | 10.17 | 14.85 |
| **SAG2** | **2.36 s** | **25.87** | **0** | **1.47** | **108.66** | **4.27** |

Of the 108.66 million tokens processed by JEV across 1,000 questions, only the 101.69 million input tokens are billed, at $0.042 per million.

### Table 6 — EnterpriseRAG-Bench

EnterpriseRAG-Bench uses 500 questions (470 with reference documents) over nine nested corpus sizes from 1,144 to 511,959 source documents. Each tier is indexed separately (1,200 o200k-token chunks, 100-token overlap) and queried with all 500 questions. R@5 and R@10 are document-level recall on the 470 labeled questions; Combined is the official combined score on the 500 questions. Costs in USD cover one index build and 500 queries; answer generation is excluded except for the File-System Agent.

Bold marks the best score at each size.

**1,144 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **96.69** | **98.71** | **74.37** | 3.33 | 0 | 0 | 11.62 | 11.62 |
| BM25 | 90.26 | 93.59 | 72.07 | 0.24 | 0 | 0 | 0 | 0 |
| DenseRAG | 83.59 | 88.59 | 65.81 | 42 | 0.075 | 0 | 0 | 0.08 |
| HippoRAG 2 | 81.72 | 88.17 | 49.58 | 2,295 | 0.075 | 3.281 | 0 | 3.36 |
| LightRAG | 71.63 | 73.63 | 59.17 | 46,173 | 0.075 | 25.0406 | 0.1106 | 25.23 |
| LinearRAG | 72.42 | 84.28 | 50.75 | 1,865 | 0.075 | 0 | 0 | 0.08 |
| MS-GraphRAG | 53.10 | 53.53 | 38.27 | 17,940 | 0.3829 | 22.089 | 0 | 22.47 |
| FS-Agent§ | 63.99 | 63.99 | 55.14 | 12.4 | 0 | 0 | 20.803 | 20.80 |
| HGRAG | 84.64 | 88.98 | 63.54 | 390.2 | 0.08 | 1.009 | 0.031 | 1.12 |

**2,254 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **96.19** | **98.12** | **73.73** | 4.3 | 0 | 0 | 11.52 | 11.52 |
| BM25 | 87.05 | 92.93 | 70.50 | 0.43 | 0 | 0 | 0 | 0 |
| DenseRAG | 80.70 | 86.13 | 64.35 | 99 | 0.131 | 0 | 0 | 0.13 |
| HippoRAG 2 | 77.81 | 83.97 | 47.61 | 4,214 | 0.131 | 6.093 | 0 | 6.22 |
| LightRAG | 68.95 | 71.22 | 64.89 | 89,020 | 0.131 | 48.6168 | 0.111 | 48.86 |
| LinearRAG | 68.14 | 80.78 | 48.61 | 3,436 | 0.131 | 0 | 0 | 0.13 |
| MS-GraphRAG | 59.22 | 61.05 | 42.35 | 28,516 | 0.6527 | 36.882 | 0 | 37.53 |
| FS-Agent§ | 62.80 | 62.80 | 54.70 | 12.5 | 0 | 0 | 23.677 | 23.68 |
| HGRAG | 82.65 | 86.64 | 59.61 | 715.1 | 0.14 | 1.839 | 0.032 | 2.01 |

**6,980 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **95.72** | **97.62** | **74.51** | 9.3 | 0 | 0 | 11.31 | 11.31 |
| BM25 | 84.60 | 89.18 | 67.27 | 1 | 0 | 0 | 0 | 0 |
| DenseRAG | 75.93 | 81.74 | 61.52 | 271 | 0.371 | 0 | 0 | 0.37 |
| HippoRAG 2 | 72.73 | 78.41 | 46.12 | 12,175 | 0.371 | 18.132 | 0 | 18.50 |
| LightRAG | 61.63 | 64.61 | 59.42 | 339,195 | 0.371 | 165.3603 | 0.111 | 165.84 |
| LinearRAG | 60.03 | 73.20 | 45.91 | 9,928 | 0.371 | 0 | 0 | 0.37 |
| MS-GraphRAG | 47.32 | 49.41 | 34.87 | 72,019 | 1.6152 | 96.899 | 0 | 98.51 |
| FS-Agent§ | 56.23 | 56.23 | 48.96 | 12.9 | 0 | 0 | 28.54 | 28.54 |
| HGRAG | 77.84 | 82.17 | 56.32 | 1,560 | 0.396 | 5.328 | 0.032 | 5.76 |

**21,614 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **93.48** | **95.48** | **72.60** | 23.9 | 0 | 0 | 11.28 | 11.28 |
| BM25 | 79.85 | 86.00 | 64.05 | 4 | 0 | 0 | 0 | 0 |
| DenseRAG | 67.79 | 74.89 | 54.96 | 644 | 1.119 | 0 | 0 | 1.12 |
| HippoRAG 2 | 63.33 | 71.77 | 40.43 | 36,781 | 1.119 | 55.62 | 0 | 56.74 |
| LinearRAG | 51.82 | 65.22 | 41.79 | 29,992 | 1.119 | 0 | 0 | 1.12 |
| FS-Agent§ | 47.87 | 47.87 | 42.72 | 14.7 | 0 | 0 | 40.471 | 40.47 |
| HGRAG | 69.30 | 76.72 | 51.91 | 5,444.4 | 1.186 | 16.217 | 0.032 | 17.44 |

**42,587 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **92.89** | **94.62** | **72.20** | 44 | 0 | 0 | 11.27 | 11.27 |
| BM25 | 76.09 | 82.37 | 60.86 | 7 | 0 | 0 | 0 | 0 |
| DenseRAG | 63.26 | 70.81 | 52.41 | 1,272 | 2.187 | 0 | 0 | 2.19 |
| HippoRAG 2 | 61.93 | 67.01 | 38.39 | 72,003 | 2.187 | 108.126 | 0 | 110.31 |
| LinearRAG | 48.02 | 58.73 | 37.82 | 58,712 | 2.187 | 0 | 0 | 2.19 |
| FS-Agent§ | 42.21 | 42.21 | 38.80 | 17.5 | 0 | 0 | 45.074 | 45.07 |
| HGRAG | 65.34 | 72.07 | 48.04 | 7,616.1 | 2.31 | 31.832 | 0.033 | 34.18 |

**66,932 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **90.70** | **92.92** | **70.31** | 69.4 | 0 | 0 | 11.29 | 11.29 |
| BM25 | 74.00 | 80.15 | 59.11 | 12 | 0 | 0 | 0 | 0 |
| DenseRAG | 60.67 | 66.71 | 49.57 | 1,986 | 3.428 | 0 | 0 | 3.43 |
| LinearRAG | 44.98 | 55.46 | 34.60 | 92,083 | 3.428 | 0 | 0 | 3.43 |
| FS-Agent§ | 43.89 | 43.89 | 38.98 | 20.4 | 0 | 0 | 51.409 | 51.41 |
| HGRAG | 62.07 | 67.61 | 45.35 | 11,730.9 | 3.613 | 49.964 | 0.032 | 53.61 |

**131,876 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **89.62** | **91.67** | **68.87** | 135.9 | 0 | 0 | 11.33 | 11.33 |
| BM25 | 70.52 | 75.56 | 55.14 | 23 | 0 | 0 | 0 | 0 |
| DenseRAG | 56.36 | 63.44 | 46.80 | 4,396 | 6.744 | 0 | 0 | 6.74 |
| LinearRAG | 40.39 | 51.83 | 32.32 | 181,142 | 6.744 | 0 | 0 | 6.74 |
| FS-Agent§ | 36.38 | 36.38 | 33.07 | 28.6 | 0 | 0 | 56.721 | 56.72 |
| HGRAG | 57.55 | 63.49 | 42.01 | 25,497 | 7.084 | 98.411 | 0.031 | 105.53 |

**259,837 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **85.64** | **87.65** | **64.42** | 269.2 | 0 | 0 | 11.41 | 11.41 |
| BM25 | 66.00 | 71.76 | 52.96 | 45 | 0 | 0 | 0 | 0 |
| DenseRAG | 49.02 | 56.54 | 40.84 | 8,806 | 13.288 | 0 | 0 | 13.29 |
| FS-Agent§ | 32.13 | 32.13 | 28.90 | 44.8 | 0 | 0 | 61.348 | 61.35 |

**511,959 source documents**

| Method | R@5 | R@10 | Combined | Build (s) | Embed. ($) | Index LLM ($) | Retrieval ($) | Total ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAG2** | **83.15** | **84.91** | **61.38** | 534.39 | 0 | 0 | 11.45 | 11.45 |
| BM25 | 62.40 | 68.19 | 49.45 | 98 | 0 | 0 | 0 | 0 |
| DenseRAG | 44.96 | 49.93 | 37.06 | 15,251 | 26.184 | 0 | 0 | 26.18 |
| FS-Agent§ | 31.08 | 31.08 | 28.28 | 76.6 | 0 | 0 | 65.046 | 65.05 |

§ For the File-System Agent, both recall columns cover all documents read, and Retrieval includes answer generation; this is the only retrieval charge in the table that does so. SAG2 attains the highest document-level R@5 and the highest combined score at every size. This repository reproduces the SAG2 and BM25 rows; the other systems are cited (see [docs/LIMITATIONS.md](docs/LIMITATIONS.md)).

### Table 7 — Agentic SAG2 and IRCoT over five retrieval layers

Agentic SAG2 and IRCoT on the same 1,000 MuSiQue questions, over five retrieval layers (BM25, BGE, GraphRAG, LinearRAG and SAG2). Both use Qwen3.6-35B-A3B-FP8 for reasoning and answer generation and allow at most three retrieval calls per question. Bold indicates the best score within each QA framework.

| Agent | Retriever | R@2 | R@5 | R@10 | AE@10 | EM | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Agentic SAG2 | BM25 | 63.12 | 81.23 | 83.90 | 64.40 | 51.10 | 62.67 |
| Agentic SAG2 | BGE | 63.89 | 81.83 | 84.83 | 64.70 | 53.20 | 64.62 |
| Agentic SAG2 | GraphRAG | 60.29 | 77.23 | 80.28 | 59.40 | 51.10 | 62.16 |
| Agentic SAG2 | LinearRAG | 63.92 | 83.29 | 87.45 | 71.70 | **55.70** | 65.84 |
| Agentic SAG2 | SAG2 | **67.16** | **88.51** | **92.66** | **81.60** | 54.70 | **66.06** |
| IRCoT | BM25 | 39.52 | 53.29 | 64.68 | 32.50 | 37.90 | 48.35 |
| IRCoT | BGE | 40.48 | 56.92 | 69.85 | 41.30 | 43.80 | 53.94 |
| IRCoT | GraphRAG | 35.78 | 50.02 | 59.59 | 35.10 | 37.60 | 47.48 |
| IRCoT | LinearRAG | 39.18 | 56.88 | 71.14 | 43.30 | 45.30 | 55.02 |
| IRCoT | SAG2 | **66.70** | **84.88** | **89.68** | **75.50** | **54.50** | **65.76** |

### Additional analyses

- **Table 5 — parameter sensitivity (K / L / M).** `experiments/parameter_sensitivity/` sweeps K (seed passages per expansion), L (bridge terms per expansion) and M (`--hop2-incoming-cap`, new passages admitted to the final rescoring pool) on MuSiQue around K = 10, L = 20, M = 20. The paper's sweep was run with an earlier configuration that also protected the first five BM25 passages (F = 5) across rounds and reports a reference R@10 of 89.23%; that protection has been removed from this code (Algorithm 1 has no protected passages), so a rerun of the sweep corresponds to F = 0.
- **Table 11 — scoring models.** Appendix G.3 replaces Jev with other decision models, rerankers, embedding similarities and a generative model. `--scorer embedding`, `--scorer qwen-chat`, `--scorer qwen-rank` and `--mode local` cover the non-Jev scorers. Only the Jev row comes from the main/ablation runs; per-row provenance is the paper's.
- **Tables 8, 9, 10, 12 and 13 — analyses.** Retrieval calls per question (Table 8), single-seed trials by JEV score (Table 9), bridge-term document frequency (Table 10), recall by hop count (Table 12) and the error analysis (Table 13) are analyses of the main MuSiQue run and the agentic runs; no dedicated summary script is shipped.

## Method

1. **Index source text.** Tokenize titles and text into SQLite FTS5; retain source identity, headings and term statistics. No embeddings or offline semantic extraction are required.
2. **Retrieve passages from the question.** BM25 returns up to B = 100 candidates. Jev scores whether each candidate itself supplies a necessary fact for the original question, given the shared context of the current round.
3. **Select bridge terms.** Up to K = 10 seed passages contribute up to L = 20 bridge terms, weighted by the seed's score, term frequency, rarity and overlap with the question.
4. **Retrieve more evidence.** Each bridge term retrieves its own BM25 ranking of unseen passages; the rankings are interleaved and deduplicated, earlier evidence is carried forward and rescored in the shared context. The default performs up to H = 2 expansions.
5. **Return sources.** Rank by the last round's evidence scores and return the top ten.

The algorithm, prompts and query optimizations are in [sag2/retrieval/sag2.py](sag2/retrieval/sag2.py). Gold answers and evidence labels are used only for evaluation.

## Datasets

| Dataset argument | Questions | Source passages | Storage |
|---|---:|---:|---|
| `musique` | 1,000 | 11,656 | 17.9 MiB |
| `2wikimultihopqa` | 1,000 | 6,119 | 9.1 MiB |
| `hotpotqa` | 1,000 | 9,811 | 13.9 MiB |
| `narrativeqa` | 293 | 4,111 | 92.5 MiB |
| EnterpriseRAG-Bench (separate entry point) | 500 (470 labeled) | 1,144 – 511,959 documents | 3.3 GiB |

The three multi-hop datasets come from HippoRAG 2 at revision `5ec05b38deecc3318bb432c69865959c56058990`. `--datasets all` means the four QA datasets above; EnterpriseRAG-Bench uses its own entry point below. NarrativeQA (`narrativeqa.json` + `narrativeqa_corpus.json`) is not part of that release; `--download` fetches it from `XiaoGuaiLi/RAG-dataset` at revision `950eb9dbc20049b115ce3ed7a241ea1728f3abe8`. See [datasets/README.md](datasets/README.md) for the record format and license information, and [docs/DATASETS.md](docs/DATASETS.md) for the fixed question-ID lists and checksums (`datasets/manifests/`).

### EnterpriseRAG-Bench

Prepare the official directory with `documents/`, `questions.jsonl` and `download_manifest.json`, then build the index and evaluate:

```bash
# Build the local index (no model calls)
uv run python experiments/enterprise/build_enterprise_index.py \
  --dataset-dir /path/to/datasets/EnterpriseRAG-Bench \
  --chunk-chars 1200 \
  --index-path .cache/enterprise/enterprise.sqlite \
  --output-dir output/enterprise/index

# Evaluate over the read-only index
uv run python experiments/enterprise/run_enterprise.py \
  --dataset-dir /path/to/datasets/EnterpriseRAG-Bench \
  --index-summary output/enterprise/index/summary.json \
  --output-dir output/enterprise/evaluation --concurrency 10
```

The nine-tier scaling runs use the `wang-o200k-1200-100` chunk policy (1,200 o200k-token chunks, 100-token overlap): `experiments/enterprise/prepare_enterprise_corpus.py` → `experiments/scalability/run_enterprise_scaling.py` → `results/aggregate.py` / `results/plot.py`. The answer-generation and judge step is `experiments/enterprise/enterprise_combined_judge.py`; `experiments/enterprise/enterprise_paper_bm25.py` reproduces the BM25 baseline. `datasets/enterprise_frozen/` holds the frozen tier manifests and reference checks; `results/paper/` holds the frozen reference results.

## Retrieval Configuration

| Argument | Default | Purpose |
|---|---|---|
| `--mode` | `sag2` | `sag2`, `agentic` or `local` |
| `--dataset` / `--datasets` | `all` | One or more dataset names from the table above |
| `--dataset-dir` | `datasets/` | Directory holding `<name>_corpus.json` and `<name>.json` |
| `--limit` / `--offset` | All / `0` | Question range; corpus stays complete |
| `--concurrency` | `10` | Concurrent questions |
| `--jev-concurrency` | `JEV_MAX_CONCURRENCY` or `10` | Jev requests in flight across all questions |
| `--index-workers` | `8` | Index-building processes, separate from query concurrency |
| `--candidate-k` | `100` | Lexical candidates per round (B) |
| `--seed-k` | `10` | Expansion seeds per round (K) |
| `--expansions` / `--max-hops` | `2` for SAG2; `1` for Agentic | Additional rounds after initial retrieval (H), 0–4 |
| `--expansion-term-limit` | `20` | Bridge terms per round (L) |
| `--hop2-incoming-cap` | `20` | New passages admitted to the final rescoring pool (M) |
| `--top-k` / `--k-list` | `10` / `1 2 5 10` | Output size and evaluation cutoffs |
| `--chunk-policy` | `one-passage` for the four QA datasets | `desktop-sentences-v1` is the sentence chunker; `bge-tokens-v1` counts BGE tokens (`uv sync --extra bge`). Each policy uses a separate index |
| `--chunk-chars` | `1200` | Chunk target for the sentence chunker (UTF-16 units) |
| `--scorer` | `jev` | `jev`, `embedding`, `qwen-chat` or `qwen-rank` |
| `--first-stage` / `--expansion-retrieval` | `bm25` | `dense` replaces BM25 with embedding + Elasticsearch kNN for the initial round or the expansion rounds |
| `--jev-payload-style` | `stateful` | `stateful` puts candidates in the request state; `inline` writes passages into each instruction |
| `--jev-criterion` | `necessity` | `necessity`, `relevance` or `no_entity_constraint` |
| `--hop2-no-rescore-history` | Off | Final round scores only new passages |
| `--hop2-no-score-context` | Off | Final-round evidence omits tentative scores |
| `--expansion-seed-query` | Off | All tokens of the seed passages are used as expansion terms |
| `--cache-dir` | `.cache` | SQLite index root; each dataset gets `<cache-dir>/<dataset>/` |
| `--output-dir` | Timestamped directory | Destination for a new run |
| `--resume` | Unset | Continue an existing run with its original settings |
| `--env-file` | `.env` | Configuration file; `SAG_ENV_FILE` can override the default |

```bash
# One expansion round, still using 100 candidates and 10 seeds
uv run python experiments/main_results/run_sag2_benchmark.py \
  --dataset musique --limit 10 --expansions 1 --candidate-k 100 --seed-k 10

uv run python experiments/main_results/run_sag2_benchmark.py --help
```

Changing models, chunking or retrieval parameters changes the experiment. Match the model version, corpus, questions, chunking policy and metric units when comparing with published scores.

## Outputs and Resume

Default output layout:

```text
output/sag2/<timestamp>/
├── summary.json
└── <dataset>/
    ├── config.json
    ├── details.jsonl
    ├── metrics.json
    ├── search_results.json
    ├── bm25_results.json
    └── requests/          # Agentic / local reranking modes
```

| File | Content and completion checks |
|---|---|
| `summary.json` | Final per-dataset summary; index-only runs report `indexed` |
| `config.json` | Model, settings, data and code hashes |
| `details.jsonl` | One completed question per line, with retrieval, metrics and usage |
| `metrics.json` | Final dataset metrics, all-evidence recall and usage |
| `search_results.json` | Final retrieved source text per question, for QA or analysis |
| `bm25_results.json` | Initial BM25 results for the same questions |
| `requests/` | Agentic and local request/response records for recovery |

```bash
# Reuse the original datasets, range, model and settings
uv run python experiments/main_results/run_sag2_benchmark.py \
  --dataset musique --limit 10 --concurrency 10 \
  --resume output/sag2/musique-smoke
```

Plain SAG2 resumes completed questions. Agentic and local modes also reuse successful identical requests. Keep different model/configuration runs in separate output directories.

`metrics.json` records the Jev usage: `requests` (completed scoring requests), `judgments` (candidate passages sent to Jev), `input_tokens`, `output_tokens` and their sum `total_tokens`. Per-question usage is in the `jev_usage` field of each `details.jsonl` line (`reranker_usage` in `--mode local`).

## Implementation Details

- **Default settings (Table 4):** BM25 k1 = 1.2, b = 0.75; field weights (title, heading, body) 2, 2, 1; B = 100 new passages per round; K = 10 seed passages per expansion; L = 20 bridge terms per expansion; H = 2 expansion rounds; M = 20 new passages admitted in round r ≥ 2; seed weight 0.5 + 0.5 · s(d)/max s (λ = 0.5); E1 includes the first 10 new passages of C1; E2 includes the 10 highest-scoring passages of U1 with their tentative scores; at most 20 new passages of C2 enter U2. The maximum number of judgments per question is B + (B + K) + (B + 2K) = 330. The same values are frozen in [configs/retrieval.yaml](configs/retrieval.yaml).
- **Tokenization:** Unicode NFKC normalization, lowercasing and stopword removal after tokenization; jieba in search mode preserves connected forms such as `half-ounce` and `A.H.G.` and also indexes their components. Tokens are indexed with the SQLite FTS5 `unicode61` tokenizer; the initial query joins up to 80 distinct question tokens with OR.
- **Term extraction:** consecutive capitalized words within a sentence form one multiword term; a multiword term matches only when the whole normalized phrase occurs contiguously in one field.
- **Decision instruction:** the DM decides whether the candidate itself is necessary evidence in a fully supported answer chain for the original question; the shared context is used only to connect facts. The exact instruction is in `sag2/retrieval/sag2.py`.
- **Chunking:** the four QA datasets use the `one-passage` policy (each source passage is one unit, as in the paper). The sentence chunker (`desktop-sentences-v1`, target 1,200 UTF-16 units) is used for other corpora; EnterpriseRAG-Bench uses `wang-o200k-1200-100`.
- **Evaluation:** R@k is the mean fraction of gold evidence recovered in the top k distinct passages; AE@10 is the fraction of questions with all evidence recovered. EM/F1 follow the shared reader protocol in `benchmark/evaluation/run_sag2_postprocess.py`.

## Documentation

| Document | Content |
|---|---|
| [docs/REPRODUCTION.md](docs/REPRODUCTION.md) | Paper table/figure → source, data, command, output; environment, models, comparison calibers, cost accounting, verification |
| [docs/DATASETS.md](docs/DATASETS.md) | Dataset provenance, licenses, fixed question-ID lists and checksums, preprocessing rules |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Every experiment directory: entry points, configs, outputs |
| [docs/BASELINES.md](docs/BASELINES.md) | Third-party adapters, pinned upstream versions, how to check out upstream code |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Cited-only results, adapter requirements, differences from the paper |
| [docs/MODULES.md](docs/MODULES.md) | Catalog of every module in `sag2/`, `benchmark/`, `experiments/`, `results/` |
| [baselines/README.md](baselines/README.md) | Third-party adapters and how to obtain the upstream code |
| [configs/](configs/) | Frozen paper settings: `models.yaml`, `retrieval.yaml`, `evaluation.yaml` |

## Development

```bash
uv run ruff check
uv run pytest -q
```

`docs/MODULES.md` documents each module; `tests/` covers tokenization, chunking, retrieval, scoring backends, agentic loops and the post-processing statistics.

## License

MIT for this repository; the bundled third-party data and licenses follow their upstream terms (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [datasets/README.md](datasets/README.md) and [datasets/enterprise_frozen/README.md](datasets/enterprise_frozen/README.md)).
