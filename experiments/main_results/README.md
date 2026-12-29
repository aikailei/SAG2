# experiments/main_results — main-table rows (SAG2, BM25, BGE, KiRAG, CIRAG)

Entry points for Table 1:

| File | Row / step |
|---|---|
| `run_sag2_benchmark.py` | SAG2 and BM25 rows (and Agentic / local modes); also `--index-only`, `--download` |
| `benchmark/evaluation/run_sag2_postprocess.py` | Reader EM/F1, paired bootstrap and Holm over a finished suite |
| `bge_es_retrieval.py` | BGE-Large-EN-v1.5 row (Elasticsearch) |
| `run_pipeline.py` | KiRAG / CIRAG / SAG2 rows through the harness pipeline |

## run_pipeline.py (KiRAG / CIRAG / SAG2 pipeline)

Plugs the two third-party repositories (`baselines/adapters/kirag/upstream`,
`baselines/adapters/cirag/upstream`) in as black-box subprocesses under the main
experiment's protocol and produces R@k, AE@10, EM and F1 on MuSiQue /
2WikiMultiHopQA / HotpotQA / NarrativeQA, together with build- and retrieval-stage
time, token and retry details.

Neither third-party repository is distributed with this repository. Check them out
into the pinned commits listed below (see "Environment") and prepare their
environments, data and models there; use of third-party code follows each
repository's upstream LICENSE.

### Usage

`baselines/configs/pipeline.yaml` is the overall control file. Copy it, edit the copy,
and load it:

```bash
cp baselines/configs/pipeline.yaml configs/musique.yaml     # then edit run.datasets / run.output_dir
uv run python experiments/main_results/run_pipeline.py run --config configs/musique.yaml
```

A copy can also `extends: pipeline.yaml` and only override the fields it changes.

The code entry point is `harness.experiment.Experiment`; the CLI is a thin wrapper:

```python
from harness.experiment import Experiment

with Experiment.from_yaml("configs/musique.yaml", limit=20) as experiment:
    experiment.run()          # build + retrieve/answer + summarize
    print(experiment.summary())
```

Different experiments are different YAML files; the code needs no changes.

### Commands

| Command | Purpose |
| --- | --- |
| `run` | build → retrieve/answer → summarize |
| `build` | build stage only |
| `retrieve` | retrieve/answer only (after a successful build) |
| `summary` | recompute `summary.json` / `summary.csv` from SQLite |
| `status` | per-dataset/baseline question status and failure reasons |
| `rerun` | rerun only failed questions (`--qid` for a single question) |

Common switches: `--datasets`, `--baselines`, `--limit`, `--concurrency`, `--force`,
`--only-failed`.

### Summarizing a parameter-sensitivity sweep by directory

From the repository root, the following summarizes the MuSiQue / SAG2 single-parameter
experiments in a directory:

```bash
.venv/bin/python experiments/main_results/run_pipeline.py summary \
  --output-dir output/parameter_sensitivity
```

`--output-dir` points at the root holding the per-configuration subdirectories. Each
group's database is `<root>/<config name>/musique/state.sqlite3`. The command
recomputes `summary.csv` and `summary.json` from the recorded rows and writes them
back to the given root. The CSV is grouped by K, L, C; the shared center point appears
once on each axis. The command starts no experiment and does not merge main-table
baseline results.

A single group still uses `summary --config <config file>` and summarizes its
`run.output_dir`. `--output-dir` applies to `summary` only and is mutually exclusive
with `--config`, `--datasets` and `--baselines`.

### Status and artifacts

- All intermediate state lives under `run.output_dir`, per dataset:
  `<output>/<dataset>/state.sqlite3` (one row per question: status, answer, ranking,
  latency, tokens, error type and message) and `<output>/<dataset>/logs/*.log`.
- Failed questions stay in the database; `status` shows them, `rerun` / another
  `retrieve` retries them automatically.
- Summaries are written to `<output>/summary.json` and `summary.csv`.
- Each external repository's own index lives in its `caches/<dataset>/`, also not in
  git.

### Index cache (shared SAG2 directory)

SAG2 has a single build-index root: `.cache/`. Every experiment — this pipeline,
the `parameter_sensitivity` K/L/C sweep, `agentic_sensitivity`, the enterprise index —
reads and writes here with a fixed layout:

```
.cache/
├── <dataset>/                                  # one directory per dataset
│   ├── <dataset>.sqlite                        # local index addressed by corpus + chunking content
│   ├── <sha16>-<policy>-<chars>-v<schema>.sqlite   # content-addressed index of the harness worker
│   ├── <dataset>.one-passage.sqlite            # other chunking/tokenizer settings of the same dataset
│   ├── <dataset>.one-passage.build.json        # matching build-time record
│   └── bge/                                    # BGE embedding cache of the dataset
└── enterprise/                                 # EnterpriseRAG index and tier indexes
```

Rules:

- New experiments must not create their own index directories (e.g.
  `output/<exp>/index`); point `baselines.sag2.cache_dir` at `.cache` and the
  pipeline's `BaselineAdapter` adds the dataset level itself.
- The index file name is determined by corpus SHA256, chunking policy, chunk length
  and `INDEX_SCHEMA`, so different experiments on the same dataset hit the same file
  and reuse it without rebuilding.
- `<dataset>/bge/` is likewise isolated per dataset.
- The whole directory is covered by `.gitignore` (`.cache/`); delete a dataset
  directory to force a rebuild.

### Environment

- The main flow uses the repository's `.venv`.
- From the repository root, check out [KiRAG](https://github.com/jyfang6/kirag/tree/cd17e6d2114b1fda95e68160cbddacdb13f25c16) and [CIRAG](https://github.com/52566rz/CIRAG/tree/d78caa0d1e958814212fc59bfae777b1aac22718) into `baselines/adapters/kirag/upstream` and `baselines/adapters/cirag/upstream` respectively. The links point at the commits used for this evaluation.
- Download KiRAG's released `kg_corpus` and `trained_e5_reasoning_chain_aligner` into the KiRAG root. [Upstream data and models](https://osf.io/qw594/files/osfstorage)
- KiRAG uses `baselines/adapters/kirag/upstream/.venv` (Python 3.11 + torch 2.2.1+cu118, see that directory's `requirements.txt`).
- CIRAG uses `baselines/adapters/cirag/upstream/.venv`.
- Model and embedding endpoints are read from `.env`; fields set in the YAML
  override `.env`.

### Dataset notes

- NarrativeQA uses `datasets/narrativeqa{,_corpus}.json`: there are no source
  annotations, so R@/AE@ are not computed and EM/F1 uses R@5 evidence only
  (`retrieval_metrics: false`).
- For MuSiQue / 2Wiki / HotpotQA, KiRAG directly reuses the bundled KG cache
  (`kg_corpus/<dataset>/`), re-aligned to our document ids by title + body during the
  build; NarrativeQA has no cache, so the build stage extracts with a local model on
  the fly.
