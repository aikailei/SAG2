# Known limitations and differences from the paper

## Results that are cited rather than recomputed

- **Table 1 baseline rows** (NV-Embed-v2, HippoRAG 2, GraphRAG, LinearRAG, SAG,
  HGRAG, IRCoT) come from the original papers or earlier records and are not
  reproduced by this repository. LinearRAG's R@5 is taken from the original record,
  which lists R@10 first; GraphRAG reports no passage recall.
- **Table 3 efficiency** reports the SAG2 row from this code; the other seven
  methods' index time, size, tokens, latency and cost are the paper's measurements.
- **Figure 3 / Table 6** nine-system EnterpriseRAG-Bench comparison: this repository
  reproduces the SAG2 rows and the BM25 baseline (`enterprise_paper_bm25.py`); the
  other systems are cited from the companion `BM25-Wins-at-Scale` work (frozen
  reference files in `results/paper/`).

## Adapter-based baselines need user-provided upstream code

- **KiRAG / CIRAG** (Table 1): the upstream repositories are not bundled. Check them
  out into `baselines/adapters/kirag/upstream` and `baselines/adapters/cirag/upstream` at the pinned commits listed in
  `experiments/main_results/README.md`; KiRAG also needs its published
  `kg_corpus` and `trained_e5_reasoning_chain_aligner` data/models.
- **GraphRAG** (Table 7): the adapter is in `baselines/adapters/graphrag`; the engine is the
  `graphrag==2.0.0` package installed by `uv sync --frozen` in that directory.
- **LinearRAG** (Table 7): the adapter is in `baselines/adapters/linearrag` (GPL-3.0). The
  upstream source is not bundled; clone `DEEP-PolyU/LinearRAG` at commit
  `bcc94e66c221f798801255efba09311d6fbcd8d6` into `baselines/adapters/linearrag/upstream`
  (or set `LINEARRAG_UPSTREAM`). It needs a separate Python 3.10 environment and
  the `en_core_web_trf` spaCy model.

## Differences from the paper's exact runs

- **Parameter sensitivity (Table 5)**: the paper's sweep was run with an earlier
  configuration that protected the first five BM25 passages (F = 5) across rounds.
  That protection has been removed from `sag2/retrieval/sag2.py` (Algorithm 1 has no
  protected passages), so a rerun corresponds to F = 0. The paper's reference R@10
  of 89.23% is the F = 5 value.
- **Seed weight (Table 4)**: the code computes seed weight as
  `0.5 + 0.5 · s(d)/max s` (λ = 0.5), matching Table 4 and the paper's main text.
- **NarrativeQA BGE row (Table 1)**: `bge_es_retrieval.py` covers the three
  multi-hop datasets; the NarrativeQA BGE row is not produced by this script.
- **Table 11 scoring models**: the paper notes that only the Jev row comes from the
  ablation run; the other rows are from earlier runs. The same scripts
  (`--scorer`, `--mode local`) are provided, but per-row provenance is the paper's.
- **Tables 8, 9, 10, 12, 13** (retrieval calls, single-seed trials, bridge-term
  document frequency, hop-count breakdown, error analysis) have no dedicated summary script; they are
  analyses of the main MuSiQue run's `details.jsonl` (and the agentic runs' for
  Table 8).
- **EnterpriseRAG-Bench corpus resolution**: four dsids have two files each in the
  official directory; `prepare_enterprise_corpus.py` picks the file whose body
  matches the frozen corpus text. For one document (`dsid_f292876d…`) the title
  chosen this way differs from the manifest used during the paper's run; the
  document text is the same.

## Service-side and environment notes

- **Decision model**: Jev is called through OpenRouter (`typesafe/jev-1.16`).
  Provider snapshots may change; set `JEV_ACTUAL_MODEL` in `.env` to pin the exact
  model string returned by the service (checked by `run_paper_controls.py`).
- **Reader / agent / judge / embedding endpoints** are user-supplied
  OpenAI-compatible services; the paper's Reader is `Qwen3.6-35B-A3B-FP8`. Results
  depend on the endpoint actually configured.
- **`--first-stage dense` / `--expansion-retrieval dense` and `bge_es_retrieval.py`**
  need an Elasticsearch instance; the default SAG2 path does not.
- **Optional extras**: `--chunk-policy bge-tokens-v1` needs `uv sync --extra bge`;
  `--name-extractor spacy` needs the `ner` extra; `enterprise_paper_bm25.py` needs
  the `bm25` extra and parquet reading needs the `parquet` extra.
- **Data redistribution**: the QA corpora are not redistributed; the 10 MB
  EnterpriseRAG-Bench frozen inputs are, with the caveat in `sag2/NOTICE`.
