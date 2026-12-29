# LinearRAG (external method)

LinearRAG used as a **retrieval layer** for the SAG2 agentic-sensitivity
experiments. It is not a QA pipeline here: retrieval returns ranked corpus rows,
and the benchmark's unified reader + metrics score every method identically.

Upstream: <https://github.com/DEEP-PolyU/LinearRAG>, pinned at commit
`bcc94e66c221f798801255efba09311d6fbcd8d6` (see `UPSTREAM.md`), licensed GPL-3.0.
The upstream source is **not bundled**; this directory contains only the adapter.

## Layout

| Path | Purpose |
|---|---|
| `linearrag_benchmark/` | our integration: dataset conversion, cached engine, NDJSON server |
| `reproduce/Step_0..3` | prepare / build / retrieve / QA, same shape as the other external methods |
| `upstream/` | upstream checkout (created by you, gitignored) |
| `caches/<dataset>/` | build artifacts: embedding parquet, NER results, `LinearRAG.graphml`, manifests |
| `outputs/<dataset>/` | retrieval (`search_results.json`) and QA results |

## Environment (once)

The pinned dependencies predate Python 3.11 wheels, so this project gets its own
Python 3.10 environment:

```bash
cd baselines/adapters/linearrag
git clone https://github.com/DEEP-PolyU/LinearRAG upstream
git -C upstream checkout bcc94e66c221f798801255efba09311d6fbcd8d6
uv venv --python 3.10
uv sync --frozen
# spaCy NER model used by the paper (about 400 MB)
.venv/bin/python -m spacy download en_core_web_trf
```

The adapter imports `src.LinearRAG` and `src.config` from the upstream checkout at
`upstream/` (or `LINEARRAG_UPSTREAM` if set).

Environment variables (all optional):

| Variable | Default | Meaning |
|---|---|---|
| `LINEARRAG_UPSTREAM` | `<project>/upstream` | upstream LinearRAG checkout |
| `LINEARRAG_EMBEDDING_MODEL` | `all-mpnet-base-v2` | sentence-transformers model name or local path |
| `LINEARRAG_SPACY_MODEL` | `en_core_web_trf` | spaCy pipeline used for entity extraction |
| `LINEARRAG_DEVICE` | `auto` | `cuda` / `cpu` / `auto` |
| `LINEARRAG_WORKING_DIR` | `<project>/caches` | embedding / NER / graph cache |
| `LINEARRAG_MAX_WORKERS` | `16` | NER and embedding workers |
| `LINEARRAG_VECTORIZED` | `0` | `1` = upstream matrix-based retrieval (needs GPU) |

`all-mpnet-base-v2` is downloaded by `sentence-transformers` on first use; set the
variable to a local directory when the machine has no HuggingFace access.

## Standalone run

```bash
cd baselines/adapters/linearrag
uv run python reproduce/Step_0_prepare_dataset.py --dataset musique
uv run python reproduce/Step_1_build_index.py   --dataset musique
uv run python reproduce/Step_2_retrieve.py      --dataset musique --top-k 20
uv run python reproduce/Step_3_qa_eval.py       --dataset musique \
    --search-results outputs/musique/search_results.json
```

Step 3 re-execs the SAG2 environment (`.venv`), because the unified reader
lives there. Set `SAG2_PYTHON` to override the interpreter path.

## Used by the SAG2 framework

`experiments/agentic_sensitivity` starts one long-lived worker per run:

```bash
.venv/bin/python -m linearrag_benchmark.serve \
    --dataset musique --chunks dataset/musique/chunks.json
```

It prints one `{"event":"ready",...}` line, then answers one JSON request per
line. Each response carries `doc_id` (the corpus row index written by Step 0),
which is how the benchmark maps passages back to gold documents.

## Notes / known differences from the upstream pipeline

- `retrieval_top_k` is set per request, so every method in a comparison returns
  the same number of passages.
- Retrieval never calls an LLM. Entity extraction is spaCy, linking is
  embedding-based, so building the index has **no LLM cost**.
- If the question has no recognized entities (or they are missing from the
  graph), upstream falls back to dense passage retrieval; the same fallback is
  kept here.
- The working directory is keyed by `benchmark_manifest.json` (corpus hash +
  model names). Changing the corpus or models requires `--rebuild`.
