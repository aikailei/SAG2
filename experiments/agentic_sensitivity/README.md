# Agentic retrieval-layer sensitivity experiment

Fix the agent layer and vary only the retrieval layer, to measure how one agent loop
behaves over different retrieval entries.

| Dimension | Values |
|---|---|
| Datasets | MuSiQue (default) / 2WikiMultiHopQA / HotpotQA |
| Agent layer | `agentic` (the native tool loop of `sag2/generation/agentic_sag2.py`), `ircot` (IRCoT interleaved retrieve–think) |
| Retrieval layer | `bm25`, `bge`, `graphrag`, `linearrag`, `sag2` |
| Hyperparameters | `config/hyperparams.json` |
| Result tables | `table.csv` / `table.xlsx` / `table.md` |

Every dataset × agent × retrieval layer × preset × top-k combination gets its own
`config.json`, per-question `details.jsonl` and summary `metrics.json`. When comparing
retrieval methods under the same agent and preset, the reader, EM/F1 definition and
hyperparameters are shared.

## Layout

```
experiments/agentic_sensitivity/
├── config/hyperparams.json     # single source of hyperparameters
├── config/cells.json           # preset definitions and method/agent lists
├── backends/                   # five retrieval-layer adapters
│   ├── bm25.py  bge.py  sag2_backend.py
│   ├── graphrag.py  linearrag.py  remote.py
├── workers/graphrag_worker.py  # GraphRAG subprocess protocol
├── agents/                     # fixed agent layer
│   ├── agentic.py  ircot.py  llm.py
├── prompts/ircot_examples.json # IRCoT few-shot (official MuSiQue examples)
├── corpus.py metrics.py accounting.py reader.py
├── build.py runner.py report.py xlsx.py
├── run_experiment.py           # main entry point
├── qa_from_search_results.py   # unified scoring for an existing search_results.json
└── smoke.py                    # offline end-to-end smoke test (no external services)
```

External methods stay in their own projects; this framework only calls them through
subprocesses:

- `baselines/adapters/graphrag` (GraphRAG local search; engine installed as `graphrag==2.0.0`)
- `baselines/adapters/linearrag` (adapter; upstream checkout required, see its README)

## Preparation

### 1. Data

```bash
cd SAG2
uv run python experiments/main_results/run_sag2_benchmark.py --download --index-only
```

MuSiQue lands in `datasets/musique.json` + `datasets/musique_corpus.json` (11,656
passages).

### 2. `.env`

The framework reads these keys (same as the other scripts; no extra secret files):

| Purpose | Keys |
|---|---|
| Agent LLM | `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API` / `LLM_API_KEY` / `LLM_REASONING_EFFORT` |
| Reader (unified, for EM/F1) | `ANSWER_LLM_BASE_URL` / `ANSWER_LLM_MODEL` / `ANSWER_LLM_API_KEY`; falls back to the Qwen endpoint in the hyperparameters |
| SAG2 scoring | `JEV_BASE_URL` / `JEV_MODEL` / `OPENROUTER_API_KEY` (or `JEV_API_KEY`) |
| BGE and GraphRAG build | `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL_NAME` / `EMBEDDING_API_KEY` |
| External project overrides | `GRAPHRAG_ROOT` / `LINEARRAG_ROOT` (default `<repo>/baselines/<method>`); `GRAPHRAG_PYTHON` / `LINEARRAG_PYTHON` (default each project's `.venv/bin/python`); `LINEARRAG_UPSTREAM` (LinearRAG upstream checkout) |

Missing `EMBEDDING_*` only raises an error when BGE/GraphRAG is actually used;
BM25/SAG2 are unaffected. GraphRAG build uses Chat Completions. If the agent model
only supports Responses, first build with a Chat-Completions model
(`--methods graphrag --build-only`), then switch the agent model and reuse the index.

### 3. External method environments

```bash
# GraphRAG
cd baselines/adapters/graphrag && uv sync --frozen

# LinearRAG (Python 3.10): adapter + upstream checkout at the pinned commit
cd baselines/adapters/linearrag
git clone https://github.com/DEEP-PolyU/LinearRAG upstream
git -C upstream checkout bcc94e66c221f798801255efba09311d6fbcd8d6
uv venv --python 3.10 && uv sync
.venv/bin/python -m spacy download en_core_web_trf
```

## Running

```bash
cd SAG2
PY=.venv/bin/python

# 1) Show the plan and hyperparameters without running
$PY experiments/agentic_sensitivity/run_experiment.py --dry-run

# 2) Offline smoke test: synthetic data + fake models, agentic/IRCoT × BM25, writes tables
$PY experiments/agentic_sensitivity/smoke.py

# 3) Build indexes only (GraphRAG/LinearRAG/BGE), no questions
$PY experiments/agentic_sensitivity/run_experiment.py \
    --datasets musique --methods graphrag linearrag bge --build-only

# 4) Full run: 5 retrieval layers × 2 agents × paper presets
$PY experiments/agentic_sensitivity/run_experiment.py --datasets musique

# If an index exists but has no recorded full build time, rebuild once
$PY experiments/agentic_sensitivity/run_experiment.py --datasets musique --build-only --rebuild

# 5) Partial run (first 20 questions to verify the chain)
$PY experiments/agentic_sensitivity/run_experiment.py \
    --datasets musique --methods bm25 sag2 --agents agentic ircot --limit 20

# 6) Resume an interrupted run (same arguments, same output directory)
$PY experiments/agentic_sensitivity/run_experiment.py \
    --datasets musique --resume output/agentic_sensitivity/<run>

# 7) Rebuild the tables from an existing summary.json
$PY experiments/agentic_sensitivity/run_experiment.py \
    --report-only output/agentic_sensitivity/<run>
```

Output:

```
output/agentic_sensitivity/<run>/
├── summary.json
├── table.csv / table.xlsx / table.md
├── build/<dataset>/build_<method>.json
└── <dataset>/<agent>/<method>/<preset>/k<return_k>-rank<rank_k>/
    ├── config.json
    ├── details.jsonl
    ├── metrics.json
    └── requests/<question_index>/...
```

`details.jsonl` has one line per question with the agent's final output, the reader's
raw output and parsed answer, final evidence, per-stage usage, per-question latency
and failure reason. `requests/<question_index>/` stores the Agentic / IRCoT dialogue
trajectory and model requests/responses. Resuming with the same configuration
restores from the per-question records and replays identical saved requests for
unfinished questions. Use a new output directory when switching models. Each default
run gets its own directory; the actual model and effective parameters are recorded in
each cell's `config.json`.

## Retries and rerunning failures

- When the Reader cannot parse a valid answer, it asks the same question again with a
  correction instruction (`reader.retries` defaults to 6, i.e. up to 7 requests).
- When the Agentic loop produces empty content in the no-tools round, that round is
  sent once more automatically.
- `--rerun-failed` reruns only questions that errored or where the agent fell back;
  matching cached requests are moved aside to `*.failed-<stamp>` so the endpoint is
  really queried again. An empty answer means no answer was found in the evidence — it
  is not a failure and is not rerun; it is recorded separately in `summary.json`.
- After running methods separately, `collect_summary.py` rebuilds `summary.json` and
  the three tables from all cells; it recomputes empty answers and `agent_failures`
  from `details.jsonl`, so cells from older definitions are corrected too.

## Hyperparameters and presets

`config/hyperparams.json` is the single source of hyperparameters:

| Group | Key values |
|---|---|
| Retrieval | `candidate_k=100`, `seed_k=10`, `max_hops=2`, `expansion_term_limit=20`, `hop2_incoming_cap=20`, `payload_style=inline`, `criterion=necessity` |
| Chunking | `one-passage` (each source passage is one unit; `chunk_chars` is kept only for parity) |
| Agent | at most `max_tool_calls=3` searches, `return_k=20`, `rank_k=10` |
| IRCoT | at most `max_rounds=3` searches, `return_k=20`, `rank_k=10`, `paragraphs_in_prompt=10` |
| Reader | Qwen3.6-35B-A3B-FP8, `temperature=0`, `max_tokens=4096`, evidence cap 4,096 o200k tokens, top 10 passages |
| Evaluation | `R@1/2/5/10`, `AE@10`, paired bootstrap (10,000 replicates, seed 20261125) |

Presets are in `config/cells.json`; `return_k` is always 20 and only `rank_k` is swept:

- `rank2` / `rank5` / `rank10` (all three by default): every search returns 20 passages
  and the agent finally ranks 2 / 5 / 10. R@k is only computed for `k <= rank_k`, so
  `rank2` has R@1–R@2 and `rank5` has R@1–R@5; the target row with R@2/5/10 and AE@10
  complete comes from `rank10`.

The first round searches with the original question. The model may answer directly
after any round of searching; after the limit it gives the final answer. IRCoT
interleaves the evidence of all rounds to the model and combines round rankings with
Reciprocal Rank Fusion by default; `ircot.ranking=earliest_first` keeps the order of
first appearance instead.

```bash
# Run a single preset
$PY experiments/agentic_sensitivity/run_experiment.py --presets rank10
```

## Metrics and cost accounting

Target table column ← field in this framework:

| Table column | Source |
|---|---|
| R@2 / R@5 / R@10 | fraction of gold documents among the top-k distinct documents of the agent's final ranking (or IRCoT's accumulated evidence) |
| AE@10 | whether the top 10 distinct documents cover all gold |
| EM / F1 | unified reader answer vs all gold answers (including `answer_aliases`, best match; 2Wiki/HotpotQA use the yes/no rule), identical to the shared evaluation |
| index total time | seconds from the start of index construction to completion. GraphRAG / LinearRAG count from Step_1 and exclude Step_0 data preparation (recorded separately as `prepare_seconds`). BGE ends when all corpus embeddings finish. BM25 and SAG2 share the measurement of the same SQLite build |
| index prompt / complement token | LLM input / output tokens of the whole build. GraphRAG reports them from its build phase. LinearRAG currently uses only local embeddings and spaCy NER, so it is 0 like BM25, BGE and SAG2 |
| ave query time | per-question time from entering the single-question agent flow to the unified reader finishing or failing, arithmetic mean, including failed questions |
| mean calls per question | mean number of searches actually issued per question. Failed searches count; unexecuted tool requests do not |
| query prompt / complement token | total agent/IRCoT input / output tokens of the cell (including the final answer) plus the unified reader's input / output. The detail table still lists agent and reader usage separately |
| jev prompt token / jev cost($) | Jev input tokens counted separately. The SAG2 cost is left for manual filling; the other methods report 0 in these two columns |
| failed questions | questions where the agent or reader errored or the reader did not produce a parseable complete answer |

When the server does not return a token count, the corresponding total in the main
table is left empty; per-question records keep the usage that was returned and the
number of missing reports.

Cost prefers the server-returned `usage.cost`; when a self-hosted endpoint returns no
cost, the `pricing` table in `hyperparams.json` (`{model: {input_per_mtok,
output_per_mtok}}`) is used; if neither is available the field stays empty — never
guessed.

Failed questions count as 0 in the EM/F1 denominator, keeping the evidence and model
usage obtained. When the reader fails, recall is still computed from the ranking
obtained; when the agent delivers no ranking, it is scored as an empty ranking.
`metrics.json` also records `agent_failures`, counting only questions where the model
output / tool loop fell back. An empty answer means there was no answer in the
evidence (nothing retrieved) — not a failure; it is recorded in `empty_answers`, with
per-question details under `empty_answers.questions` in `summary.json`.

## Design notes and known differences

- **SAG2 goes the native path**: `SAG2Tool` passes the agent's relation state as the
  JEV context to `search_sag2`, exactly as in the paper's agentic setting; the other
  four retrievers ignore that context.
- **Document ids are 0-based corpus row indices everywhere**. `CorpusIndex` is
  1-based internally and the adapter subtracts 1; GraphRAG CSV `id`s and LinearRAG
  passage prefixes are already 0-based.
- **BGE does not use ES**: it uses the HTTP embedding endpoint from `EMBEDDING_*`
  plus local cosine, with vectors cached by corpus fingerprint in
  `.cache/<dataset>/bge/`. With `numpy` installed it is much faster (pure Python
  gives the same result, slower).
- **GraphRAG returns text units only**: community reports / entity paragraphs from
  local search are not corpus passages; they are filtered by `text_units.parquet` and
  mapped back to documents. The returned count can be smaller than k — that is the
  method's own behavior.
- **LinearRAG uses its own embedding** (default `all-mpnet-base-v2`, as in the
  original method), different from the BGE baseline vectors; set
  `LINEARRAG_EMBEDDING_MODEL` to unify the embedder.
- **Unified reader**: the answers generated by the agent/IRCoT itself are recorded
  only in the `agent_answer` diagnostic field; the EM/F1 in the tables always comes
  from the unified reader.
- **IRCoT few-shot examples come from the official demonstrations**:
  `prompts/ircot_examples.json` holds the 20 examples of the official repository's
  MuSiQue 2-distractor setting, verbatim except that `Q:` / `A:` are replaced by the
  framework's `Question:` / `Thought:`. The set is about 11k tokens and is included
  in every IRCoT round. Switch to the official prompt of another dataset when
  changing datasets, otherwise that column is not directly comparable to the paper.
- **The one-passage index is stored separately**: `<dataset>.one-passage.sqlite`,
  never overwriting the default-policy index.
- **Index cache reuses the first build's measurement**. When a historical index lacks
  the full build time or tokens, rebuild with `--rebuild`. Loading a cached index is
  handled separately from build time.

## Tests

```bash
cd SAG2
.venv/bin/python -m pytest tests/test_agentic_sensitivity.py -q
.venv/bin/python experiments/agentic_sensitivity/smoke.py
```

Coverage: recall/AE/EM/F1 definitions, 0-based document mapping, the agent tool loop,
IRCoT stop conditions, the subprocess NDJSON protocol, target-table columns,
hyperparameter flattening, failure scoring.
