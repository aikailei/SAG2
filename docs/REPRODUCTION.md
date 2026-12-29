# Reproduction guide

This document maps every paper result to its source (self-run, adapter + upstream
checkout, or cited), the data manifest, the command and the output to verify. It also
records the environment, model versions, comparison calibers, cost accounting and the
difference between re-aggregating saved outputs and re-running from raw inputs.

Numbers in this repository are the paper's values. Re-running the commands below
reproduces them up to service-side variation (model snapshots, provider queueing);
see [Verifying results](#6-verifying-results).

## 1. Paper result → code map

`Source` is one of: **self-run** (the code that produced the number is in this
repository), **adapter** (this repository provides the adapter/patch; the upstream
project is fetched by the user), or **cited** (the number comes from the original
paper or an earlier record and is not recomputed here).

| Paper result | Source | Data manifest | Command & config | Output & verification |
|---|---|---|---|---|
| **Table 1** — SAG2 row (MuSiQue, 2WikiMultiHopQA, HotpotQA, NarrativeQA) | self-run | `datasets/README.md`; fixed question-ID lists and checksums in `datasets/manifests/` | `uv run python experiments/main_results/run_sag2_benchmark.py --datasets musique 2wikimultihopqa hotpotqa narrativeqa --concurrency 10`, then `uv run python benchmark/evaluation/run_sag2_postprocess.py --suite output/sag2/<run> --datasets musique 2wikimultihopqa hotpotqa narrativeqa --methods sag2 bm25 --reader-concurrency 10` | `output/sag2/<run>/<dataset>/metrics.json` (R@5, R@10, AE@10); `reader/sag2/metrics.json` (EM, F1); `postprocess_statistics.json` (paired bootstrap, Holm) |
| **Table 1** — BM25 row | self-run | same | same run: `metrics.json` → `bm25_metrics`; EM/F1 from `--methods bm25` | `output/sag2/<run>/<dataset>/metrics.json` (`bm25_metrics`), `reader/bm25/metrics.json` |
| **Table 1** — BGE-Large-EN-v1.5 row | self-run | same (three multi-hop datasets) | `uv run python experiments/main_results/bge_es_retrieval.py --datasets musique 2wikimultihopqa hotpotqa` (needs Elasticsearch + `EMBEDDING_*`); EM/F1: `uv run python experiments/agentic_sensitivity/qa_from_search_results.py --dataset <name> --search-results output/sag2/main-table-bge-es/<name>/search_results.json` | `output/sag2/main-table-bge-es/<dataset>/metrics.json`; reader output next to `search_results.json`. The NarrativeQA BGE row is not produced by this script |
| **Table 1** — KiRAG and CIRAG rows | adapter | `datasets/README.md`; upstream checkouts `baselines/adapters/kirag/upstream`, `baselines/adapters/cirag/upstream` at the pinned commits listed in `experiments/main_results/README.md` | `cp baselines/configs/pipeline.yaml configs/musique.yaml` (edit), then `uv run python experiments/main_results/run_pipeline.py run --config configs/musique.yaml` | `<output>/<dataset>/state.sqlite3`, `<output>/summary.json`, `summary.csv` |
| **Table 1** — NV-Embed-v2, HippoRAG 2, GraphRAG, LinearRAG, SAG, HGRAG, IRCoT rows | cited | — | not recomputed in this repository; see the original papers and the settings notes in `README.md` (LinearRAG R@5 is taken from the original record; GraphRAG reports no passage recall) | paper table values |
| **Table 2** — ablation (retriever choice and SAG2 components) | self-run | MuSiQue only | `experiments/main_results/run_sag2_benchmark.py` with `--first-stage dense` (SAG2 (BGE)), default (SAG2 (ours)), `--max-hops 0` (w/o expansion), `--expansion-seed-query` (w/o term selection), `--hop2-no-rescore-history` (w/o final rescoring); `experiments/ablation/run_jev_backend_ablation.py --variant jev_only --candidate-k 330` (w/o expansion, matched budget) and `--variant naive_hops --candidate-k 100 --seed-k 10 --max-hops 2` (JEV only, two hops); `experiments/ablation/run_paper_controls.py` (mode `no_context` = w/o shared context) | `metrics.json` in each output directory; `output/paper-controls/<variant>/` for the controls |
| **Table 3** — efficiency (SAG2 row) | self-run (derived) | MuSiQue | index time/size from `output/sag2/<run>/musique/` (`wall_seconds_this_invocation`, `.cache/musique/*.sqlite` size); tokens/requests/latency from `metrics.json` (`requests`, `judgments`, `input_tokens`, `output_tokens`, `total_tokens`, `mean_query_ms`). Other rows: cited (paper's measurements) | `metrics.json`; cost = input tokens × $0.042 per million (Appendix D of the paper) |
| **Table 6 + Figure 3** — EnterpriseRAG-Bench nine tiers | self-run (SAG2 rows; BM25 row) / cited (other systems) | `datasets/enterprise_frozen/README.md` (tier manifests, checksums); official EnterpriseRAG-Bench directory | per tier: `uv run python experiments/enterprise/prepare_enterprise_corpus.py --tier <N>` → `uv run python experiments/scalability/run_enterprise_scaling.py --tiers <N> ...` → `results/aggregate.py` / `results/plot.py`; combined score: `experiments/enterprise/enterprise_combined_judge.py`; BM25 row: `experiments/enterprise/enterprise_paper_bm25.py`. Other systems: frozen reference in `results/paper/` | `output/enterprise-wang/tiers/<N>/`; summary tables from `results/aggregate.py` |
| **Table 7** — Agentic SAG2 and IRCoT over five retrieval layers | self-run (adapter for GraphRAG / LinearRAG) | MuSiQue; `datasets/manifests/` | `uv run python experiments/agentic_sensitivity/run_experiment.py --datasets musique` (cells in `experiments/agentic_sensitivity/config/cells.json`, hyperparameters in `config/hyperparams.json`); GraphRAG/LinearRAG need `baselines/` setup | `output/agentic_sensitivity/<run>/summary.json`, `table.csv/.xlsx/.md`, per-cell `metrics.json` |
| **Table 5** — K / L / M parameter sensitivity | self-run | MuSiQue | `uv run python experiments/parameter_sensitivity/run_sensitivity.py run` (14 cells), summary: `uv run python experiments/main_results/run_pipeline.py summary --output-dir output/parameter_sensitivity` | `output/parameter_sensitivity/<cell>/`, `summary.json`, `summary.csv`. Paper ran the sweep with F=5 protection; this code corresponds to F=0 (see LIMITATIONS.md) |
| **Table 11** — scoring models | self-run | MuSiQue | `experiments/main_results/run_sag2_benchmark.py --scorer embedding` (BGE cosine), `--scorer qwen-chat`, `--scorer qwen-rank`, `--mode local --reranker qwen|jina` (local or HTTP `/rerank`); the Jev row is the ablation run of Table 2 | `metrics.json` per scorer; outputs under `output/sag2/<run>/` |
| **Tables 8, 9, 10, 12, 13** — additional analyses (retrieval calls, single-seed trials, bridge-term document frequency, hop-count breakdown, error analysis) | self-run (analysis) | MuSiQue / agentic runs | no dedicated summary script is shipped; computed from the main-run `details.jsonl` (and agentic `details.jsonl` for Table 8) | `details.jsonl` of the main runs |
| **Table 4** — default retrieval settings | — | — | not a result table; the defaults are documented in `README.md` (Implementation Details), `configs/retrieval.yaml` and `sag2/retrieval/sag2.py` | — |

Notes:

- `experiments/ablation/run_paper_controls.py` reproduces the eight frozen MuSiQue controls (matched
  budget, no context, lexical final, RM3, RM3 final, GAR, GAR final, SAG2 reference)
  into `output/paper-controls/`. Per-question request caps are shipped in
  `results/paper/request_caps.json`.
- Table 2's "w/o final rescoring" is `--hop2-no-rescore-history`; `--hop2-no-score-context`
  is a further variant that omits tentative scores from the final-round evidence.
- `agentic_sensitivity` also reports `index total time`, token counts and per-question
  timings per retrieval layer (`table.csv/.xlsx/.md`), which covers the agentic cost
  columns of the paper.

## 2. Environment

- **Python**: 3.11+ (tested with 3.11.16), [`uv`](https://docs.astral.sh/uv/) (tested
  with 0.12.5), and a C compiler. `uv sync --frozen` installs the locked environment;
  the SQLite FTS5 scoring extension (`sag2/indexing/native/sag_rank.c`) compiles on first use
  (GCC/Clang on Linux/macOS, MSVC Build Tools on Windows). Shell examples use Bash.
- **No services required for default SAG2**: no Docker, MySQL, Elasticsearch or GPU.
- **Optional services**:
  - Elasticsearch only for `--first-stage dense` / `--expansion-retrieval dense` and
    `experiments/main_results/bge_es_retrieval.py` (`--es-url`, default `http://localhost:9200`);
  - GPU optional for `--mode local` (transformers, or MLX on Apple Silicon) and for
    `baselines/adapters/linearrag`;
  - `baselines/adapters/graphrag` and `baselines/adapters/linearrag` are independent `uv` projects with
    their own lockfiles (LinearRAG needs Python 3.10).
- **Memory / storage**: the index is a single SQLite file per dataset under `.cache/`.
  MuSiQue (11,656 passages) indexes in 25.87 MiB; the 511,959-document EnterpriseRAG
  tier indexes in about 1.7 GiB. Default SAG2 keeps no embedding matrix.
- **Runtime and budget estimates** (Jev only; answer generation excluded):
  - MuSiQue index build 2.36 s; 1,000 questions at concurrency 10 cost $4.27 in total
    (101.69M decision-model input tokens);
  - a 10-question smoke run (`--limit 10`) costs about $0.04;
  - EnterpriseRAG-Bench tiers build in 3.33 s (1,144 documents) to 534.39 s
    (511,959 documents); each tier's 500 questions cost $11.27–$11.62.
- **Paid APIs**: the decision model (Jev) is called through OpenRouter; the Reader,
  agent, judge and embedding endpoints are user-supplied OpenAI-compatible services
  (see `.env.example`).

## 3. Models and retrieval settings

| Role | Model / setting | Where |
|---|---|---|
| Decision model (DM) | `typesafe/jev-1.16` via `https://openrouter.ai/api/alpha/decisions`; answer type `noul`; payload style `stateful` (agentic uses `inline`), instruction style `numbered`, criterion `necessity` | `.env` (`JEV_*`), `sag2/retrieval/sag2.py` |
| Reader (EM/F1) | `Qwen3.6-35B-A3B-FP8`, temperature 0, max output 4096, top-10 deduplicated passages, 4096-token evidence cap, thinking off, up to 6 retries | `benchmark/evaluation/run_sag2_postprocess.py` (`SEARCH_LLM_*`), `experiments/agentic_sensitivity/config/hyperparams.json` (`ANSWER_LLM_*`) |
| Agent (Agentic SAG2) | `gpt-6.1-sol`, Responses API, reasoning effort `high`, at most 3 tool calls, `return_k=20`, `rank_k=10` | `experiments/agentic_sensitivity/config/hyperparams.json`, `LLM_*` |
| IRCoT | at most 3 rounds, 10 paragraphs in prompt, 256 new tokens, RRF ranking, official MuSiQue few-shot examples | `experiments/agentic_sensitivity/config/hyperparams.json`, `experiments/agentic_sensitivity/prompts/ircot_examples.json` |
| Embedding (BGE baselines, GraphRAG build) | `text-embedding-bge-large-en-v1.5`, 1024-d, inputs truncated to 512 tokens | `EMBEDDING_*` |
| Judge (EnterpriseRAG combined) | `JUDGE_LLM_*` endpoint, official EnterpriseRAG-Bench answer-evaluation prompts | `experiments/enterprise/enterprise_official_prompts.py`, `experiments/enterprise/enterprise_combined_judge.py` |
| Local reranker / scorers | `Qwen/Qwen3-Reranker-8B` (or Jina), `--scorer qwen-chat|qwen-rank|embedding` | `.env` (`RERANK_*`), `sag2/retrieval/local_reranker.py`, `sag2/retrieval/qwen_chat_scorer.py`, `sag2/retrieval/embedding_scorer.py` |
| Retrieval defaults | BM25 k1=1.2, b=0.75; field weights 2/2/1; B=100, K=10, L=20, H=2, C=20; max 330 judgments per question | `README.md` (Implementation Details), `configs/retrieval.yaml` |
| Statistics | paired bootstrap 10,000 replicates, seed 20261125, 95% CI, Holm correction | `benchmark/evaluation/run_sag2_postprocess.py` |
| Caching / retry | content-hash request journal (`requests/`), `--resume` with hard config comparison, retries with backoff | `sag2/generation/model_api.py`, `experiments/main_results/run_sag2_benchmark.py` |

## 4. Comparison calibers

- **Shared inputs**: all methods in a comparison use the same corpus, questions,
  `gold_docs` matching and chunking (one-passage for the four QA datasets; 1,200
  o200k-token chunks with 100-token overlap for EnterpriseRAG-Bench).
- **Shared reader**: EM and F1 come from one Reader (Qwen3.6-35B-A3B-FP8) for every
  method; agent/IRCoT answers are recorded only for diagnosis.
- **Metrics**: R@k is the mean fraction of gold supporting passages retrieved among the
  top-k distinct passages; AE@10 is the fraction of questions with all gold passages
  in the top 10. NarrativeQA has no gold evidence and is scored by EM/F1 only.
- **EnterpriseRAG-Bench**: R@5/R@10 are document-level recalls on the 470 labeled
  questions; Combined is the official combined score on the 500 questions; Cost is
  the decision-model charge for the tier's 500 questions, excluding answer generation.
- **Marked differences**: GraphRAG reports no passage recall (dash); LinearRAG R@5 is
  taken from the original record; the File-System Agent is scored by full-corpus
  DocRecall; per-tier entries marked projected or cross-machine in the paper are
  labeled there.
- **Cited vs measured vs derived**: rows marked *cited* in Section 1 are not rerun
  here; *derived* rows (Table 3 SAG2) are computed from `metrics.json` and the index
  file rather than printed by a dedicated script.

## 5. Cost accounting

- **Token accounting**: every run writes `requests`, `judgments`, `input_tokens`,
  `output_tokens` and `total_tokens` into `metrics.json`; per-question usage is in
  the `jev_usage` field of each `details.jsonl` line (`reranker_usage` in
  `--mode local`). Agentic runs additionally record `llm_usage` and provider cost.
- **Price**: the decision-model charge uses **$0.042 per million input tokens**
  (the paper's price; see the Table 6 caption). Cost = input tokens × $0.042 / 10^6.
  Provider-reported `usage.cost` is recorded when the service returns it; otherwise
  the price table in `experiments/agentic_sensitivity/config/hyperparams.json` (`pricing`) is used; if neither is available
  the field stays empty.
- **Boundary**: index build and query are separated. SAG2 indexing calls no model
  (0 tokens, 0 cost); the "Build (s)" column is index construction time only. The
  per-tier Cost column covers the tier's 500 questions. Answer generation is
  excluded everywhere except the File-System Agent in Figure 3.
- **Embedding**: embedding calls are not part of the decision-model cost and are not
  included in the Cost column.
- **Caching**: identical requests are journaled and reused on reruns; cached
  requests are not re-billed by the local accounting. Timing is wall-clock at
  concurrency 10; storage is the SQLite index file size.

## 6. Verifying results

Two levels of verification:

1. **Re-aggregate from saved outputs** (should match the paper tables exactly):
   - QA runs: `metrics.json` and `reader/*/metrics.json` are recomputed from
     `details.jsonl`; `benchmark/evaluation/run_sag2_postprocess.py` recomputes EM/F1 and the paired
     bootstrap from the saved retrieval results.
   - Main-table baselines and parameter sensitivity: `experiments/main_results/run_pipeline.py summary`
     recomputes `summary.json/.csv` from `state.sqlite3`.
   - EnterpriseRAG scaling: `results/aggregate.py` re-reads the per-tier
     outputs and prints the table used in the paper.
2. **Re-run from raw inputs**: the commands in Section 1 rebuild indexes from the
   pinned datasets and query the live endpoints. Expect small differences from
   service-side variation (model snapshot updates, provider queueing, retries).
   Retrieval is deterministic given the decision-model scores; set `JEV_ACTUAL_MODEL`
   to pin the exact returned model string, and keep runs with different models in
   separate output directories.
