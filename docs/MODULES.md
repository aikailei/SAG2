# Module catalog

Two notes on conventions. First, modules are imported by bare name (`import sag2`,
`from harness.config import ...`); entry points put the repository root on `sys.path`
and `import pathsetup`, which adds every module directory (`sag2/retrieval`,
`sag2/indexing`, `sag2/generation`, `sag2/utils`, `benchmark/datasets`,
`benchmark/evaluation`, `experiments`, `baselines/adapters`). The same list is in
`[tool.pytest.ini_options] pythonpath`. Second, paths below are relative to the
repository root unless noted otherwise.

## Core libraries (imported by other scripts; not run standalone)

| File | Purpose | Output | Calls a model? | Notes |
| --- | --- | --- | --- | --- |
| sag2/retrieval/sag2.py | SAG2 core: lexical retrieval + necessary-evidence scoring + JEV client | none (library) | JEV (`JevClient`) | largest module in the repository |
| sag2/utils/fileio.py | Shared JSON/JSONL helpers: `compact_json`/`read_json`/`read_jsonl`/`write_json`/`write_jsonl` | none (library) | none | imported by 5 scripts |
| sag2/retrieval/sag2_common.py | Shared offline analysis: algorithm constants, index opening, JEV client, per-hop metric reconstruction | none (library) | JEV (`RecordingJev`) | used by `run_sag2_benchmark.py` and others |
| sag2/indexing/sag2_rank.py | Compile/load the local FTS5 BM25 ranking extension | none (library) | none | once per platform/source |
| sag2/retrieval/sag2_controls.py | Retrieval protocols for the MuSiQue controls + persistent model records | none (library) | JEV (`DirectoryCachedJev`) | feedback expansion, weighted BM25, BM25 graph |
| sag2/indexing/chunking.py | Sentence-preserving chunker (default policy) | none (library) | none | default policy `desktop-sentences-v1` |
| sag2/indexing/chunking_bge.py | Chunk by BGE tokenizer token count | none (library) | none (local vocabulary counting) | policy `bge-tokens-v1`; needs `uv sync --extra bge` |
| sag2/indexing/chunking_wang.py | EnterpriseRAG-Bench nine-tier chunker `wang-o200k-1200-100` | none (library) | none | |
| sag2/retrieval/dense_retriever.py | ES kNN dense retriever (embedding endpoint) | none (library) | dense embedding | replaces the round-0 and expansion candidate source; also provides `EmbeddingClient` for the embedding scorer |
| sag2/retrieval/dense_onepassage_es.py | One-passage ES dense retriever for the agentic dense tool | none (library) | embedding | |
| sag2/retrieval/embedding_scorer.py | BGE embedding cosine similarity as the scorer (`--scorer embedding`) | none (library) | dense embedding | trace stage is still named `jev` |
| sag2/retrieval/qwen_chat_scorer.py | Local OpenAI-compatible chat model as the scorer (`--scorer qwen-chat`) | none (library) | judge LLM | writes candidate_id→0..1 JSON |
| sag2/retrieval/local_reranker.py | Local weights / MLX / HTTP `/rerank` engine + LocalScorer adapter | none (library) | local reranker | `HF_HUB_OFFLINE` pinned |
| sag2/generation/model_api.py | Vendor-neutral HTTP requests + local replay + usage accounting | none (library) | none (HTTP plumbing) | `RequestJournal` replays by request sha256 |
| sag2/generation/agentic_sag2.py | Native API tool-calling wrapper around SAG2 | none (library) | LLM (agent) | prompts in `prompts/` |
| benchmark/datasets/benchmark_data.py | Load the four paper datasets (musique/2wikimultihopqa/hotpotqa/narrativeqa) | none (library) | none | `DatasetLoader` |
| sag2/utils/sample_identity.py | Strict identity checks for external result files; never infers ids from rows | none (library) | none | |
| sag2/indexing/enterprise_index.py | Read-only opening of the full EnterpriseRAG index | none (library) | none | never writes the database |
| experiments/enterprise/enterprise_official_prompts.py | EnterpriseRAG-Bench official evaluation prompts, verbatim | none (library) | none | upstream sha256 noted |
| sag2/generation/chat_client.py | OpenAI-compatible chat/completions client | none (library) | chat LLM | shared by Reader / judge |
| sag2/retrieval/bge_embedder.py | BGE embedding client (`Embedder`, `cached`, `sha`) shared by `bge_es_retrieval.py` | none (library) | embedding | batch HTTP + on-disk vector cache |

Subdirectories:

- **sag2/indexing/native/** — `sag_rank.c` + `sqlite3.h` + `sqlite3ext.h`: C source of the
  FTS5 BM25 ranking extension, compiled and loaded by `sag2_rank.py`. Calls a model: none.
- **sag2/indexing/assets/** — `bge-large-en-v1.5-vocab.txt` (BGE WordPiece vocabulary, 30,523
  entries, used by `chunking_bge.py` to count tokens) + `README.md`. Calls a model: none.

## Main entry points

| File | Purpose | Output | Calls a model? | Notes |
| --- | --- | --- | --- | --- |
| experiments/main_results/run_sag2_benchmark.py | Run SAG2 / Agentic SAG2 on the four paper benchmarks | `output/sag2/<run>/<dataset>/{config.json,details.jsonl,metrics.json,search_results.json,bm25_results.json}` + suite `summary.json` | JEV (default); agentic→LLM; `--scorer`→embedding/qwen-chat/local | supports `--resume` |
| benchmark/evaluation/run_sag2_postprocess.py | Read a finished SAG2 suite, run the Reader, EM/F1 and paired bootstrap/Holm | `<run>/<dataset>/reader/{sag2,bm25}/`, `postprocess_statistics.json` | Reader LLM | never calls or changes SAG2/JEV retrieval decisions |
| experiments/enterprise/build_enterprise_index.py | Build and verify the full local EnterpriseRAG index | `output/enterprise/index` + `.cache/enterprise/enterprise.sqlite` | none | explicitly no model calls |
| experiments/enterprise/run_enterprise.py | Official EnterpriseRAG recall evaluation + per-category report | `output/enterprise/<tier>/` | JEV | |
| experiments/ablation/run_paper_controls.py | Frozen paper controls (MuSiQue) | `output/paper-controls/` | JEV | per-question request caps in `results/paper/request_caps.json`; resumable |

## Experiment tools

| File | Purpose | Output | Calls a model? | Notes |
| --- | --- | --- | --- | --- |
| experiments/enterprise/enterprise_combined_judge.py | EnterpriseRAG official combined scoring (reader + judge) | per-tier combined score | judge LLM (reader + judge) | |
| experiments/enterprise/enterprise_paper_bm25.py | Reproduce the BM25-Wins-at-Scale BM25 baseline | per-question `qst_*.json` (top-k chunks) | none (local BM25) | single tier; needs the `bm25` extra |
| experiments/agentic_sensitivity/ | Agentic / IRCoT × five retrieval layers (BM25, BGE, GraphRAG, LinearRAG, SAG2) | `output/agentic_sensitivity/<run>/` (per-question details, metrics, table.xlsx) | agent LLM + reader LLM; SAG2→JEV; BGE/GraphRAG→embedding | see its README; external methods under `baselines/` |
| experiments/parameter_sensitivity/ | K / L / C parameter sweep on MuSiQue | `output/parameter_sensitivity/<config>/` + `summary.{json,csv}` | JEV + reader LLM | see its README |
| experiments/main_results/ | Main-table baselines (KiRAG / CIRAG / SAG2) build→retrieve→reader pipeline, per-question SQLite journal, resume | `output/main_table_baselines/<dataset>/` | LLM + embedding (baselines) + reader LLM | upstream repos are not bundled, see its README; the `harness` package is also reused by `parameter_sensitivity` |
| experiments/ablation/run_jev_backend_ablation.py | Jev-only and naive two-hop ablations (MuSiQue) | `output/sag2/ablations-*/<variant>/` | JEV | single-shot large pool / naive two-hop |
| experiments/scalability/run_enterprise_scaling.py | EnterpriseRAG-Bench nine-tier scaling driver (index → retrieve → QA) | `output/enterprise-wang/tiers/<N>/` | JEV + reader + judge | resumable per step |
| experiments/enterprise/prepare_enterprise_corpus.py | Generate the nine-tier EnterpriseRAG-Bench corpus directories | `output/enterprise-wang/` | none | reads the frozen tier manifests; file names come from the official EnterpriseRAG-Bench directory |
| results/aggregate.py | Per-tier statistics and cost tables | `output/enterprise-wang/` | none | |
| results/plot.py | Nine-tier scaling figure | `output/enterprise-wang/` | none | |
| experiments/main_results/bge_es_retrieval.py | BGE-Large-EN-v1.5 dense retrieval baseline (writes and queries Elasticsearch) | `output/sag2/main-table-bge-es/<dataset>/` | embedding | |

## Duplicated implementations that were deliberately not merged

1. **Three recall metric functions** — `sag2/retrieval/sag2_common.py:167` `stage_metrics`,
   `experiments/main_results/run_sag2_benchmark.py:417` `recall_metrics`,
   `experiments/ablation/run_paper_controls.py:63` `metrics`. They differ in rounding (only
   `stage_metrics` rounds to 4 decimals), in the empty-gold case (only `stage_metrics`
   returns an empty table), in AllEvidence semantics (`issubset` vs `found == gold`)
   and in metric-name prefixes (`recall_metrics` has a configurable `prefix`).
2. **`experiments/enterprise/enterprise_paper_bm25.py` tokenizer** — `STOPWORDS` (28-word list) +
   `WORD = re.compile(r"[a-z0-9]+")` (lines 44–52), pinned to the paper's definition;
   it is not the same as the jieba-based tokenizer in `sag2.py`.
3. **`sag2/retrieval/sag2.py:179` `compact_json`** — identical to `sag2/utils/fileio.py:15`, but
   `sag2.py` does not import `fileio`: the sha256 of `sag2.py` is written into every
   `output/**/config.json` (`algorithm_sha256`, `run_sag2_benchmark.py:579`), so editing
   it would invalidate `--resume` on existing output directories. Kept in place.

## Which scripts write `output/`

`run_sag2_benchmark.py` is the entry point that writes `output/sag2/` by default. The
suite directory defaults to `output/sag2/<timestamp>` (`--output-dir` overrides it) and
each dataset gets a subdirectory `output/sag2/<run>/<dataset>/` with five files:
`config.json` (run arguments + sha256 of every source file: `corpus_sha256`,
`questions_sha256`, `algorithm_sha256`, `chunking_sha256`, …), `details.jsonl`
(per-question checkpoint, `--resume` continues from here), `metrics.json`,
`search_results.json`, `bm25_results.json`, plus a suite-level `summary.json`. On
resume, `run_sag2_benchmark.py` compares the freshly computed config field by field
with the saved `config.json` and refuses with
`resume settings/data/code differ from ...; use identical arguments or a new output directory`
when anything differs — so any change to the corpus, questions or code
(`sag2.py`, `chunking.py`, …) invalidates `--resume` on old directories. The other
scripts write their own subdirectories: `output/enterprise/` (build_enterprise_index,
run_enterprise, enterprise_combined_judge, enterprise_paper_bm25),
`output/enterprise-wang/` (run_enterprise_scaling, prepare_enterprise_corpus,
summarize_enterprise_scaling, plot_enterprise_scaling), `output/paper-controls/`
(run_paper_controls).

After a main-dataset run finishes, `run_sag2_postprocess.py` attaches the Reader,
answer EM/F1 and paired bootstrap/Holm. The Reader reads `SEARCH_LLM_*` from `.env` by
default, takes the top 10 deduplicated passages as evidence, caps evidence at 4096
tokens and output at 4096 tokens, and disables thinking:

```bash
python benchmark/evaluation/run_sag2_postprocess.py \
  --suite output/sag2/<run> \
  --datasets musique 2wikimultihopqa hotpotqa \
  --methods sag2 bm25 \
  --reader-concurrency 10
```

Per-question post-processing files are `<run>/<dataset>/reader/<method>/metrics.jsonl`
with `metrics.json` as the summary and `failures.jsonl` for failed questions; the
suite-level `postprocess_statistics.json` stores the paired bootstrap (10,000
replicates, `seed=20261125`, 95% CI) and the Holm correction per metric group. Reader
requests are cached by content hash in each method's `requests/` directory and
successful responses are reused on reruns.
