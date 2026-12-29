# benchmark/cost

Cost accounting is described in `docs/REPRODUCTION.md` §5 (cost accounting).

- Token usage is recorded by `sag2/generation/model_api.py` (`RequestJournal`,
  usage accounting) and written to `metrics.json` / `details.jsonl` by every run.
- The decision-model price used for the paper is **$0.042 per million input tokens**;
  the per-question boundary (index build vs query), the exclusion of answer
  generation and embedding, and cache handling are in `docs/REPRODUCTION.md` §5.
- Agentic pricing tables live in `experiments/agentic_sensitivity/config/hyperparams.json`.
- Per-tier EnterpriseRAG-Bench cost tables are produced by `results/aggregate.py`.
