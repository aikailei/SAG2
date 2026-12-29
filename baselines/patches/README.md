# baselines/patches

Local changes we made to upstream code or wrappers we added. They live inside each
adapter directory so the adapter runs without a patch step; this file is the index.

| Method | Patch | File | Why |
|---|---|---|---|
| GraphRAG | `src/language_model/providers/fnllm/models.py`, `utils.py` (shadow layer on `sys.path`) | `baselines/adapters/graphrag/src/` | OpenAI-compatible endpoints; `GRAPHRAG_DISABLE_THINKING=1` turns off the Qwen thinking chain |
| GraphRAG | `src/cost_meter.py` | `baselines/adapters/graphrag/src/cost_meter.py` | per-phase token / cost metering for the GraphRAG runs |
| LinearRAG | `CachedLinearRAG` in `linearrag_benchmark/engine.py` | `baselines/adapters/linearrag/linearrag_benchmark/engine.py` | hoists the per-call similarity-matrix rebuild out of the retrieval loop |
| CIRAG | `cirag_shim.py` | `baselines/adapters/cirag/cirag_shim.py` | imports the upstream repository without its missing first-party LLM modules |
| KiRAG | none | `baselines/adapters/kirag/kirag_worker.py` | the adapter is a subprocess worker only |

Upstream source is never bundled; see `baselines/versions.yaml` and each
`UPSTREAM.md`.
