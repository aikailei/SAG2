# Baselines

Third-party baselines are integrated as **adapters only**: no upstream source code is
bundled. `baselines/` has four parts:

| Path | Content |
|---|---|
| `baselines/adapters/<name>/` | adapter for one method (own `pyproject.toml` / `uv.lock` where it is an independent project) |
| `baselines/configs/` | frozen configs: `pipeline.yaml` (KiRAG / CIRAG / SAG2 main-table rows), `base.yaml`, `sag2_solo.yaml` |
| `baselines/patches/` | index of the local patches applied to upstream code |
| `baselines/versions.yaml` | pinned upstream URLs, commits and licenses |

## Adapters

| Adapter | Upstream | Checkout | Used by |
|---|---|---|---|
| `baselines/adapters/graphrag/` | `graphrag==2.0.0` (PyPI, MIT) | installed by `uv sync --frozen` in that directory; nothing to clone | Table 7 — GraphRAG retrieval layer (`experiments/agentic_sensitivity`) |
| `baselines/adapters/linearrag/` | DEEP-PolyU/LinearRAG @ `bcc94e66c221f798801255efba09311d6fbcd8d6` (GPL-3.0) | `git clone https://github.com/DEEP-PolyU/LinearRAG baselines/adapters/linearrag/upstream` (gitignored; or `LINEARRAG_UPSTREAM`) | Table 7 — LinearRAG retrieval layer |
| `baselines/adapters/kirag/` | jyfang6/kirag @ `cd17e6d2114b1fda95e68160cbddacdb13f25c16` | `baselines/adapters/kirag/upstream` + KiRAG's `kg_corpus` / `trained_e5_reasoning_chain_aligner` | Table 1 — KiRAG row (`experiments/main_results/run_pipeline.py`) |
| `baselines/adapters/cirag/` | 52566rz/CIRAG @ `d78caa0d1e958814212fc59bfae777b1aac22718` | `baselines/adapters/cirag/upstream` | Table 1 — CIRAG row |

Setup:

```bash
# GraphRAG (PyPI package in its own project)
cd baselines/adapters/graphrag && uv sync --frozen

# LinearRAG (Python 3.10 project + upstream checkout)
cd baselines/adapters/linearrag
git clone https://github.com/DEEP-PolyU/LinearRAG upstream
git -C upstream checkout bcc94e66c221f798801255efba09311d6fbcd8d6
uv venv --python 3.10 && uv sync --frozen
.venv/bin/python -m spacy download en_core_web_trf

# KiRAG / CIRAG: clone into baselines/adapters/{kirag,cirag}/upstream at the pinned
# commits and create each upstream's .venv (see experiments/main_results/README.md).
```

`baselines/configs/pipeline.yaml` points at these checkouts (`repo`, `python`,
`worker`, `cache_dir`); `experiments/agentic_sensitivity/config/hyperparams.json`
holds the GraphRAG / LinearRAG adapter paths.

## Patches

See `baselines/patches/README.md`: the GraphRAG fnllm patch layer and cost meter,
the LinearRAG `CachedLinearRAG` retrieval rewrite, and the CIRAG import shim.

## Cited only

Numbers for HippoRAG 2, LightRAG, HyperGraphRAG, Hyper-RAG, DenseRAG, the File-System
Agent, NV-Embed-v2, SAG, HGRAG and IRCoT are cited from the original papers or the
companion work and are not recomputed here; see
[LIMITATIONS.md](LIMITATIONS.md) and `baselines/versions.yaml`.
