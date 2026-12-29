# baselines/

Third-party baselines: **adapters only, no upstream source**. `baselines/` contains

| Path | Content |
|---|---|
| `adapters/<name>/` | the adapter for one method (see `docs/BASELINES.md` for setup and checkouts) |
| `configs/` | `pipeline.yaml` (KiRAG / CIRAG / SAG2 main-table rows), `base.yaml`, `sag2_solo.yaml` |
| `patches/` | index of the local patches applied to upstream code |
| `versions.yaml` | pinned upstream URLs, commits and licenses |

Adapters:

| Adapter | Upstream | Used by |
|---|---|---|
| `adapters/graphrag/` | Microsoft GraphRAG (`graphrag==2.0.0`, MIT; PyPI package, not vendored) | `experiments/agentic_sensitivity` GraphRAG retrieval layer |
| `adapters/linearrag/` | DEEP-PolyU/LinearRAG (GPL-3.0; clone the pinned commit into `adapters/linearrag/upstream/`; the adapter itself is under `LICENSE.txt`) | `experiments/agentic_sensitivity` LinearRAG retrieval layer |
| `adapters/kirag/` | jyfang6/kirag (clone into `adapters/kirag/upstream/`) | `experiments/main_results/run_pipeline.py` KiRAG row |
| `adapters/cirag/` | 52566rz/CIRAG (clone into `adapters/cirag/upstream/`) | `experiments/main_results/run_pipeline.py` CIRAG row |

All adapters read configuration from the repository-root `.env`. GraphRAG and LinearRAG
are independent `uv` projects:

```bash
cd baselines/adapters/graphrag  && uv sync --frozen
cd baselines/adapters/linearrag && uv venv --python 3.10 && uv sync --frozen
```

KiRAG and CIRAG checkouts are gitignored under `adapters/{kirag,cirag}/upstream`; see
`experiments/main_results/README.md` for the pinned commits and extra data. Details:
`docs/BASELINES.md`.
