# LinearRAG — Upstream Provenance

- Upstream: <https://github.com/DEEP-PolyU/LinearRAG>
- Pinned commit: `bcc94e66c221f798801255efba09311d6fbcd8d6` (2026-07-05)
- License: GPL-3.0 (see `LICENSE.txt`)
- Bundled upstream source: **no**. Clone the upstream repository into
  `baselines/adapters/linearrag/upstream/` (gitignored) and check out the pinned commit:

  ```bash
  git clone https://github.com/DEEP-PolyU/LinearRAG upstream
  git -C upstream checkout bcc94e66c221f798801255efba09311d6fbcd8d6
  ```

  `engine.py` adds `upstream/` (or `LINEARRAG_UPSTREAM`) to `sys.path` and imports
  `src.LinearRAG` / `src.config` from it.

## What is upstream and what is ours

| Path | Owner | Notes |
|---|---|---|
| `upstream/run.py`, `upstream/src/`, `upstream/scripts/`, `upstream/figure/`, `upstream/readme.md`, `upstream/requirements.txt` | upstream | cloned by you at the pinned commit; `run.py` is **not** used by the benchmark (it hardcodes `CUDA_VISIBLE_DEVICES=4` and runs the paper's QA pipeline) |
| `LICENSE.txt` | upstream | GPL-3.0 text, kept for reference |
| `pyproject.toml` | ours | replaces upstream `requirements.txt` for installation; relaxes pins that have no cp310 wheels |
| `linearrag_benchmark/` | ours | dataset conversion, cached retrieval engine, NDJSON serving worker |
| `reproduce/` | ours | Step 0/1/2 scripts mirroring the other external methods |
| `README.md` | ours | usage; upstream README stays in `upstream/readme.md` |

## Integration patches (in `linearrag_benchmark/engine.py`)

Upstream `LinearRAG.retrieve()` rebuilds numpy matrices over every entity,
sentence and passage on **each call**:

```python
self.entity_embeddings = np.array(self.entity_embedding_store.embeddings)
self.passage_embeddings = np.array(self.passage_embedding_store.embeddings)
self.sentence_embeddings = np.array(self.sentence_embedding_store.embeddings)
```

With ~11.6k MuSiQue passages that is several seconds per query, which the agent
loop would pay on every search. `CachedLinearRAG` computes that block once and
reuses it; the per-question body is copied from upstream `retrieve()` unchanged
(seed entities -> graph search -> top-k passages). No upstream file is modified.

Upstream `LinearRAG.retrieve()` returns `f"{row_index}:{title}\n{text}"`
strings; the benchmark strips the integer prefix and uses it as the corpus row
id, because `Step_0` writes passages in corpus order.
