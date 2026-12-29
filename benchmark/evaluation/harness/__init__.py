"""harness: a small, decoupled pipeline for the main-table baselines (SAG2, KiRAG, CIRAG).

Layout
------
config      YAML + .env loading, path resolution, fingerprints
logkit      one logger, banner and aligned key/value blocks
stats       abstract stage statistics; build and retrieval implementations
retry       retry decorator, error taxonomy, retry context for statistics
clients     OpenAI-compatible chat/embedding clients with token accounting
datasets    dataset adapters producing one normalized Document/Question schema
metrics     retrieval and answer metrics aligned with the main experiments
store       SQLite per-question journal (resumable, rerunnable)
worker      NDJSON subprocess protocol used to drive the baseline repositories
baselines   thin adapters: one per baseline repository
reader      the single reader used for every baseline
pipeline    build-all-then-retrieve-all orchestration
summary     final JSON aggregation
rerun       replay failed questions
"""

__version__ = "1.0.0"
