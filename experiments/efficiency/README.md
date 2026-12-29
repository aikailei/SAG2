# experiments/efficiency

Table 3 (efficiency, SAG2 row) is **derived**, not printed by a dedicated script:

- index time and size: `output/sag2/<run>/musique/` (`wall_seconds_this_invocation`
  in `metrics.json`; the SQLite index size under `.cache/musique/`);
- tokens, requests and latency: `metrics.json` fields `requests`, `judgments`,
  `input_tokens`, `output_tokens`, `mean_query_ms`;
- cost = input tokens x $0.042 per million (see `docs/REPRODUCTION.md` §5).

The other rows of Table 3 are cited from the paper. The experiments that produce
the underlying runs are `experiments/main_results/run_sag2_benchmark.py`.
