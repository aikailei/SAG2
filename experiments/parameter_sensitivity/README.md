# SAG2 K, L, C sensitivity experiment

Each cell runs all 1,000 MuSiQue questions and reuses the `Experiment`, reader and
evaluation metrics of the main-table baseline pipeline
(`experiments/main_results/`). There are three single-parameter axes:

- **K** (`seed_k`, seed passages per expansion round): L=20, C=20 fixed; values 1, 5, 10, 15, 20.
- **L** (`expansion_term_limit`, expansion terms/phrases selected from the seeds per round): K=10, C=20 fixed; values 1, 5, 10, 15, 20, 25, 30.
- **C** (`hop2_incoming_cap`, cap on new candidates admitted in the last round, i.e. how many new candidates may replace old ones in the rescoring round): K=10, L=20 fixed; values 5, 15, 20, 30.

`k_10.yaml` is the shared center of all three axes (K=10, L=20, C=20) and runs first.
C=20 and L=20 reuse this measured result, so there is no separate `c_20` / `l_20`
config. The current configuration has 14 cells, 14,000 question runs in total.

The paper's Table 9 sweep was run with an earlier configuration that still protected
the first five BM25 passages (F=5) across rounds; that protection has been removed
from `sag2.py` (Algorithm 1 has no protected passages), so a rerun corresponds to F=0.

All cells use the current SAG2 default chunking `desktop-sentences-v1` with chunk
length 1200, two expansion rounds, and a reader that reads the top 5 passages.

Run or resume the whole sweep from the repository root:

```sh
.venv/bin/python experiments/parameter_sensitivity/run_sensitivity.py run
```

To run a single point, append `--cell k_08`, or hand the config to `run_pipeline.py`
directly:

```sh
.venv/bin/python experiments/main_results/run_pipeline.py run --config experiments/parameter_sensitivity/configs/k_08.yaml
```

Each cell writes to `output/parameter_sensitivity/<config name>/`: config snapshot,
stage logs, pipeline summary and `musique/state.sqlite3`. `questions` records status,
answer, ranking, gold, latency and tokens; `attempts` records attempts and failure
reasons; `retrieval_details` keeps the per-hop trace, JEV usage and retrieval metrics
per qid. The corpus index is shared across cells. On restart the harness handles
unfinished and failed questions and keeps completed ones; the scheduler checks the
1,000 original question IDs, terminal states and per-question coverage of R@10 and
judgments.

The scheduler skips a cell by default when only 1 or 2 questions are missing, keeping
the actual count and a `partial` status in the table; `--max-missing 0` requires full
completion. On JEV HTTP 401, 403, 404 or 410 the scheduler stops dispatching new
questions and exits; submitted questions save their results first and unstarted ones
keep their state. Rerun the command above to resume once the service is back. When
switching services, check the recorded model versions and config snapshots; the
pipeline refuses to merge experiments with different settings.

You can recompute the three axes of a directory directly without starting a model or
reading keys:

```sh
.venv/bin/python experiments/main_results/run_pipeline.py summary --output-dir output/parameter_sensitivity
```

The cross-config `summary.json` and `summary.csv` live in
`output/parameter_sensitivity/` and are updated when each cell finishes. The JSON
contains all independent results and the result order of the three axes. The CSV is
written per axis: 5 rows for K, 7 for L, 4 for C; the center result appears once on
each axis.

The command only reads direct subdirectories named `k_<digits>`, `l_<digits>`,
`c_<digits>` under the given directory and recomputes metrics from `settings.json`
and `musique/state.sqlite3`. Given a copy with a subset of configs, it only writes
results inside that copy. Summarizing never reads main-table baseline results and
never modifies the existing result files of a cell.

R@10 is the mean per-question gold recall percentage over retrieved questions.
Judgments_total is the cumulative number of candidate passages actually sent to JEV
scoring for those questions; Judgments_per_question is that total divided by the
number of questions with usage records. The report also includes R, AE, Hit and nDCG
at several cutoffs, answer EM/F1, tokens, requests, latency and coverage. Rows marked
`partial` reflect the current sample; infer sensitivity from `complete` rows only.
