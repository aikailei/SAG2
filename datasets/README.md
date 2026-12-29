# Datasets

Commands on this page run from the repository root.

## The four QA datasets

| Dataset | Questions | Corpus rows | Notes |
|---|---:|---:|---|
| `musique` | 1,000 | 11,656 | supporting paragraphs marked with `is_supporting` |
| `2wikimultihopqa` | 1,000 | 6,119 | `supporting_facts` |
| `hotpotqa` | 1,000 | 9,811 | `supporting_facts` |
| `narrativeqa` | 293 | 4,111 | no gold evidence passages; EM/F1 only |

Each dataset is two files: `datasets/<name>.json` (questions) and
`datasets/<name>_corpus.json` (corpus). `*.json` is gitignored and not committed.

### The three datasets from HippoRAG 2

Data comes from the HippoRAG 2 release `osunlp/HippoRAG_2`, pinned at revision
`5ec05b38deecc3318bb432c69865959c56058990`. Download entry point:

```bash
uv run python experiments/main_results/run_sag2_benchmark.py --datasets musique 2wikimultihopqa hotpotqa --download --index-only
```

The record format follows the upstream release. HotpotQA supporting sentences are
concatenated directly, 2WikiMultiHopQA joins them with a space, and MuSiQue uses the
`is_supporting` flag; these rules match the paper's evaluation.

### NarrativeQA

NarrativeQA is not part of the HippoRAG 2 release; it is taken from the public
conversion repository `XiaoGuaiLi/RAG-dataset`, pinned at revision
`950eb9dbc20049b115ce3ed7a241ea1728f3abe8`. `--download` fetches these two files too:

```bash
uv run python experiments/main_results/run_sag2_benchmark.py --datasets narrativeqa --download --index-only
```

- `datasets/narrativeqa.json`: array of questions; each has at least `question` and
  `answer` (an array of answer strings, all used as gold aliases). Question ids are
  assigned by line order (`narrativeqa-0000`, `narrativeqa-0001`, …); there are no
  gold evidence passages.
- `datasets/narrativeqa_corpus.json`: array of corpus rows, each
  `{"idx": ..., "title": ..., "text": ...}`.

This is the 10-document NarrativeQA subset (Kočiský et al., 2018): 293 questions,
4,111 passages, with `idx` = `<document id>_<number>`. Only Reader EM/F1 is computed
(`NO_EVIDENCE_DATASETS`); recall metrics are undefined.

### Fixed inputs and checksums

`datasets/manifests/` pins the exact inputs:

- `<name>_question_ids.txt` — the question ids in file order (one per line);
- `checksums.json` — bytes, sha256 and row counts of all eight files.

See `docs/DATASETS.md` for the full table, the preprocessing rules and the
gold-evidence alignment.

## EnterpriseRAG-Bench

EnterpriseRAG-Bench uses the official data directory outside the project
(`documents/`, `questions.jsonl`, `download_manifest.json`): 500 questions, 470 with
reference documents. The paper's nine nested tiers range from 1,144 to 511,959 source
documents; tier sizes are recorded in `datasets/enterprise_frozen/tier_sizes.json`
(last tier 511,959).

- Official data: <https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench>
- Frozen tier manifests, checksums and BM25-Wins-at-Scale reference results:
  `datasets/enterprise_frozen/` (see its README)

## How `gold_docs` is built

`DatasetLoader.get_docs()` builds each corpus row as `f"{title.strip()}\n{text}"` and
deduplicates by exact text; `gold_docs` in `<name>.json` equals exactly those strings
for the corpus rows pointed at by `gold_ids`, and recall matches on them. For MuSiQue
/ 2Wiki / HotpotQA the gold set is assembled on the fly from the upstream annotation
fields; there is no `gold_ids`.

## Licenses

Third-party data follows each upstream dataset's license; full corpora are not
committed to Git. The NarrativeQA conversion comes from `XiaoGuaiLi/RAG-dataset`
(repository labeled MIT), upstream NarrativeQA (Kočiský et al., 2018).
