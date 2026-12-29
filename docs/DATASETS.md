# Data

This document records, for every dataset used by the paper: the original source,
pinned revision, license, access steps, file structure, version checks, and the
preprocessing / gold-evidence rules. Corpora and question files are **not**
redistributed; `--download` fetches them from the pinned upstream revisions and the
checksums below let you verify the result.

## 1. The four QA datasets

| Dataset argument | Questions | Corpus rows | Gold evidence | Source (pinned) |
|---|---:|---:|---|---|
| `musique` | 1,000 | 11,656 | `is_supporting` paragraphs | HF `osunlp/HippoRAG_2` @ `5ec05b38deecc3318bb432c69865959c56058990` |
| `2wikimultihopqa` | 1,000 | 6,119 | `supporting_facts` | HF `osunlp/HippoRAG_2` @ `5ec05b38deecc3318bb432c69865959c56058990` |
| `hotpotqa` | 1,000 | 9,811 | `supporting_facts` | HF `osunlp/HippoRAG_2` @ `5ec05b38deecc3318bb432c69865959c56058990` |
| `narrativeqa` | 293 | 4,111 | none (EM/F1 only) | HF `XiaoGuaiLi/RAG-dataset` @ `950eb9dbc20049b115ce3ed7a241ea1728f3abe8` |

- **Original papers**: MuSiQue (Trivedi et al., 2022), 2WikiMultiHopQA (Ho et al.,
  2020), HotpotQA (Yang et al., 2018), NarrativeQA (Kočiský et al., 2018).
- **Licenses**: follow each upstream dataset; see the HippoRAG 2 release
  (`osunlp/HippoRAG_2`) and the `XiaoGuaiLi/RAG-dataset` repository (MIT for the
  conversion; upstream NarrativeQA terms apply). Do not redistribute the corpora
  without checking the upstream terms.
- **Access**:

  ```bash
  uv run python experiments/main_results/run_sag2_benchmark.py --datasets musique 2wikimultihopqa hotpotqa narrativeqa --download --index-only
  ```

  Files land in `datasets/<name>.json` (questions) and `datasets/<name>_corpus.json`
  (corpus), which are gitignored.
- **Version check** (`datasets/manifests/checksums.json`):

  | File | Bytes | SHA-256 |
  |---|---:|---|
  | `musique.json` | 12,543,629 | `98ed4e21d3076532f6388d42320fb809599c63a0d8dffca8ece5e41922be6b46` |
  | `musique_corpus.json` | 6,239,261 | `73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb` |
  | `2wikimultihopqa.json` | 6,505,789 | `895cba294064df0c3302c76847b1fc08d99b5619f7663dfaa3b65cd780f1cac4` |
  | `2wikimultihopqa_corpus.json` | 3,083,943 | `9d6e352952aafb18dab22bf8195039461321a44a949df902ae83bce134ad238a` |
  | `hotpotqa.json` | 8,183,058 | `3ad9c0bcbf93f41d7004ca6007049c904d2605046b314a2f7ecfb379c64cba6d` |
  | `hotpotqa_corpus.json` | 6,414,109 | `9333647b922382776cd2cb02893b390d77984df85a91bfa8be411284978aca7d` |
  | `narrativeqa.json` | 94,050,041 | `66992397e6b222f3105b18f84d79dfa3da1479348fee9e921c92451bc7ffabee` |
  | `narrativeqa_corpus.json` | 2,943,336 | `4f09445f609803ffff890aab690dc74e45b049f102052b3f4faabc66837497d2` |

- **Fixed question IDs**: `datasets/manifests/<name>_question_ids.txt` lists the
  exact question IDs in file order (MuSiQue: `id`; 2WikiMultiHopQA and HotpotQA:
  `_id`; NarrativeQA: `narrativeqa-0000` … `narrativeqa-0292`, assigned by line
  order). All questions are used; there is no sampling. `--limit` / `--offset` exist
  for smoke tests only.
- **Record format**: see `datasets/README.md`.

### Preprocessing and gold-evidence alignment

- **Documents**: `DatasetLoader.get_docs()` builds each passage as
  `f"{title.strip()}\n{text}"` and deduplicates by exact text, keeping the first
  occurrence order (`dict.fromkeys`). No other filtering, normalization or
  re-chunking is applied to the QA corpora.
- **Gold evidence**:
  - MuSiQue: `title\ntext` of every paragraph with `is_supporting`.
  - 2WikiMultiHopQA: for each title in `supporting_facts`, `title` + `" "` + its
    sentences joined by a space.
  - HotpotQA: same as 2WikiMultiHopQA but the sentences are concatenated without a
    separator.
  - NarrativeQA: no gold evidence; recall metrics are undefined (`NO_EVIDENCE_DATASETS`).
- **Chunking**: the four QA datasets use the `one-passage` policy (each corpus row
  is one retrieval unit). The sentence chunker `desktop-sentences-v1` (target 1,200
  UTF-16 units) is used for other corpora.
- **Seeds**: retrieval itself has no randomness given the decision-model scores.
  Statistical reporting uses paired bootstrap with 10,000 replicates, seed
  `20261125`, 95% CI, and Holm correction (`benchmark/evaluation/run_sag2_postprocess.py`).

## 2. EnterpriseRAG-Bench

- **Original source**: HF `onyx-dot-app/EnterpriseRAG-Bench` @
  `d36685e273713975ee20299bbf1ab64165575b3c` (500 questions, 470 with reference
  documents). Obtain the official directory (`documents/`, `questions.jsonl`,
  `download_manifest.json`) from Hugging Face; it is not redistributed here.
- **Tiers**: nine nested corpus sizes, 1,144 → 511,959 source documents
  (`datasets/enterprise_frozen/tier_sizes.json`). The full corpus has 511,962 files
  for 511,957 dsids (four dsids have two files); `prepare_enterprise_corpus.py`
  resolves the file by content match against the official directory.
- **Frozen inputs** (`datasets/enterprise_frozen/`, about 10 MB, tracked):
  `bedrock_dsids.txt`, `ocean_order.txt.gz` (document insertion order),
  `tier_sizes.json`, `tier_manifest_summary.json` (per-tier `manifest_sha256`),
  `reference_checks.json`, `benchmark_source.json`. The companion paper's reference
  results (canonical matrix / CI / judge outputs from `BstWPY/BM25-Wins-at-Scale` @
  `0626d4f4019c6a04b891b7453dd93a3491999584`) are not bundled; the numbers cited in
  the paper are the README tables. See `datasets/enterprise_frozen/README.md` for the
  SHA-256 of every bundled file and the redistribution caveat.
- **Chunking**: `wang-o200k-1200-100` — at most 1,200 o200k tokens per unit with
  100-token overlap; 736,432 units over 510,561 documents (1,398 duplicate documents
  skipped). `build_enterprise_index.py` builds and verifies the full index without
  model calls.
- **Evaluation**: R@5 / R@10 are document-level recalls on the 470 labeled
  questions; the combined score is computed on the 500 questions with the official
  EnterpriseRAG-Bench answer-evaluation prompts (`experiments/enterprise/enterprise_official_prompts.py`).

## 3. Redistribution

Third-party data follows each upstream license. Full corpora and question files are
fetched by the download scripts from pinned revisions and are not committed. The
about-10-MB frozen EnterpriseRAG-Bench inputs under `datasets/enterprise_frozen/`
are committed because the offline reproduction depends on the same bytes; anyone
publishing them must confirm the right to redistribute. `THIRD_PARTY_NOTICES.md` lists the
third-party materials bundled with the repository.
