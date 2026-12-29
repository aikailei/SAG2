NOTICE

This repository contains the following third-party materials. This repository does
not change the license of any third-party material; each material follows its own
upstream license. Except for `datasets/enterprise_frozen/`, full corpora are
downloaded on demand and are not committed.

## Third-party materials distributed with the repository

| Name | Source | License | In the repo | Notes |
| --- | --- | --- | --- | --- |
| bge-large-en-v1.5-vocab.txt | `vocab.txt` of BAAI/bge-large-en-v1.5 (BERT WordPiece) | MIT | yes, `sag2/indexing/assets/` | used by `--chunk-policy bge-tokens-v1` to count tokens; sha256 in `sag2/indexing/assets/README.md` |
| sqlite3.h, sqlite3ext.h | SQLite amalgamation (https://www.sqlite.org/copyright.html) | public domain | yes, `sag2/indexing/native/` | for compiling the C extension |
| sag_rank.c | this repository | MIT (with the repository LICENSE) | yes, `sag2/indexing/native/` | our own code, not third-party |
| baselines/adapters/linearrag/ (adapter) | our adapter for DEEP-PolyU/LinearRAG | GPL-3.0-only (see `baselines/adapters/linearrag/LICENSE.txt`) | yes, `baselines/adapters/linearrag/` | the upstream source itself is not bundled; see its UPSTREAM.md |

## Frozen data distributed with the repository

| Name | Source | License | In the repo | Notes |
| --- | --- | --- | --- | --- |
| datasets/enterprise_frozen/ (about 10 MB) | see `benchmark_source.json`: HF `Bstwpy/rag-scaling-rebuttal-artifacts` @ `e565526a73f1195e59a4055599f3a9fbe50eb67d`, upstream `onyx-dot-app/EnterpriseRAG-Bench` @ `d36685e273713975ee20299bbf1ab64165575b3c` | upstream EnterpriseRAG-Bench LICENSE (not included here) | yes | offline reproduction needs the same bytes; confirm the right to redistribute these 10 MB before publishing |
| results/paper/ | see `source.json`: https://github.com/BstWPY/BM25-Wins-at-Scale @ `0626d4f4019c6a04b891b7453dd93a3491999584` | that repository's LICENSE (not included here) | yes | reference results of the paper |

## Data downloaded on demand, not committed

| Name | Source | License | In the repo |
| --- | --- | --- | --- |
| MuSiQue, 2WikiMultiHopQA, HotpotQA | HippoRAG 2: HF `osunlp/HippoRAG_2` @ `5ec05b38deecc3318bb432c69865959c56058990` | each dataset's license | no (lands in `datasets/*.json`, gitignored) |
| NarrativeQA (converted) | HF `XiaoGuaiLi/RAG-dataset` @ `950eb9dbc20049b115ce3ed7a241ea1728f3abe8` | MIT per that repository; upstream NarrativeQA (Kočiský et al., 2018) | no |
| EnterpriseRAG-Bench corpus | HF `onyx-dot-app/EnterpriseRAG-Bench` | see upstream | no |

Redistribution or reference of these third-party materials in this repository does not
relicense them; anyone publishing these 10 MB of frozen data under this repository's
name must confirm the right to redistribute.
