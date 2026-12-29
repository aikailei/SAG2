# datasets/enterprise_frozen

This directory freezes the reproduction inputs of the EnterpriseRAG-Bench corpora.
Every file is committed
byte-for-byte, because the offline reproduction depends on the same bytes (retrieval
and evaluation scores depend on the file contents; `ocean_order.txt.gz` fixes the
document insertion order).

Licenses follow each upstream; this repository does not relicense them:

- Corpus / reproduction inputs: see `benchmark_source.json` — HF
  `Bstwpy/rag-scaling-rebuttal-artifacts` @ `e565526a73f1195e59a4055599f3a9fbe50eb67d`,
  upstream `onyx-dot-app/EnterpriseRAG-Bench` @ `d36685e273713975ee20299bbf1ab64165575b3c`.
- Reference results of the companion paper (`BstWPY/BM25-Wins-at-Scale` @
  `0626d4f4019c6a04b891b7453dd93a3491999584`): not bundled; see that repository.

Anyone publishing these ~10 MB of data under this repository's name must confirm the
right to redistribute them.

## File list

| File | Source | License | sha256 | Notes |
| --- | --- | --- | --- | --- |
| `benchmark_source.json` | `Bstwpy/rag-scaling-rebuttal-artifacts` @ `e565526a…` (fields inside the file) | upstream | `23ed515448ed6b8df802449c77b6715219c854433156279884e553da05372422` | provenance metadata: HF repo / revision / upstream commit, sha256 of upstream files |
| `bedrock_dsids.txt` | EnterpriseRAG-Bench corpus | upstream | `c203be6dfe1dd60bb9f0a86a828a0b76786d2dccbb1db413723fffb40b07173c` | corpus dsid list (includes the two `__scaffold_company_overview` / `__scaffold_initiatives` entries) |
| `ocean_order.txt.gz` | EnterpriseRAG-Bench corpus | upstream | `8d0f240af16ee362c0c5ac34ae6746967ff2f4d21d85c59463400ae18863a1d7` | document insertion order (one dsid per line, gzip), decides retrieval order |
| `tier_sizes.json` | EnterpriseRAG-Bench corpus | upstream | `d3647cdf54d23b9cae7fab311d9f49146f4c2f4e2784b68b1cbdeec4bcc544ec` | document count per tier |
| `tier_manifest_summary.json` | EnterpriseRAG-Bench corpus | upstream | `a1de1f61c64d3ff911ca11a44d8880622fa768a3ce25ba8a995a59c8c5a45316` | per-tier `{tier, N_docs, manifest_sha256, dsids_omitted}` |
| `reference_checks.json` | EnterpriseRAG-Bench corpus | upstream | `1e2d4b32ac36af45d360f710054858fc4f999a534e3bee7969c7a4c603b857b2` | per-tier dsid set / order checks (sha256 comparison, nesting, uniqueness, chunk counts) |

sha256 values were computed with `sha256sum`.
