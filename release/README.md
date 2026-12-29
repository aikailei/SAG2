# release/ — anonymous submission package

Internal tooling. This directory is **not** part of the anonymous package (it is
excluded by the whitelist rules).

| File | Purpose |
|---|---|
| `whitelist.txt` | Every path that goes into the package, in two sections: `[software]` (code, docs, prompts, tests, manifests, adapters) and `[data]` (frozen EnterpriseRAG-Bench inputs) |
| `anonymize_rules.json` | Scrub applied to the staged copy: repository-URL placeholder and arXiv links rewritten; leftover internal patterns fail the build |
| `build_anonymous_package.py` | Builds `dist/software.zip`, `dist/data.zip`, `dist/SHA256SUMS.txt`, `dist/BUILD_INFO.json` and fails on any leftover identity pattern |

## Build

```bash
# from the repository root
python3 release/build_anonymous_package.py \
    --repo-url https://anonymous.4open.science/r/<your-anon-repo>
```

Without `--repo-url` the placeholder `https://anonymous.4open.science/r/SAG2` is
substituted and a warning is printed; create the anonymous repository and pass its
real URL before submitting.

What the script does:

1. expands `whitelist.txt` from the repository root; anything not listed (including
   `release/`, `.github/`, `.git/`, `.env`, caches, outputs, logs) is left out;
2. copies the files into a staging tree and applies `anonymize_rules.json`;
3. scans every staged file for the forbidden patterns (internal IP ranges, arXiv
   links, the repository-URL placeholder) and exits non-zero on a hit;
4. zips the staging tree as `dist/software.zip` (`SAG2-anonymous/…`) and
   `dist/data.zip` (`SAG2-anonymous-data/…`, same relative paths as in the repository)
   and writes `SHA256SUMS.txt` and `BUILD_INFO.json` (source commit, timestamp, counts).

## Verify before uploading

```bash
mkdir -p /tmp/pkg && cd /tmp/pkg && rm -rf software data
unzip -q <repo>/dist/software.zip && unzip -q <repo>/dist/data.zip
# 1) identity scan on the extracted trees
grep -rInE '192\.168\.|arxiv\.org|<repository-url>' software data || echo CLEAN
# 2) the package still runs its own checks
cd software/SAG2-anonymous/sag2
uv sync --frozen && uv run ruff check scripts tests && uv run --frozen --extra parquet pytest -q
# 3) offline smoke
uv run python experiments/agentic_sensitivity/smoke.py
```

Then check the extracted README and docs by hand (links, metadata), confirm the two zips match `dist/SHA256SUMS.txt`, and record the commit and
checksums in the internal submission log.

## Submission fields (ARR / OpenReview)

- Supplementary material: upload `software.zip` as the software attachment; upload
  `data.zip` as the data attachment if the form allows a separate data file (it is
  about 10 MB).
- Anonymous links: only the anonymous repository URL; no Google Drive / Dropbox.
- The paper's Responsible NLP Checklist and availability statement should point at
  the sections of this package (see `docs/REPRODUCTION.md` and `docs/DATASETS.md`).
