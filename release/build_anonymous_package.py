#!/usr/bin/env python3
"""Build the anonymous submission packages from the whitelist.

Reads release/whitelist.txt (sections [software] and [data]), copies only the listed
files into a staging tree, applies release/anonymize_rules.json (identity scrub),
scans the staged tree for leftover identity patterns, and writes:

    dist/software.zip      code, docs, prompts, tests, manifests (anonymous)
    dist/data.zip          frozen EnterpriseRAG-Bench inputs and dataset manifests
    dist/SHA256SUMS.txt    checksums of the zips
    dist/BUILD_INFO.json   source commit, timestamp, file counts

Usage:
    python3 release/build_anonymous_package.py \
        --repo-url https://anonymous.4open.science/r/SAG2 [--out dist]

The default --repo-url is a placeholder; create the anonymous repository and pass
its real URL before submitting. Exit status is non-zero if any forbidden pattern
is found in the staged files.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_DIR_PARTS = {
    ".git",
    "__pycache__",
    ".venv",
    ".cache",
    "caches",
    "output",
    "outputs",
    ".pytest_cache",
    ".ruff_cache",
    "upstream",
    ".mypy_cache",
}
EXCLUDED_NAME_GLOBS = (
    "*.pyc",
    "*.pyo",
    "*.mp4",
    "*.sqlite",
    "*.sqlite3",
    "*.sqlite-*",
    "*.log",
    "*.npy",
    "*.so",
    "*.dylib",
    "*.dll",
    ".DS_Store",
    ".env",
)
EXCLUDED_PREFIXES = (".github/", "release/", "dist/")


def is_excluded(rel: str) -> bool:
    parts = rel.split("/")
    if any(p in EXCLUDED_DIR_PARTS for p in parts[:-1]):
        return True
    name = parts[-1]
    if name.startswith(".env.") and name != ".env.example":
        return True
    if any(fnmatch.fnmatch(name, g) for g in EXCLUDED_NAME_GLOBS):
        return True
    if any(rel.startswith(p) for p in EXCLUDED_PREFIXES):
        return True
    return False


def read_whitelist(path: Path) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            sections.setdefault(current, [])
            continue
        if current is None:
            raise SystemExit(f"whitelist: pattern outside a section: {line}")
        sections[current].append(line)
    return sections


def expand(root: Path, patterns: list[str]) -> list[str]:
    found: set[str] = set()
    for pat in patterns:
        # pathlib's "**" alone only yields directories; "**/*" yields files recursively.
        if pat.endswith("/**"):
            pat = pat + "/*"
        for p in root.glob(pat):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if not is_excluded(rel):
                    found.add(rel)
    return sorted(found)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def as_text(data: bytes) -> str | None:
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def stage_package(
    root: Path,
    files: list[str],
    stage_root: Path,
    rules: dict,
    repo_url: str,
) -> int:
    for rel in files:
        dst = stage_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)

    for rel, content in rules.get("replace_files", {}).items():
        dst = stage_root / rel
        if dst.exists():
            dst.write_text(content, encoding="utf-8")

    for rel in rules.get("delete_files", []):
        dst = stage_root / rel
        if dst.exists():
            dst.unlink()

    line_filters = rules.get("delete_lines_containing", [])
    replacements = [
        (old, new.replace("{repo_url}", repo_url))
        for old, new in rules.get("text_replacements", [])
    ]

    count = 0
    for path in sorted(stage_root.rglob("*")):
        if not path.is_file():
            continue
        text = as_text(path.read_bytes())
        if text is None:
            continue
        new = text
        if line_filters:
            lines = [
                line
                for line in new.splitlines(keepends=True)
                if not any(token in line for token in line_filters)
            ]
            new = "".join(lines)
        for old, repl in replacements:
            new = new.replace(old, repl)
        if new != text:
            path.write_text(new, encoding="utf-8")
        count += 1
    return count


def scan(stage_root: Path, patterns: list[str]) -> list[str]:
    compiled = [re.compile(p) for p in patterns]
    hits: list[str] = []
    for path in sorted(stage_root.rglob("*")):
        if not path.is_file():
            continue
        data = path.read_bytes()
        for pat in compiled:
            text = as_text(data)
            hay = text if text is not None else data.decode("latin-1")
            m = pat.search(hay)
            if m:
                rel = path.relative_to(stage_root).as_posix()
                line = hay[: m.start()].count("\n") + 1
                hits.append(f"{rel}:{line}: {m.group(0)!r} matches {pat.pattern!r}")
    return hits


def zip_tree(stage_root: Path, top: str, out_zip: Path) -> int:
    n = 0
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(stage_root.rglob("*")):
            if path.is_file():
                arc = f"{top}/{path.relative_to(stage_root).as_posix()}"
                zf.write(path, arc)
                n += 1
    return n


def git_head(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--repo-url",
        default="https://anonymous.4open.science/r/SAG2",
        help="anonymous repository URL substituted for the named repository link",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--whitelist", type=Path, default=ROOT / "release" / "whitelist.txt")
    parser.add_argument("--rules", type=Path, default=ROOT / "release" / "anonymize_rules.json")
    parser.add_argument("--keep-staging", action="store_true", help="keep dist/.stage for inspection")
    args = parser.parse_args()

    sections = read_whitelist(args.whitelist)
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    out = args.out.resolve()
    stage_base = out / ".stage"
    if stage_base.exists():
        shutil.rmtree(stage_base)
    out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    for section, top in (("software", "SAG2-anonymous"), ("data", "SAG2-anonymous-data")):
        if section not in sections:
            continue
        files = expand(ROOT, sections[section])
        stage_root = stage_base / section
        stage_root.mkdir(parents=True, exist_ok=True)
        text_files = stage_package(ROOT, files, stage_root, rules, args.repo_url)
        hits = scan(stage_root, rules.get("forbidden_patterns", []))
        if hits:
            print(f"[{section}] forbidden patterns found:", file=sys.stderr)
            for hit in hits:
                print("  " + hit, file=sys.stderr)
            return 1
        zip_path = out / f"{section}.zip"
        n = zip_tree(stage_root, top, zip_path)
        summary[section] = {
            "zip": zip_path.name,
            "zip_bytes": zip_path.stat().st_size,
            "zip_sha256": sha256_file(zip_path),
            "files": n,
            "text_files_scrubbed": text_files,
        }
        print(f"[{section}] {n} files -> {zip_path} ({zip_path.stat().st_size} bytes)")

    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{v['zip_sha256']}  {v['zip']}\n" for v in summary.values()), encoding="utf-8"
    )
    info = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source_commit": git_head(ROOT),
        "repo_url": args.repo_url,
        "packages": summary,
    }
    (out / "BUILD_INFO.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    if not args.keep_staging:
        shutil.rmtree(stage_base, ignore_errors=True)
    print("wrote", out / "SHA256SUMS.txt", "and", out / "BUILD_INFO.json")
    if args.repo_url.startswith("https://anonymous.4open.science/r/SAG2"):
        print(
            "WARNING: --repo-url is the placeholder default; pass the real anonymous URL "
            "before submitting.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
