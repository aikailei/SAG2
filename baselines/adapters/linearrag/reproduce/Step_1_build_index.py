#!/usr/bin/env python3
"""Step 1 — build the LinearRAG index (embeddings + NER + graph). No LLM calls."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _common import PROJECT_ROOT, load_env, log, pin_venv  # noqa: E402
from linearrag_benchmark.config import LinearRAGSettings, ProjectPaths  # noqa: E402


def main() -> None:
    load_env()
    pin_venv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--working-dir", type=Path, default=ProjectPaths().working_dir)
    parser.add_argument("--embedding-model", default=LinearRAGSettings.embedding_model)
    parser.add_argument("--spacy-model", default=LinearRAGSettings.spacy_model)
    parser.add_argument("--device", default=LinearRAGSettings.device)
    parser.add_argument("--max-workers", type=int, default=LinearRAGSettings.max_workers)
    parser.add_argument("--vectorized", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    chunks = args.chunks or (PROJECT_ROOT / "dataset" / args.dataset / "chunks.json")
    command = [
        sys.executable,
        "-m",
        "linearrag_benchmark.serve",
        "--dataset",
        args.dataset,
        "--chunks",
        str(chunks),
        "--working-dir",
        str(args.working_dir),
        "--embedding-model",
        args.embedding_model,
        "--spacy-model",
        args.spacy_model,
        "--device",
        args.device,
        "--max-workers",
        str(args.max_workers),
        "--build",
    ]
    if args.vectorized:
        command.append("--vectorized")
    if args.rebuild:
        command.append("--rebuild")
    log(f"[step1] building {args.dataset} -> {args.working_dir}")
    started = time.perf_counter()
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        log(result.stderr[-4000:])
        raise SystemExit(result.returncode)
    for line in result.stdout.splitlines():
        if line.strip().startswith("{"):
            manifest = json.loads(line)
            manifest["wall_seconds"] = round(time.perf_counter() - started, 3)
            target = args.working_dir / args.dataset / "build_manifest.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            log(f"[step1] done: {manifest}")
            return
    raise SystemExit("worker did not emit a build manifest")


if __name__ == "__main__":
    main()
