"""Build the external retrieval indexes (GraphRAG, LinearRAG).

Each method keeps its own environment and its own step scripts; this module only
drives them, measures wall time and reads the cost/provenance files they leave.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from model_api import write_json

from .hyperparams import backend_paths

NO_CHAT_USAGE = {"chat_calls": 0, "chat_input_tokens": 0, "chat_output_tokens": 0}


def run_step(command: list[str], cwd: Path, *, timeout: float = 86_400) -> tuple[int, str]:
    print(f"[build] {' '.join(command)}", flush=True)
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    try:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line.rstrip())
            print(f"[build] {line.rstrip()}", flush=True)
            if time.perf_counter() - started > timeout:
                process.kill()
                raise TimeoutError(f"build step exceeded {timeout}s: {command}")
        process.wait(timeout=60)
    finally:
        if process.poll() is None:
            process.kill()
    return process.returncode or 0, "\n".join(lines)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _graphrag_usage(cost_path: Path) -> dict:
    index_cost = (_read_json(cost_path) or {}).get("index") or {}
    return {
        key: index_cost.get(key)
        for key in (*NO_CHAT_USAGE, "embed_calls", "embed_tokens")
    }


def _graph_index_ready(workspace: Path) -> bool:
    output = workspace / "output"
    return all(
        (output / f"{name}.parquet").is_file()
        for name in ("entities", "relationships", "communities", "community_reports", "text_units")
    )


def build_graphrag(view, hp, dataset_dir: Path, output_dir: Path, *, force: bool = False) -> dict:
    paths = backend_paths(hp)["graphrag"]
    project = Path(paths["project_root"])
    python = paths["python"]
    workspace = Path(paths["workspace"].format(dataset=view.name))
    cost_path = workspace / "cost.json"
    # Dataset preparation (Step_0) is not index construction: it only rewrites the
    # corpus CSV and settings. The reported build time starts at Step_1.
    prepare_started = time.perf_counter()
    step0 = [
        python,
        str(project / "reproduce" / "Step_0_prepare_dataset.py"),
        "--dataset",
        view.name,
        "--dataset-root",
        str(dataset_dir.resolve()),
        "--workspace",
        str(workspace),
    ]
    code, _ = run_step(step0, project)
    if code != 0:
        raise RuntimeError(f"GraphRAG Step_0 failed with code {code}")
    prepare_seconds = time.perf_counter() - prepare_started
    started = time.perf_counter()
    step1 = [
        python,
        str(project / "reproduce" / "Step_1_build_index.py"),
        "--dataset",
        view.name,
        "--workspace",
        str(workspace),
    ]
    if force:
        step1.append("--force")
    code, output = run_step(step1, project)
    if code != 0:
        raise RuntimeError(f"GraphRAG Step_1 failed with code {code}\n{output[-2000:]}")
    elapsed = time.perf_counter() - started
    artifact = workspace / "output" / "entities.parquet"
    if not _graph_index_ready(workspace):
        raise RuntimeError(f"GraphRAG build did not produce a complete index in {workspace}")
    usage = _graphrag_usage(cost_path)
    if any(usage[key] is None for key in NO_CHAT_USAGE):
        raise RuntimeError(f"GraphRAG build did not record LLM usage in {cost_path}")
    manifest = {
        "method": "graphrag",
        "dataset": view.name,
        "corpus_sha256": view.corpus_sha256,
        "index_mtime_ns": artifact.stat().st_mtime_ns,
        "seconds": round(elapsed, 3),
        "prepare_seconds": round(prepare_seconds, 3),
        "cost_usd": None,
        "usage": usage,
        "artifacts": {
            "workspace": str(workspace),
            "cost_json": str(cost_path),
            "entities": str(artifact),
        },
    }
    write_json(workspace / "sensitivity_build.json", manifest)
    _write_manifest(output_dir, manifest)
    return manifest


def build_linearrag(view, hp, dataset_dir: Path, output_dir: Path, *, force: bool = False) -> dict:
    paths = backend_paths(hp)["linearrag"]
    project = Path(paths["project_root"])
    python = paths["python"]
    working_dir = Path(paths["working_dir"])
    chunks = paths["chunks"].format(dataset=view.name)
    # Dataset preparation (Step_0) is not index construction: it only rewrites the
    # corpus chunks. The reported build time starts at Step_1.
    prepare_started = time.perf_counter()
    step0 = [
        python,
        str(project / "reproduce" / "Step_0_prepare_dataset.py"),
        "--dataset",
        view.name,
        "--dataset-root",
        str(dataset_dir.resolve()),
        "--chunks",
        chunks,
    ]
    code, _ = run_step(step0, project)
    if code != 0:
        raise RuntimeError(f"LinearRAG Step_0 failed with code {code}")
    prepare_seconds = time.perf_counter() - prepare_started
    started = time.perf_counter()
    step1 = [
        python,
        str(project / "reproduce" / "Step_1_build_index.py"),
        "--dataset",
        view.name,
        "--chunks",
        chunks,
        "--working-dir",
        str(working_dir),
    ]
    if force:
        step1.append("--rebuild")
    code, output = run_step(step1, project)
    if code != 0:
        raise RuntimeError(f"LinearRAG Step_1 failed with code {code}\n{output[-2000:]}")
    elapsed = time.perf_counter() - started
    workspace = working_dir / view.name
    artifact = workspace / "benchmark_manifest.json"
    build = _read_json(workspace / "build_manifest.json") or {}
    manifest = {
        "method": "linearrag",
        "dataset": view.name,
        "corpus_sha256": view.corpus_sha256,
        "index_mtime_ns": artifact.stat().st_mtime_ns,
        "seconds": round(elapsed, 3),
        "prepare_seconds": round(prepare_seconds, 3),
        "cost_usd": 0.0,
        "usage": {
            **(build.get("llm_usage") or NO_CHAT_USAGE),
            "passages": build.get("passages", len(view.corpus)),
            "embedding_model": (build.get("manifest") or {}).get("embedding_model"),
        },
        "artifacts": {
            "working_dir": str(workspace),
            "chunks": chunks,
        },
    }
    write_json(workspace / "sensitivity_build.json", manifest)
    _write_manifest(output_dir, manifest)
    return manifest


def _write_manifest(output_dir: Path, manifest: dict[str, Any]) -> None:
    path = output_dir / f"build_{manifest['method']}.json"
    write_json(path, manifest)
    print(f"[build] manifest -> {path}", flush=True)


def build_external(
    method: str,
    view,
    hp,
    dataset_dir: Path,
    output_dir: Path,
    *,
    force: bool = False,
) -> dict:
    paths = backend_paths(hp).get(method, {})
    if method == "graphrag":
        workspace = Path(paths["workspace"].format(dataset=view.name))
        artifact = workspace / "output" / "entities.parquet"
        if _graph_index_ready(workspace) and not force:
            return _reuse_build(method, view, workspace, artifact, output_dir)
        # A prior partial build may have cached chat calls whose cost/time is no longer available.
        partial = (workspace / "cache").exists() or artifact.exists()
        return build_graphrag(view, hp, dataset_dir, output_dir, force=force or partial)
    if method == "linearrag":
        workspace = Path(paths["working_dir"]) / view.name
        artifact = workspace / "benchmark_manifest.json"
        if artifact.is_file() and not force:
            return _reuse_build(method, view, workspace, artifact, output_dir)
        return build_linearrag(view, hp, dataset_dir, output_dir, force=force or workspace.exists())
    raise ValueError(f"{method} has no external build step")


def _reuse_build(method: str, view, workspace: Path, artifact: Path, output_dir: Path) -> dict:
    manifest = _read_json(workspace / "sensitivity_build.json")
    if manifest is not None and manifest.get("index_mtime_ns") != artifact.stat().st_mtime_ns:
        manifest = None
    if manifest is not None and manifest.get("corpus_sha256") != view.corpus_sha256:
        raise ValueError(f"{workspace}: index corpus changed; use --rebuild")
    if manifest is None:
        usage = (
            _graphrag_usage(workspace / "cost.json")
            if method == "graphrag"
            else dict(NO_CHAT_USAGE)
        )
        manifest = {
            "method": method,
            "dataset": view.name,
            "seconds": None,
            "cost_usd": 0.0 if method == "linearrag" else None,
            "usage": usage,
            "note": "index pre-existed without benchmark build timing; use --rebuild to measure it",
        }
    manifest["reused_index"] = True
    _write_manifest(output_dir, manifest)
    return manifest
