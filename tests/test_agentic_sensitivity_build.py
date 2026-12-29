import asyncio
import json
from types import SimpleNamespace

import pytest

from agentic_sensitivity import build as build_module
from agentic_sensitivity.backends import bge
from agentic_sensitivity.hyperparams import load
from agentic_sensitivity.runner import ExperimentRunner
from agentic_sensitivity.smoke import CORPUS, write_dataset


def test_bge_build_is_available_for_first_cell_and_reuses_measurements(tmp_path, monkeypatch):
    write_dataset(tmp_path)
    embedded_documents = []

    async def embed_batch(texts):
        embedded_documents.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    client = SimpleNamespace(embed_batch=embed_batch, usage={"requests": 1, "input_tokens": 97})
    monkeypatch.setattr(bge, "make_token_counter", lambda _: (len, "test-counter"))
    monkeypatch.setattr(bge.BgeBackend, "_embedding_client", lambda _: client)
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "test-model")

    async def capture_cell(self, cell, build):
        assert "bge" in self._backends
        assert len(embedded_documents) == len(CORPUS)
        assert build["method"] == cell["method"]
        assert build["seconds"] is not None
        assert build["usage"]["chat_input_tokens"] == build["usage"]["chat_output_tokens"] == 0
        assert build["usage"]["embed_tokens"] == 97
        return build

    monkeypatch.setattr(ExperimentRunner, "_run_cell", capture_cell)
    hp = load()
    cells = [
        {"dataset": "hotpotqa", "agent": agent, "method": "bge"}
        for agent in ("agentic", "ircot")
    ]

    def run(output_dir):
        runner = ExperimentRunner(
            hp,
            cells,
            dataset_dir=tmp_path,
            cache_dir=tmp_path / "cache",
            output_root=tmp_path / output_dir,
            concurrency=2,
            limit=None,
            offset=0,
            index_workers=1,
        )
        return asyncio.run(runner.run(["hotpotqa"]))["cells"]

    fresh = run("first")
    reused = run("second")
    assert not any(build["reused_index"] for build in fresh)
    assert all(build["reused_index"] for build in reused)
    assert [build["seconds"] for build in fresh] == [build["seconds"] for build in reused]


@pytest.mark.parametrize("method", ["graphrag", "linearrag"])
def test_external_build_seconds_skip_dataset_prepare(tmp_path, monkeypatch, method):
    """Step_0 only rewrites the corpus; the reported index time starts at Step_1."""

    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(build_module.time, "perf_counter", clock)

    def fake_run_step(command, cwd, *, timeout=86_400):
        clock.now += 7.0 if "Step_0_prepare_dataset.py" in " ".join(map(str, command)) else 2.5
        return 0, ""

    monkeypatch.setattr(build_module, "run_step", fake_run_step)

    workspace = tmp_path / "ws"
    working_dir = tmp_path / "work"
    monkeypatch.setattr(
        build_module,
        "backend_paths",
        lambda _hp: {
            method: {
                "project_root": str(tmp_path / "project"),
                "python": "python",
                "workspace": str(workspace),
                "working_dir": str(working_dir),
                "chunks": str(tmp_path / "{dataset}.chunks.json"),
            }
        },
    )
    view = SimpleNamespace(name="hotpotqa", corpus_sha256="abc", corpus=[{}])
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    if method == "graphrag":
        (workspace / "output").mkdir(parents=True)
        for name in ("entities", "relationships", "communities", "community_reports", "text_units"):
            (workspace / "output" / f"{name}.parquet").write_bytes(b"")
        (workspace / "cost.json").write_text(
            json.dumps(
                {
                    "index": {
                        "chat_calls": 1,
                        "chat_input_tokens": 10,
                        "chat_output_tokens": 2,
                        "embed_calls": 1,
                        "embed_tokens": 3,
                    }
                }
            ),
            encoding="utf-8",
        )
        manifest = build_module.build_graphrag(view, object(), tmp_path, output_dir)
    else:
        index_dir = working_dir / view.name
        index_dir.mkdir(parents=True)
        (index_dir / "benchmark_manifest.json").write_text("{}", encoding="utf-8")
        (index_dir / "build_manifest.json").write_text(
            json.dumps(
                {
                    "passages": 1,
                    "llm_usage": {
                        "chat_calls": 0,
                        "chat_input_tokens": 0,
                        "chat_output_tokens": 0,
                    },
                }
            ),
            encoding="utf-8",
        )
        manifest = build_module.build_linearrag(view, object(), tmp_path, output_dir)

    assert manifest["seconds"] == 2.5
    assert manifest["prepare_seconds"] == 7.0
