from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from harness.config import Config
from harness.datasets import DatasetBundle, Question
from harness.pipeline import Pipeline
from harness.retry import EndpointError
from harness.worker import _error_from
from parameter_sensitivity import run_sensitivity as sweep


@pytest.mark.parametrize(
    "missing,skip", [(0, True), (1, True), (2, True), (3, False), (1000, False)]
)
def test_skip_small_gaps_without_promoting_partial_results(missing, skip):
    row = dict(
        status="partial" if missing else "complete",
        build_status="ok",
        answered=1000 - missing,
        empty=0,
        retrieved=1000,
        expected=1000,
    )
    assert sweep.can_skip(row, 2) is skip
    if missing:
        assert row["status"] == "partial"
        assert not sweep.can_skip(row, 0)
    row.update(status="settings_mismatch")
    assert not sweep.can_skip(row, 2)


def test_sweep_does_not_retry_a_failed_pipeline(monkeypatch):
    cell = SimpleNamespace(
        name="k_02",
        config=SimpleNamespace(source="k_02.yaml"),
        max_hops=2,
        candidate_k=100,
        seed_k=2,
        term_limit=20,
        incoming_cap=20,
    )
    row = dict(status="not_started", cell=cell.name)
    call = Mock(return_value=1)
    monkeypatch.setattr(sweep, "cell_result", lambda _: row)
    monkeypatch.setattr(sweep, "write_report", lambda _: [row])
    monkeypatch.setattr(sweep.subprocess, "call", call)
    with pytest.raises(SystemExit, match="stopping sweep"):
        sweep.run_cell(cell, [cell], 2)
    call.assert_called_once()


def test_endpoint_error_leaves_the_queue_pending(tmp_path, monkeypatch):
    config = Config(
        {
            "run": {"output_dir": str(tmp_path)},
            "datasets": {"musique": {}},
            "baselines": {"sag2": {}},
            "llm": {"base_url": "test", "model": "test"},
        },
        env={},
        source=tmp_path / "test.yaml",
    )
    questions = [Question(str(i), i, "Who?") for i in range(20)]
    bundle = DatasetBundle("musique", "musique", [], questions, {})
    session = Mock()
    session.retrieve.side_effect = _error_from(
        {"kind": "endpoint", "message": "JEV HTTP 404"}, "worker"
    )
    adapter = Mock(parallel_workers=1, retrieve_timeout=1)
    adapter.open_session.return_value = nullcontext(session)
    monkeypatch.setattr("harness.pipeline.BaselineAdapter", lambda *_: adapter)
    monkeypatch.setattr("harness.pipeline.Reader", lambda _: None)
    with Pipeline(config, concurrency=1) as pipeline:
        store = pipeline.open_store("musique")
        store.save_build(
            "sag2",
            "musique",
            fingerprint="test",
            status="ok",
            seconds=0,
            artifacts={},
            stats_json="{}",
        )
        with pytest.raises(EndpointError, match="HTTP 404"):
            pipeline.retrieve_one("musique", pipeline.specs["musique"], bundle, "sag2")
        session.retrieve.assert_called_once()
        assert store.status_counts("sag2", "musique") == {"pending": 19, "failed": 1}
        assert len(store.pending_qids("sag2", "musique")) == 20
