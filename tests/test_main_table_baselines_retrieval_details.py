import csv
import json
import sqlite3
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from harness.config import Config
from harness.datasets import DatasetBundle, Document, Question
from harness.pipeline import Pipeline
from harness.reader import AnswerResult
from harness.stats import RetrievalStatistics
from harness.summary import METRIC_KEYS, build_summary, write_summary


@pytest.mark.parametrize(("baseline", "first_ranking"), [
    ("sag2", [1]), ("sag2", []), ("kirag", [1]),
])
def test_reader_failure_does_not_hide_detailed_retrieval(tmp_path, monkeypatch, baseline, first_ranking):
    cfg = Config({"run": {"output_dir": str(tmp_path)}, "baselines": {baseline: {}},
                  "llm": {"model": "test", "base_url": "test"},
                  "datasets": {"musique": {}}}, env={}, source=tmp_path / "test.yaml")
    question = Question("q1", 0, "Who?", [0, 1], ["Jules"])
    bundle = DatasetBundle("musique", "musique", [Document(0, "zero", ""), Document(1, "one", "")],
                           [question], {})
    result = {"ranked_ids": first_ranking, "scores": [0.8] if first_ranking else []}
    usage = {"judgments": 30, "input_tokens": 11, "output_tokens": 13, "requests": 4}
    if baseline == "sag2":
        result["details"] = {"jev_usage": usage, "trace": [{"hop": 1}]}
    session = Mock()
    session.retrieve.return_value = result, {"llm.input": 11, "llm.output": 13}
    reader = Mock()
    reader.answer.side_effect = RuntimeError("reader unavailable")
    with Pipeline(cfg) as pipeline:
        store = pipeline.open_store("musique")
        store.register_questions(baseline, "musique", [question.as_dict()])
        arguments = dict(store=store, baseline_name=baseline, dataset="musique", bundle=bundle,
                         spec=pipeline.specs["musique"], session=session, reader=reader,
                         question=question, stats=RetrievalStatistics(label="test"))
        pipeline.answer_one(**arguments)
        summary = build_summary(cfg)
        retrieval = summary["datasets"]["musique"]["results"][baseline]["retrieval"]
        assert retrieval["status"]["failed"] == 1
        path = tmp_path / "musique" / "state.sqlite3"
        with sqlite3.connect(path) as conn:
            tables = {name for name, in conn.execute("SELECT name FROM sqlite_master")}
            if baseline == "kirag":
                assert "retrieval_details" not in tables
                assert "retrieval_details" not in retrieval
                assert tuple(retrieval["metrics"]) == METRIC_KEYS
                assert retrieval["metrics"]["R@10"] is None
            else:
                trace, metrics = conn.execute(
                    "SELECT details_json, metrics_json FROM retrieval_details"
                ).fetchone()
                assert json.loads(trace) == result["details"]
                assert json.loads(metrics)["R@1"] == (0.5 if first_ranking else 0)
                assert retrieval["metrics"]["R@10"] == (50.0 if first_ranking else 0)
                assert retrieval["metrics"]["Judgments"] == 30

        reader.answer.side_effect = None
        reader.answer.return_value = AnswerResult("Jules", "Answer: Jules", "stop", 1, None, 1, 0)
        usage["judgments"] = 40
        result.update(ranked_ids=[1], scores=[0.8])
        store.save_build(baseline, "musique", fingerprint="test", status="ok", seconds=0,
                         artifacts={}, stats_json="{}")
        monkeypatch.setattr("harness.pipeline.Reader", lambda _: reader)
        adapter = Mock()
        adapter.return_value.open_session.return_value = nullcontext(session)
        adapter.return_value.parallel_workers = 1
        adapter.return_value.retrieve_timeout = 60
        monkeypatch.setattr("harness.pipeline.BaselineAdapter", adapter)
        pipeline.retrieve_one("musique", pipeline.specs["musique"], bundle, baseline)
        summary = build_summary(cfg)
        _, csv_path = write_summary(summary, tmp_path)
        with csv_path.open() as stream:
            row = next(csv.DictReader(stream))
        assert float(row["EM"]) == 100
        assert float(row["R@10"]) == 50
        if baseline == "kirag":
            assert session.retrieve.call_count == 2
            assert "Judgments" not in row
            assert "R@1" not in row
        else:
            if first_ranking:
                adapter.assert_not_called()
                assert session.retrieve.call_count == 1
                assert store.attempts(baseline, "musique", "q1")[-1]["phase"] == "reader"
            else:
                assert session.retrieve.call_count == 2
            assert float(row["Judgments"]) == (30 if first_ranking else 40)
            assert int(row["judgments_total"]) == (30 if first_ranking else 40)
            assert int(row["judgments_covered"]) == 1
            assert float(row["R@1"]) == 50
            assert float(row["Hit@1"]) == 100
