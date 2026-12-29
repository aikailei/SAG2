import csv
import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from experiments.main_results import run_pipeline
from harness.config import Config
from harness.store import DETAIL_SCHEMA, SCHEMA, QuestionStore
from harness.summary import build_summary
from parameter_sensitivity import summarize


def test_directory_summary_uses_only_requested_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "sweep"
    root.mkdir()
    experiment = Mock()
    monkeypatch.setattr(run_pipeline.Experiment, "from_yaml", experiment)
    aggregate = Mock(return_value=[{"status": "complete"}, {"status": "partial"}])
    monkeypatch.setattr(summarize, "summarize_directory", aggregate)

    assert run_pipeline.main(["summary", "--output-dir", "sweep"]) == 0
    aggregate.assert_called_once_with(root)
    experiment.assert_not_called()
    assert "1/2 configurations complete" in capsys.readouterr().out


def _tiny_run(folder, questions, *, k=10, term_limit=20, baseline="sag2", recall=0.5):
    settings = {
        "datasets": {"musique": {"questions": str(questions)}},
        "baselines": {baseline: {"options": {"seed_k": k, "expansion_term_limit": term_limit}}},
    }
    db = folder / "musique" / "state.sqlite3"
    db.parent.mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps(settings))
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript(SCHEMA)
        conn.execute(DETAIL_SCHEMA)
        conn.execute(
            "INSERT INTO builds (baseline, dataset, fingerprint, status) VALUES (?, 'musique', 'test', 'ok')",
            (baseline,),
        )
        for qid, score, judgments in [("a", 1.0, 15), ("b", recall, 40)]:
            conn.execute(
                """INSERT INTO questions (baseline, dataset, qid, status, em, f1, created_at, updated_at)
                   VALUES (?, 'musique', ?, 'answered', ?, ?, '', '')""",
                (baseline, qid, float(qid == "a"), score),
            )
            conn.execute(
                """INSERT INTO retrieval_details
                   (baseline, dataset, qid, details_json, metrics_json, judgments, updated_at)
                   VALUES (?, 'musique', ?, '{}', ?, ?, '')""",
                (baseline, qid, json.dumps({"R@10": score}), judgments),
            )


def test_directory_summary_reads_only_selected_sweep_journals(tmp_path, monkeypatch):
    monkeypatch.setattr(summarize, "EXPECTED", 2)
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{"id": "a"}, {"id": "b"}]))
    root = tmp_path / "sweep"
    _tiny_run(root / "k_10", questions)
    _tiny_run(root / "l_01", questions, term_limit=1, recall=0.0)
    _tiny_run(root / "k_03", questions, k=3, baseline="kirag")
    _tiny_run(root / "notes", questions, baseline="cirag")
    _tiny_run(tmp_path / "k_02", questions, k=2)
    (root / "k_02").symlink_to(tmp_path / "k_02", target_is_directory=True)

    assert run_pipeline.main(["summary", "--output-dir", str(root)]) == 0
    assert not list(root.glob("summary_other.*"))
    assert not list(tmp_path.glob("summary.*"))
    report = json.loads((root / "summary.json").read_text())
    assert report["axes"] == {
        "H": ["k_10"],
        "B": ["k_10"],
        "K": ["k_10"],
        "L": ["l_01", "k_10"],
        "M": ["k_10"],
    }
    assert [r["cell"] for r in report["cells"]] == ["k_10", "l_01"]
    with (root / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["axis"], r["cell"]) for r in rows] == [
        ("H", "k_10"),
        ("B", "k_10"),
        ("K", "k_10"),
        ("L", "l_01"),
        ("L", "k_10"),
        ("M", "k_10"),
    ]
    for row in [*report["cells"], *rows]:
        expected = 75.0 if row["cell"] == "k_10" else 50.0
        assert row["status"] == "complete"
        assert int(row["answered"]) == int(row["retrieved"]) == 2
        assert float(row["R@10"]) == float(row["F1"]) == expected
        assert float(row["EM"]) == 50.0
        assert int(row["Judgments_total"]) == 55
        assert float(row["Judgments_per_question"]) == 27.5


def test_no_journals_leaves_old_reports_intact(tmp_path):
    files = [tmp_path / "summary.csv", tmp_path / "summary.json"]
    for path in files:
        path.write_text("previous report")
    assert run_pipeline.main(["summary", "--output-dir", str(tmp_path)]) == 2
    assert all(path.read_text() == "previous report" for path in files)


@pytest.mark.parametrize(
    "arguments",
    [
        ["run"],
        ["summary", "--config", "pipeline.yaml"],
        ["summary", "--baselines", "kirag"],
        ["summary", "--datasets", "hotpotqa"],
    ],
)
def test_directory_summary_rejects_conflicting_options(arguments):
    with pytest.raises(SystemExit) as error:
        run_pipeline.parse_args([*arguments, "--output-dir", "sweep"])
    assert error.value.code == 2


def test_single_experiment_summary_keeps_yaml_selection(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(run_pipeline.Experiment, "from_yaml", factory)

    assert run_pipeline.main(["summary", "--config", "custom.yaml"]) == 0
    assert factory.call_args.args == ("custom.yaml",)
    factory.return_value.summary.assert_called_once_with()
    factory.return_value.close.assert_called_once_with()


def test_readonly_store_is_a_consistent_snapshot(tmp_path):
    path = tmp_path / "sweep #1" / "state.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        QuestionStore(path, readonly=True)
    assert not path.parent.exists()

    pair = ("sag2", "musique")
    with QuestionStore(path) as writer:
        writer.register_questions(*pair, [{"qid": "1", "question": "Who?"}])
        with QuestionStore(path, readonly=True) as reader:
            assert reader.aggregate(*pair)["pending"] == 1
            writer.set_status(*pair, "1", "answered")
            assert reader.status_counts(*pair)["pending"] == 1
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                reader.set_status(*pair, "1", "failed")
        with QuestionStore(path, readonly=True) as refreshed:
            assert refreshed.status_counts(*pair)["answered"] == 1


def test_build_summary_leaves_existing_schema_and_journal_mode_intact(tmp_path):
    config = Config(
        {
            "run": {"output_dir": str(tmp_path)},
            "datasets": {"musique": {}},
            "baselines": {"sag2": {}},
        },
        env={},
        source=tmp_path / "pipeline.yaml",
    )
    path = tmp_path / "musique" / "state.sqlite3"
    with QuestionStore(path) as store:
        store.register_questions("sag2", "musique", [{"qid": "1", "question": "Who?"}])
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("DROP TABLE attempts")
    finally:
        conn.close()
    before = path.read_bytes()
    result = build_summary(config)["datasets"]["musique"]["results"]["sag2"]
    assert result["retrieval"]["questions"] == 1
    assert path.read_bytes() == before
