import asyncio
import json

from aiohttp import web

import tiktoken

from benchmark.evaluation import run_sag2_postprocess as postprocess


def test_answer_metrics_keep_dataset_yes_no_rule():
    assert postprocess.answer_metrics("musique", ["yes"], "yes indeed") == {
        "exact_match": 0.0,
        "f1": 2 / 3,
    }
    assert postprocess.answer_metrics("hotpotqa", ["yes"], "yes indeed") == {
        "exact_match": 0.0,
        "f1": 0.0,
    }
    assert postprocess.answer_metrics("2wikimultihopqa", ["20 March 851"], "20 March 851")["f1"] == 1.0


def test_evidence_deduplicates_and_caps_tokens():
    encoding = tiktoken.get_encoding("o200k_base")
    evidence = postprocess.build_evidence(
        ["A\nfirst passage", "A\nfirst passage", "B\nsecond passage"],
        top_k=10,
        token_budget=5,
        encoding=encoding,
    )
    assert evidence.count("Wikipedia Title:") == 1
    assert len(encoding.encode(evidence, disallowed_special=())) <= 5


def test_paired_bootstrap_is_reproducible():
    left = [1.0, 0.0, 1.0, 0.0]
    right = [0.0, 0.0, 1.0, 0.0]
    first = postprocess.paired_bootstrap(left, right, seed=20261125, replicates=100, confidence=0.95)
    second = postprocess.paired_bootstrap(left, right, seed=20261125, replicates=100, confidence=0.95)
    assert first == second
    assert first["observed_delta"] == 0.25


def test_holm_adjustment_is_monotonic():
    rows = [
        {"comparison_id": "c1", "p_value": 0.01},
        {"comparison_id": "c2", "p_value": 0.04},
        {"comparison_id": "c3", "p_value": 0.2},
    ]
    adjusted = postprocess.holm_adjust(rows)
    values = {row["comparison_id"]: row["holm_adjusted_p_value"] for row in adjusted}
    assert values == {"c1": 0.03, "c2": 0.08, "c3": 0.2}


def test_pipeline_connects_reader_metrics_and_statistics(tmp_path):
    async def exercise():
        async def chat(_request):
            return web.json_response(
                {
                    "model": "fake-reader",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Answer: yes"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            dataset_dir = tmp_path / "dataset"
            dataset_dir.mkdir()
            (dataset_dir / "musique.json").write_text(
                json.dumps(
                    [
                        {
                            "id": "q1",
                            "question": "Is this true?",
                            "answer": "yes",
                            "paragraphs": [
                                {"title": "A", "text": "yes", "is_supporting": True}
                            ],
                        }
                    ]
                )
            )
            (dataset_dir / "musique_corpus.json").write_text(
                json.dumps([{"title": "A", "text": "yes"}])
            )
            suite = tmp_path / "suite"
            output = suite / "musique"
            output.mkdir(parents=True)
            (output / "details.jsonl").write_text(
                json.dumps(
                    {
                        "question_index": 0,
                        "dataset_sample_id": "q1",
                        "question": "Is this true?",
                        "retrieved_docs": ["A\nyes", "A\nyes"],
                        "bm25_docs": ["A\nyes"],
                        "metrics": {"Recall@1": 1.0, "Recall@2": 1.0, "Recall@5": 1.0, "Recall@10": 1.0},
                        "bm25_metrics": {"Recall@1": 1.0, "Recall@2": 1.0, "Recall@5": 1.0, "Recall@10": 1.0},
                    }
                )
                + "\n"
            )
            args = postprocess.build_parser().parse_args(
                [
                    "--suite", str(suite),
                    "--datasets", "musique",
                    "--dataset-dir", str(dataset_dir),
                    "--reader-base-url", f"http://127.0.0.1:{port}/v1",
                    "--reader-model", "fake-reader",
                    "--bootstrap-replicates", "20",
                ]
            )
            args.env_file = tmp_path / "empty.env"
            args.env_file.write_text("")
            await postprocess.run(args)
            metrics = json.loads((output / "reader/sag2/metrics.json").read_text())
            assert metrics["exact_match"] == 1.0
            assert (suite / "postprocess_statistics.json").is_file()
        finally:
            await runner.cleanup()

    asyncio.run(exercise())
