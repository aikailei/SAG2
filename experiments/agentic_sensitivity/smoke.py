#!/usr/bin/env python3
"""Offline end-to-end smoke test for the agentic-sensitivity framework.

Builds a tiny synthetic dataset, serves a fake OpenAI-compatible model in-process
(agent + IRCoT + reader), and runs the real `ExperimentRunner` for
`agentic × BM25` and `IRCoT × BM25`. No external API, GPU or dataset download.

    python scripts/agentic_sensitivity/smoke.py

Exit code 0 means: index built, both cells completed, reader answers scored,
`details.jsonl` / `metrics.json` / `summary.json` / `table.xlsx` written.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
ROOT = SCRIPTS_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

from aiohttp import web  # noqa: E402

from agentic_sensitivity.hyperparams import load  # noqa: E402
from agentic_sensitivity.report import write_report  # noqa: E402
from agentic_sensitivity.runner import ExperimentRunner  # noqa: E402

QUESTION = "Which city is the capital of the country in the evidence?"
ANSWER = "Paris"
CORPUS = [
    {"title": f"Doc {index}", "text": f"Passage {index} mentions the city item {index} in context."}
    for index in range(12)
]
CORPUS[0] = {"title": "Doc 0", "text": "Paris is the capital of France, according to passage 0."}
CORPUS[11] = {"title": "Doc 11", "text": "The zzzunique1 passage mentions the city but adds nothing."}
SAMPLES = [
    {
        "_id": f"q{index}",
        "question": QUESTION,
        "answer": ANSWER,
        "supporting_facts": [["Doc 0", 0]],
        "context": [["Doc 0", [CORPUS[0]["text"]]]],
    }
    for index in range(4)
]


def write_dataset(directory: Path) -> Path:
    (directory / "hotpotqa_corpus.json").write_text(json.dumps(CORPUS), encoding="utf-8")
    (directory / "hotpotqa.json").write_text(json.dumps(SAMPLES), encoding="utf-8")
    return directory


def chat(model, message, finish_reason):
    return web.json_response(
        {
            "model": model,
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }
    )


async def start_fake_model():
    state = {"ircot_calls": 0}

    async def handle(request):
        payload = await request.json()
        model = payload.get("model")
        messages = payload.get("messages") or [{}]
        system = messages[0].get("content", "")
        if payload.get("tools"):
            tool_outputs = [message for message in messages if message.get("role") == "tool"]
            if not tool_outputs:
                arguments = {
                    "query": QUESTION,
                    "confirmed_relations": [],
                    "unresolved_relations": ["capital city"],
                }
                return chat(
                    model,
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "sag2_search",
                                    "arguments": json.dumps(arguments),
                                },
                            }
                        ],
                    },
                    "tool_calls",
                )
            passages = json.loads(tool_outputs[0]["content"]).get("passages", [])
            ids = [passage["id"] for passage in passages[:10]]
            return chat(
                model,
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "answer": "",
                            "ranked_ids": ids,
                            "confirmed_relations": [],
                            "unresolved_relations": [],
                        }
                    ),
                },
                "stop",
            )
        if "generate one thought for current step" in system:
            state["ircot_calls"] += 1
            if state["ircot_calls"] % 2 == 1:
                text = "Thought: Doc 0 looks relevant, so I should check zzzunique1 next."
            else:
                text = f"Thought: Doc 0 states the capital, so the answer is {ANSWER}."
            return chat(model, {"role": "assistant", "content": text}, "stop")
        return chat(
            model,
            {"role": "assistant", "content": f"Thought: The evidence says so.\nAnswer: {ANSWER}"},
            "stop",
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}/v1"


async def run_smoke() -> Path:
    dataset_dir = Path(tempfile.mkdtemp(prefix="sag2_smoke_dataset_"))
    write_dataset(dataset_dir)
    workdir = Path(tempfile.mkdtemp(prefix="sag2_smoke_run_"))
    runner, base_url = await start_fake_model()
    os.environ.update(
        {
            "LLM_BASE_URL": base_url,
            "LLM_MODEL": "fake-agent",
            "LLM_API": "chat",
            "LLM_API_KEY": "smoke",
            "ANSWER_LLM_BASE_URL": base_url,
            "ANSWER_LLM_MODEL": "fake-reader",
            "ANSWER_LLM_API_KEY": "smoke",
            "ANSWER_LLM_TEMPERATURE": "0",
            "ANSWER_LLM_MAX_TOKENS": "128",
        }
    )
    hp = load()
    cells = [
        {
            "dataset": "hotpotqa",
            "agent": agent,
            "method": "bm25",
            "preset": "smoke",
            "return_k": 10,
            "rank_k": 10,
        }
        for agent in ("agentic", "ircot")
    ]
    experiment = ExperimentRunner(
        hp,
        cells,
        dataset_dir=dataset_dir,
        cache_dir=workdir / "cache",
        output_root=workdir / "output",
        concurrency=2,
        limit=None,
        offset=0,
    )
    try:
        result = await experiment.run(["hotpotqa"])
    finally:
        await runner.cleanup()
    assert len(result["cells"]) == 2, result
    for summary in result["cells"]:
        assert summary["question_count"] == len(SAMPLES), summary
        assert summary["failures"] == 0, summary
        assert summary["metrics"]["R@10"] == pytest_approx(1.0), summary
        assert summary["metrics"]["EM"] == pytest_approx(1.0), summary
        assert summary["metrics"]["F1"] == pytest_approx(1.0), summary
        assert summary["calls"]["mean_per_question"] >= 1, summary
    paths = write_report(workdir / "output", result["cells"])
    assert Path(paths["xlsx"]).is_file()
    assert (workdir / "output" / "summary.json").is_file()
    print("\nSMOKE OK")
    print((workdir / "output" / "table.md").read_text(encoding="utf-8"))
    print(f"artifacts: {workdir / 'output'}")
    return workdir / "output"


def pytest_approx(value):
    class _Approx:
        def __eq__(self, other):
            return abs(float(other) - value) < 1e-9

        def __repr__(self):
            return repr(value)

    return _Approx()


def main() -> None:
    asyncio.run(run_smoke())


if __name__ == "__main__":
    main()
