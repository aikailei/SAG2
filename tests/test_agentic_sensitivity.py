import asyncio
import csv
import json
import sys
import zipfile
from pathlib import Path

import aiohttp
from aiohttp import web
import pytest

from agentic_sensitivity.accounting import Ledger
from agentic_sensitivity.agents import run_agentic_cell, run_ircot_cell
from agentic_sensitivity.agents.ircot import extract_answer
from agentic_sensitivity.backends.base import BaseBackend
from agentic_sensitivity.backends.bm25 import Bm25Backend
from agentic_sensitivity.backends.remote import JsonLineWorker
from agentic_sensitivity.corpus import DatasetView
from agentic_sensitivity.hyperparams import flatten, load
from agentic_sensitivity.metrics import (
    answer_metrics,
    paired_bootstrap,
    retrieval_metrics,
    token_f1,
)
from agentic_sensitivity.reader import Reader
from agentic_sensitivity.report import MAIN_COLUMNS, write_report
from agentic_sensitivity.types import RetrievalOutcome
from sag2 import ONE_PASSAGE_CHUNK_POLICY, CorpusIndex
from model_api import RequestJournal

QUESTION = "Which city is the answer?"
GOLD_DOC = "Doc 0\nEvidence 0 zephyrunique about topic 0."
CORPUS = [
    {"title": f"Doc {index}", "text": f"Evidence {index} zephyrunique about topic {index}."}
    if index == 0
    else {"title": f"Doc {index}", "text": f"Evidence {index} about topic {index}."}
    for index in range(6)
]
SAMPLES = [
    {
        "_id": "q1",
        "question": QUESTION,
        "answer": "Paris",
        "supporting_facts": [["Doc 0", 0]],
        "context": [["Doc 0", ["Evidence 0 zephyrunique about topic 0."]]],
    },
    {
        "_id": "q2",
        "question": "Which city is the second answer?",
        "answer": "Berlin",
        "supporting_facts": [["Doc 2", 0]],
        "context": [["Doc 2", ["Evidence 2 about topic 2."]]],
    },
]


def make_dataset(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "hotpotqa_corpus.json").write_text(json.dumps(CORPUS), encoding="utf-8")
    (tmp_path / "hotpotqa.json").write_text(json.dumps(SAMPLES), encoding="utf-8")
    return tmp_path


def make_index(view: DatasetView, tmp_path: Path) -> CorpusIndex:
    return CorpusIndex(
        tmp_path / "index.one-passage.sqlite",
        view.corpus,
        view.corpus_sha256,
        1200,
        chunk_policy=ONE_PASSAGE_CHUNK_POLICY,
    )


class FixedBackend(BaseBackend):
    name = "fixed"
    display_name = "Fixed"

    def __init__(self, view, order=None, orders=None):
        super().__init__(view)
        self.orders = orders or [order or list(range(len(view.corpus)))]
        self.queries = []

    def tool_description(self, return_k: int) -> str:
        return f"Search the fixed corpus, returning up to {return_k} passages. "

    async def search(self, query, limit, context=None):
        self.queries.append(query)
        order = self.orders[min(len(self.queries) - 1, len(self.orders) - 1)]
        rows = [(document_id, 1.0 / (rank + 1)) for rank, document_id in enumerate(order)]
        usage = {"requests": 1, "input_tokens": 10, "output_tokens": 0, "provider_cost_usd": None}
        self.record_usage(usage)
        return RetrievalOutcome(
            candidates=self.candidate_rows(rows, limit),
            usage=usage,
            elapsed_ms=1,
            trace=[],
            algorithm="Fixed",
        )


# --------------------------------------------------------------------------- metrics


def test_retrieval_metrics_dedupe_and_all_evidence():
    gold = [GOLD_DOC, "Doc 1\nEvidence 1 about topic 1."]
    ranked = [GOLD_DOC, GOLD_DOC, "Doc 1\nEvidence 1 about topic 1.", "Doc 3\nx"]
    metrics = retrieval_metrics(gold, ranked, [1, 2, 5], 2)
    assert metrics["R@1"] == pytest.approx(0.5)
    assert metrics["R@2"] == pytest.approx(1.0)
    assert metrics["AE@2"] == 1.0
    assert metrics["AE@5"] == 1.0
    assert metrics["Hit@1"] == 1.0


def test_answer_metrics_yes_no_rule_and_f1():
    assert answer_metrics("yes", ["yes"], "hotpotqa") == {"EM": 1.0, "F1": 1.0}
    assert answer_metrics("no", ["yes"], "hotpotqa") == {"EM": 0.0, "F1": 0.0}
    assert token_f1("the Eiffel Tower", "Eiffel Tower") == pytest.approx(1.0)
    assert answer_metrics("", ["Paris"], "musique") == {"EM": 0.0, "F1": 0.0}
    assert answer_metrics("Paris", [], "musique") == {"EM": None, "F1": None}


def test_answer_metrics_scores_every_gold_and_alias():
    """Every gold counts and the best match wins, the rule the other tables use."""
    gold = ["June 1982", "06/1982", "June of 1982"]
    assert answer_metrics("06/1982", gold, "musique") == {"EM": 1.0, "F1": 1.0}
    assert answer_metrics("June 1982", gold, "musique")["EM"] == 1.0
    plain = answer_metrics("june 1982.", gold, "musique")
    assert plain == {"EM": 1.0, "F1": 1.0}
    # A non-gold answer still scores zero on both.
    assert answer_metrics("March 1982", gold, "musique")["EM"] == 0.0


def test_paired_bootstrap_is_deterministic():
    first = paired_bootstrap([1.0, 0.0, 1.0], [0.0, 0.0, 1.0], n=200, seed=7)
    second = paired_bootstrap([1.0, 0.0, 1.0], [0.0, 0.0, 1.0], n=200, seed=7)
    assert first == second
    assert first["mean"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------- corpus


def test_dataset_view_and_bm25_backend(tmp_path):
    view = DatasetView("hotpotqa", make_dataset(tmp_path))
    assert view.describe()["gold_not_in_corpus"] == 0
    assert view.full_doc(0) == GOLD_DOC
    assert view.gold_answers(view.records[0]) == ["Paris"]
    index = make_index(view, tmp_path)
    try:
        backend = Bm25Backend(view, index)
        outcome = asyncio.run(backend.search("zephyrunique", 5))
        assert outcome.candidates
        assert outcome.candidates[0]["document_id"] == 0
        assert outcome.candidates[0]["full_doc"] == GOLD_DOC
    finally:
        index.close()


# ----------------------------------------------------------------------------- LLM


def _chat_response(model, message, finish_reason):
    return web.json_response(
        {
            "model": model,
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }
    )


async def _start_llm_server(state):
    async def handle(request):
        payload = await request.json()
        system = (payload.get("messages") or [{}])[0].get("content", "")
        model = payload.get("model")
        if payload.get("tools"):
            state["agent_calls"] += 1
            history = payload["messages"]
            tool_outputs = [m for m in history if m.get("role") == "tool"]
            if len(tool_outputs) < state.get("agent_searches", 1):
                assert payload.get("tool_choice") != "none"
                arguments = {
                    "query": QUESTION,
                    "confirmed_relations": [],
                    "unresolved_relations": ["find the city"],
                }
                return _chat_response(
                    model,
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call-{state['agent_calls']}",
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
            state["final_tool_choice"] = payload.get("tool_choice")
            passages = json.loads(tool_outputs[0]["content"])["passages"]
            ids = [passage["id"] for passage in passages[:3]]
            return _chat_response(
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
            state.setdefault("ircot_prompts", []).append(payload["messages"][1]["content"])
            if state["ircot_calls"] == state.get("ircot_answer_at", 2):
                text = "Thought: Doc 0 is evidence, so the answer is Paris."
            elif state["ircot_calls"] == 1:
                text = "Thought: Doc 0 mentions the first topic, so I should check Doc 2."
            else:
                text = f"Thought: Doc {state['ircot_calls']} does not give the city."
            return _chat_response(model, {"role": "assistant", "content": text}, "stop")
        if state.get("empty_reader_answer"):
            state["reader_calls"] = state.get("reader_calls", 0) + 1
            return _chat_response(model, {"role": "assistant", "content": "Insufficient evidence."}, "stop")
        state["reader_calls"] = state.get("reader_calls", 0) + 1
        return _chat_response(
            model,
            {"role": "assistant", "content": "Thought: It is Paris.\nAnswer: Paris"},
            "stop",
        )

    async def handle_responses(request):
        payload = await request.json()
        assert "messages" not in payload
        state["ircot_calls"] += 1
        return web.json_response({
            "model": payload["model"],
            "status": "completed",
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "Thought: The passage gives France, so the answer is Paris."},
            ]}],
            "usage": {"input_tokens": 21, "output_tokens": 6},
        })

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle)
    app.router.add_post("/v1/responses", handle_responses)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}/v1"


@pytest.mark.parametrize("searches", [1, 3])
def test_agentic_cell_search_budget_then_reader(tmp_path, searches):
    view = DatasetView("hotpotqa", make_dataset(tmp_path))
    index = make_index(view, tmp_path)
    hp = load()

    async def scenario():
        state = {"agent_calls": 0, "ircot_calls": 0, "agent_searches": searches}
        runner, base_url = await _start_llm_server(state)
        try:
            async with aiohttp.ClientSession() as session:
                journal = RequestJournal(session, tmp_path / "requests" / "agentic")
                result = await run_agentic_cell(
                    index=index,
                    jev=None,
                    question=QUESTION,
                    journal=journal,
                    llm_settings={
                        "base_url": base_url,
                        "model": "fake-agent",
                        "api": "chat",
                        "reasoning_effort": "default",
                    },
                    api_key="secret",
                    hp=hp,
                    backend=FixedBackend(view),
                    return_k=5,
                    rank_k=3,
                )
                assert result["search_calls"] == searches
                assert state["final_tool_choice"] == ("none" if searches == 3 else None)
                assert result["llm_usage"]["input_tokens"] == 20 * (searches + 1)
                assert result["llm_usage"]["output_tokens"] == 5 * (searches + 1)
                assert len(result["candidates"]) == 3
                ranked = [candidate["full_doc"] for candidate in result["candidates"]]
                assert ranked[0] == GOLD_DOC
                reader = Reader(journal, reader_settings(base_url))
                answer = await reader.answer(QUESTION, ranked)
                assert answer["answer"] == "Paris"
                metrics = retrieval_metrics([GOLD_DOC], ranked, [1, 2, 5], 3)
                assert metrics["R@1"] == 1.0
                assert metrics["AE@3"] == 1.0
        finally:
            await runner.cleanup()
            index.close()

    asyncio.run(scenario())


# --------------------------------------------------------------------------- retries


async def _start_reader_retry_server(replies):
    state = {"prompts": []}

    async def handle(request):
        payload = await request.json()
        state["prompts"].append(payload["messages"])
        text, finish = replies[min(len(state["prompts"]) - 1, len(replies) - 1)]
        return _chat_response(payload["model"], {"role": "assistant", "content": text}, finish)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}/v1", state


def test_reader_retries_when_answer_marker_is_missing(tmp_path):
    async def scenario():
        server, base_url, state = await _start_reader_retry_server(
            [("Thought: Paris, I think.", "stop"), ("Thought: done.\nAnswer: Paris", "stop")]
        )
        try:
            async with aiohttp.ClientSession() as session:
                journal = RequestJournal(session, tmp_path / "requests")
                reader = Reader(journal, reader_settings(base_url))
                result = await reader.answer(QUESTION, [GOLD_DOC])
                assert result["answer"] == "Paris"
                assert result["attempts"] == 2
                assert result["retry_problem"] is None
                assert result["usage"]["requests"] == 2
                retry = state["prompts"][1]
                # The rejected reply and a corrective instruction ride along,
                # otherwise the journal would replay the same bad response.
                assert retry[2] == {"role": "assistant", "content": "Thought: Paris, I think."}
                assert retry[3]["role"] == "user"
                assert "did not contain a line starting with" in retry[3]["content"]

                replayed = await reader.answer(QUESTION, [GOLD_DOC])
                assert replayed["answer"] == "Paris"
                assert replayed["attempts"] == 2
                assert len(state["prompts"]) == 2  # both attempts came from the journal
        finally:
            await server.cleanup()

    asyncio.run(scenario())


def test_reader_retries_a_truncated_answer(tmp_path):
    async def scenario():
        server, base_url, state = await _start_reader_retry_server(
            [("Thought: rambling without an answer", "length"), ("Thought: ok.\nAnswer: Paris", "stop")]
        )
        try:
            async with aiohttp.ClientSession() as session:
                journal = RequestJournal(session, tmp_path / "requests")
                reader = Reader(journal, reader_settings(base_url))
                result = await reader.answer(QUESTION, [GOLD_DOC])
                assert result["answer"] == "Paris"
                assert result["attempts"] == 2
                # A truncated reply is not replayed into the prompt.
                assert all(message["role"] != "assistant" for message in state["prompts"][1])
        finally:
            await server.cleanup()

    asyncio.run(scenario())


def test_retry_until_stops_after_the_retry_budget():
    from agentic_sensitivity.retry import retry_until

    async def scenario():
        seen = []

        async def attempt(index, previous, problem):
            seen.append((index, previous, problem))
            return index

        result, problem, attempts = await retry_until(attempt, retries=2, failure=lambda value: "bad")
        assert (result, problem, attempts) == (2, "bad", 3)
        assert [item[0] for item in seen] == [0, 1, 2]
        assert seen[1][1:] == (0, "bad")

    asyncio.run(scenario())


def test_is_failed_row_flags_errors_and_agent_fallbacks():
    from agentic_sensitivity.runner import is_failed_row

    assert is_failed_row({"error": "Reader returned no parseable answer"})
    assert is_failed_row({"error": None, "agent_final": {"fallback_rationale": "no JSON"}})
    assert not is_failed_row({"error": None, "agent_final": {"answer": ""}})


def test_agentic_retries_an_empty_final_answer_without_tools(tmp_path):
    view = DatasetView("hotpotqa", make_dataset(tmp_path))
    index = make_index(view, tmp_path)
    hp = load()

    async def scenario():
        state = {"final_payload": None}

        async def handle(request):
            payload = await request.json()
            model = payload["model"]
            tool_outputs = [m for m in payload["messages"] if m.get("role") == "tool"]
            if payload.get("tools"):
                if len(tool_outputs) < 3:
                    arguments = {
                        "query": QUESTION,
                        "confirmed_relations": [],
                        "unresolved_relations": ["find the city"],
                    }
                    return _chat_response(
                        model,
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call-{len(tool_outputs)}",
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
                # Budget exhausted: tools are present, tool_choice forbids a
                # call, and the provider returns an empty turn.
                assert payload.get("tool_choice") == "none"
                return _chat_response(model, {"role": "assistant", "content": None}, "stop")
            state["final_payload"] = payload
            passages = json.loads(tool_outputs[-1]["content"])["passages"]
            ids = [passage["id"] for passage in passages[:3]]
            return _chat_response(
                model,
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "answer": "Paris",
                            "ranked_ids": ids,
                            "confirmed_relations": [],
                            "unresolved_relations": [],
                        }
                    ),
                },
                "stop",
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle)
        server = web.AppRunner(app)
        await server.setup()
        site = web.TCPSite(server, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                journal = RequestJournal(session, tmp_path / "requests")
                result = await run_agentic_cell(
                    index=index,
                    jev=None,
                    question=QUESTION,
                    journal=journal,
                    llm_settings={
                        "base_url": f"http://127.0.0.1:{port}/v1",
                        "model": "fake-agent",
                        "api": "chat",
                        "reasoning_effort": "default",
                    },
                    api_key="secret",
                    hp=hp,
                    backend=FixedBackend(view),
                    return_k=5,
                    rank_k=3,
                )
                assert result["search_calls"] == 3
                assert result["final"].get("fallback_rationale") is None
                assert result["final"]["answer"] == "Paris"
                assert "tools" not in state["final_payload"]
                assert "tool_choice" not in state["final_payload"]
        finally:
            await server.cleanup()
            index.close()

    asyncio.run(scenario())


def test_ircot_extracts_official_answer_format():
    assert extract_answer("The city is Paris. So the answer is: Paris.") == "Paris"
    assert extract_answer("So the answer is Paris.") == "Paris"
    assert extract_answer("Doc 0 does not give the city.") is None


@pytest.mark.parametrize("api, answer_at, expected_searches", [
    ("chat", 1, 1), ("chat", 2, 2), ("chat", 3, 3), ("chat", None, 3), ("responses", 1, 1),
])
def test_ircot_stops_on_answer_or_search_cap(tmp_path, api, answer_at, expected_searches):
    view = DatasetView("hotpotqa", make_dataset(tmp_path))
    hp = load()
    hp.section("ircot")["paragraphs_in_prompt"] = 2

    async def scenario():
        state = {"agent_calls": 0, "ircot_calls": 0, "ircot_answer_at": answer_at}
        runner, base_url = await _start_llm_server(state)
        try:
            async with aiohttp.ClientSession() as session:
                journal = RequestJournal(session, tmp_path / "requests" / "ircot")
                backend = FixedBackend(view, orders=[[0, 1, 2, 3, 4], [5, 2, 3, 4, 0]])
                result = await run_ircot_cell(
                    backend=backend,
                    question=QUESTION,
                    journal=journal,
                    llm_settings={
                        "base_url": base_url,
                        "model": "fake-agent",
                        "api": api,
                        "reasoning_effort": "default",
                        "api_key": "secret",
                    },
                    hp=hp,
                    return_k=5,
                    rank_k=3,
                )
                assert result["search_calls"] == len(backend.queries) == expected_searches
                assert result["final"]["answer"] == ("Paris" if answer_at else "")
                input_tokens, output_tokens = (21, 6) if api == "responses" else (20, 5)
                assert journal.summary("ircot")["input_tokens"] == input_tokens * expected_searches
                assert journal.summary("ircot")["output_tokens"] == output_tokens * expected_searches
                if expected_searches >= 2:
                    assert backend.queries[1].startswith("Doc 0 mentions")
                    assert backend.queries[1] in state["ircot_prompts"][1]
                    assert "Wikipedia Title: Doc 5" in state["ircot_prompts"][1]
                    assert len(result["ranked_docs"]) == 6
                if answer_at is None:
                    assert "search budget is exhausted" in state["ircot_prompts"][-1]
                    assert result["final"]["stop_reason"] == "search_budget_exhausted"
                conversation = json.loads((journal.directory / "conversation.json").read_text())
                assert conversation == {"rounds": result["rounds"], "final": result["final"]}
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def reader_settings(base_url):
    return {
        "base_url": base_url,
        "model": "fake-reader",
        "api_key": "secret",
        "temperature": 0.0,
        "max_tokens": 128,
        "max_evidence_tokens": 512,
        "top_k": 10,
        "retries": 1,
        "enable_thinking": False,
        "answer_marker": "Answer:",
    }


# --------------------------------------------------------------------------- workers


def test_jsonline_worker_protocol(tmp_path):
    script = tmp_path / "stub_worker.py"
    script.write_text(
        "import json,sys\n"
        "print(json.dumps({'event':'ready','n':1}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    request=json.loads(line)\n"
        "    if request.get('event')=='shutdown': break\n"
        "    print(json.dumps({'id':request['id'],'ok':True,'passages':[{'doc_id':0,'score':1.0}]}), flush=True)\n",
        encoding="utf-8",
    )

    async def scenario():
        worker = JsonLineWorker([sys.executable, str(script)], cwd=tmp_path, name="stub")
        ready = await worker.start()
        assert ready["event"] == "ready"
        response = await worker.request({"query": "a", "k": 3})
        assert response["passages"][0]["doc_id"] == 0
        await worker.close()

    asyncio.run(scenario())


# ----------------------------------------------------------------------------- report


def _summary(agent="agentic", method="bm25"):
    return {
        "dataset": "musique",
        "agent": agent,
        "method": method,
        "preset": "paper",
        "return_k": 20,
        "rank_k": 10,
        "question_count": 2,
        "failures": 0,
        "metrics": {
            "R@1": 0.5,
            "R@2": 0.6567,
            "R@5": 0.8697,
            "R@10": 0.9138,
            "AE@10": 0.79,
            "EM": 0.55,
            "F1": 0.6547,
            "Hit@10": 1.0,
            "nDCG@10": 0.8,
        },
        "timing": {"wall_seconds": 10.0, "mean_question_seconds": 64.71, "median_question_seconds": 60.0, "p90_question_seconds": 90.0},
        "calls": {"total": 4, "mean_per_question": 2.0},
        "usage": {
            "tool": {"requests": 3, "input_tokens": 100, "output_tokens": 0},
            "llm": {"requests": 4, "input_tokens": 200, "output_tokens": 20},
            "reader": {"requests": 2, "input_tokens": 50, "output_tokens": 5},
        },
        "cost": {
            "tool_usd": 7.73,
            "llm_agent_usd": 0.5,
            "llm_reader_usd": 0.1,
            "llm_usd": 0.6,
            "total_usd": 8.33,
            "build_usd": 0.0,
        },
        "build": {"method": method, "seconds": 2.36, "cost_usd": 0.0, "usage": {}},
        "config": {"llm": {"model": "agent"}, "reader": {"model": "reader"}},
    }


def test_report_matches_target_columns(tmp_path):
    bge = _summary(method="bge")
    bge["build"]["usage"] = {"input_tokens": 999}
    graph = _summary(method="graphrag")
    graph["build"]["usage"] = {"chat_input_tokens": 800, "chat_output_tokens": 80, "embed_tokens": 999}
    linear = _summary(method="linearrag")
    linear["build"]["usage"] = {"chat_input_tokens": 300, "chat_output_tokens": 30}
    sag2 = _summary(agent="ircot", method="sag2")
    sag2["failures"] = 1
    summaries = [_summary(), bge, graph, linear, sag2]
    paths = write_report(tmp_path, summaries)
    with (tmp_path / "table.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == MAIN_COLUMNS  # 单数据集/单档位时不插额外列
        rows = {row["检索方法"]: row for row in reader}
    assert rows["BM25"]["组"] == "Agentic"
    assert rows["SAG2"]["组"] == "IRCoT"
    assert rows["SAG2"]["index total time"] == "2.36"
    assert rows["SAG2"]["ave query time"] == "64.71"
    assert rows["SAG2"]["平均每题调用次数"] == "2.0"
    for method, (prompt, completion) in {
        "BM25": ("0", "0"), "BGE": ("0", "0"), "GraphRAG": ("800", "80"),
        "linearRAG": ("300", "30"), "SAG2": ("0", "0"),
    }.items():
        row = rows[method]
        assert row["index prompt token"] == prompt
        assert row["index complement token"] == completion
        assert row["query prompt token"] == "250"  # agent 200 + reader 50
        assert row["query complement token"] == "25"  # agent 20 + reader 5
        assert row["jev prompt token"] == ("100" if method == "SAG2" else "0")
        assert row["jev cost($)"] == ("" if method == "SAG2" else "0")
    assert rows["SAG2"]["失败题数"] == "1"
    with zipfile.ZipFile(paths["xlsx"]) as archive:
        sheet = archive.read("xl/worksheets/sheet1.xml").decode()
        details = archive.read("xl/worksheets/sheet2.xml").decode()
    assert "Agentic" in sheet and "IRCoT" in sheet
    assert '<mergeCell ref="I1:K1"/>' in sheet
    assert "建库时间 s" in details
    assert "档位" in details
    assert "R@1" in details


def test_report_blanks_query_tokens_when_a_service_does_not_report(tmp_path):
    """A missing usage number blanks the column instead of under-counting silently."""
    summary = _summary()
    summary["usage"]["reader"] = {
        "requests": 2,
        "input_tokens": 0,
        "output_tokens": 5,
        "unreported_input_requests": 2,
    }
    write_report(tmp_path, [summary])
    with (tmp_path / "table.csv").open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["query prompt token"] == ""
    assert row["query complement token"] == "25"

    summary["usage"]["reader"] = {"requests": 2, "input_tokens": 50, "unreported_output_requests": 2}
    write_report(tmp_path, [summary])
    with (tmp_path / "table.csv").open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["query prompt token"] == "250"
    assert row["query complement token"] == ""


def test_ledger_prefers_provider_cost_then_price_table():
    prices = {"m": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}
    ledger = Ledger(prices)
    ledger.add("tool", {"requests": 1, "input_tokens": 1_000_000, "output_tokens": 0, "provider_cost_usd": 0.25})
    ledger.add("llm", {"requests": 1, "input_tokens": 1_000_000, "output_tokens": 0, "provider_cost_usd": None})
    services = ledger.finalize()
    assert services["tool"]["cost_usd"] == 0.25
    assert services["tool"]["cost_source"] == "provider"
    assert services["llm"]["cost_usd"] is None  # no model recorded for the price lookup


def test_hyperparameters_are_flat_and_aligned():
    hp = load()
    flat = flatten(hp.raw)
    assert flat["agent.max_tool_calls"] == 3
    assert flat["retrieval.candidate_k"] == 100
    assert flat["chunking.policy"] == "one-passage"
    assert hp.effective_k_list(5) == [1, 2, 5]


def test_cell_dir_omits_preset_level(tmp_path):
    from types import SimpleNamespace

    from agentic_sensitivity.runner import ExperimentRunner

    cells = [
        {
            "dataset": "musique",
            "agent": "agentic",
            "method": "bm25",
            "preset": "paper",
            "return_k": 20,
            "rank_k": 10,
        }
    ]
    runner = ExperimentRunner(
        load(),
        cells,
        dataset_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        output_root=tmp_path / "out",
        concurrency=1,
        limit=None,
        offset=0,
    )
    runner.view = SimpleNamespace(name="musique")
    assert runner._cell_dir(cells[0]) == (
        tmp_path / "out" / "musique" / "agentic" / "bm25" / "k20-rank10"
    )


def test_runner_resume_does_not_repeat_questions(tmp_path, monkeypatch):
    from agentic_sensitivity.runner import ExperimentRunner

    dataset_dir = make_dataset(tmp_path / "data")

    async def scenario():
        state = {"agent_calls": 0, "ircot_calls": 0}
        server, base_url = await _start_llm_server(state)
        try:
            monkeypatch.setenv("LLM_BASE_URL", base_url)
            monkeypatch.setenv("LLM_MODEL", "fake-agent")
            monkeypatch.setenv("LLM_API", "chat")
            monkeypatch.setenv("LLM_API_KEY", "secret")
            monkeypatch.setenv("ANSWER_LLM_BASE_URL", base_url)
            monkeypatch.setenv("ANSWER_LLM_MODEL", "fake-reader")
            monkeypatch.setenv("ANSWER_LLM_API_KEY", "secret")
            hp = load()
            cells = [
                {
                    "dataset": "hotpotqa",
                    "agent": "agentic",
                    "method": "bm25",
                    "preset": "smoke",
                    "return_k": 5,
                    "rank_k": 3,
                }
            ]
            runner = ExperimentRunner(
                hp,
                cells,
                dataset_dir=dataset_dir,
                cache_dir=tmp_path / "cache",
                output_root=tmp_path / "out",
                concurrency=1,
                limit=1,
                offset=0,
                index_workers=1,
            )
            first = await runner.run(["hotpotqa"])
            details = (
                tmp_path / "out" / first["cells"][0]["artifacts"]["details"]
            )
            row = json.loads(details.read_text(encoding="utf-8"))
            assert row["reader_answer"] == "Paris"
            assert (details.parent / row["request_dir"] / "conversation.json").is_file()
            calls_before_resume = state["agent_calls"]
            second = await runner.run(["hotpotqa"])
            assert len(details.read_text(encoding="utf-8").splitlines()) == 1
            assert second["cells"][0]["metrics"] == first["cells"][0]["metrics"]
            assert second["cells"][0]["question_count"] == 1
            assert state["agent_calls"] == calls_before_resume
            assert second["cells"][0]["build"]["seconds"] == first["cells"][0]["build"]["seconds"]

            state["empty_reader_answer"] = True
            failed_runner = ExperimentRunner(
                hp,
                [{**cells[0], "preset": "smoke-failed-reader"}],
                dataset_dir=dataset_dir,
                cache_dir=tmp_path / "cache",
                output_root=tmp_path / "out-failed",
                concurrency=1,
                limit=1,
                offset=0,
                index_workers=1,
            )
            rerun = await failed_runner.run(["hotpotqa"])
            failed = rerun["cells"][0]
            failed_details = tmp_path / "out-failed" / failed["artifacts"]["details"]
            assert failed_details != details
            failed_row = json.loads(failed_details.read_text(encoding="utf-8"))
            assert failed_row["failure_stage"] == "reader"
            assert failed_row["reader_raw"] == "Insufficient evidence."
            assert failed["failures"] == 1
            assert failed["metrics"]["EM"] == failed["metrics"]["F1"] == 0.0
            assert failed["metrics"]["R@10"] == row["metrics"]["R@10"]
            assert failed["calls"]["total"] == failed_row["search_calls"] > 0
            assert failed["usage"]["llm"]["input_tokens"] == 20 * failed["usage"]["llm"]["requests"]
            assert failed["usage"]["llm"]["output_tokens"] == 5 * failed["usage"]["llm"]["requests"]
            # The reader retries the unparseable answer (retries + 1 attempts).
            assert failed["usage"]["reader"]["input_tokens"] == 20 * (
                int(hp.section("reader")["retries"]) + 1
            )
            assert failed_row["reader_attempts"] == int(hp.section("reader")["retries"]) + 1
            assert failed["usage"]["jev"]["input_tokens"] == 0
        finally:
            await server.cleanup()

    asyncio.run(scenario())


def test_runner_rerun_failed_replaces_error_rows(tmp_path, monkeypatch):
    from agentic_sensitivity.runner import ExperimentRunner

    dataset_dir = make_dataset(tmp_path / "data")

    async def scenario():
        state = {"agent_calls": 0, "ircot_calls": 0, "empty_reader_answer": True}
        server, base_url = await _start_llm_server(state)
        try:
            monkeypatch.setenv("LLM_BASE_URL", base_url)
            monkeypatch.setenv("LLM_MODEL", "fake-agent")
            monkeypatch.setenv("LLM_API", "chat")
            monkeypatch.setenv("LLM_API_KEY", "secret")
            monkeypatch.setenv("ANSWER_LLM_BASE_URL", base_url)
            monkeypatch.setenv("ANSWER_LLM_MODEL", "fake-reader")
            monkeypatch.setenv("ANSWER_LLM_API_KEY", "secret")
            hp = load()
            cells = [
                {
                    "dataset": "hotpotqa",
                    "agent": "agentic",
                    "method": "bm25",
                    "preset": "smoke",
                    "return_k": 5,
                    "rank_k": 3,
                }
            ]
            output = tmp_path / "out"

            def make_runner(**kwargs):
                return ExperimentRunner(
                    hp,
                    cells,
                    dataset_dir=dataset_dir,
                    cache_dir=tmp_path / "cache",
                    output_root=output,
                    concurrency=1,
                    limit=1,
                    offset=0,
                    index_workers=1,
                    **kwargs,
                )

            first = await make_runner().run(["hotpotqa"])
            details = output / first["cells"][0]["artifacts"]["details"]
            rows = [
                json.loads(line)
                for line in details.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(rows) == 1 and rows[0]["error"]
            assert first["cells"][0]["failures"] == 1
            assert first["cells"][0]["metrics"]["EM"] == 0.0
            # The fake agent ends with {"answer": ""}: substantive, not a format
            # failure, so it is reported rather than re-run.
            empty = first["cells"][0]["empty_answers"]
            assert empty["count"] == 1
            assert empty["questions"] == [
                {
                    "question_index": 0,
                    "dataset_sample_id": rows[0]["dataset_sample_id"],
                    "question": rows[0]["question"],
                }
            ]
            agent_calls, reader_calls = state["agent_calls"], state["reader_calls"]

            state["empty_reader_answer"] = False
            second = await make_runner(rerun_failed=True).run(["hotpotqa"])
            rows = [
                json.loads(line)
                for line in details.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(rows) == 2
            assert rows[-1]["error"] is None
            assert rows[-1]["reader_answer"] == "Paris"
            assert rows[-1]["reader_attempts"] == 1
            assert second["cells"][0]["failures"] == 0
            assert second["cells"][0]["metrics"]["EM"] == 1.0
            assert second["cells"][0]["question_count"] == 1
            # Only the reader cache is quarantined for a reader failure: the
            # agent replays from disk while the reader is genuinely re-queried.
            assert state["agent_calls"] == agent_calls
            assert state["reader_calls"] > reader_calls
            request_dir = details.parent / rows[-1]["request_dir"]
            assert any(path.name.startswith("reader.failed-") for path in request_dir.iterdir())
        finally:
            await server.cleanup()

    asyncio.run(scenario())


def test_collect_summary_rebuilds_aggregate_from_cell_metrics(tmp_path):
    from agentic_sensitivity.collect_summary import collect, collect_cells

    def cell(agent, method, r10, empty=0):
        return {
            "dataset": "musique",
            "agent": agent,
            "method": method,
            "preset": "rank10",
            "return_k": 20,
            "rank_k": 10,
            "status": "completed",
            "question_count": 2,
            "failures": 0,
            "agent_failures": 0,
            "empty_answers": {"count": empty, "questions": []},
            "metrics": {"R@10": r10, "EM": 0.5, "F1": 0.6},
            "timing": {"wall_seconds": 10.0, "mean_question_seconds": 5.0},
            "calls": {"total": 4, "mean_per_question": 2.0},
            "usage": {},
            "artifacts": {"details": f"{agent}/{method}/details.jsonl"},
            "cost": {},
            "build": {"seconds": 1.0},
            "config": {},
        }

    for agent, method, r10 in (("agentic", "bge", 0.80), ("ircot", "bge", 0.61)):
        path = tmp_path / "musique" / agent / method / "k20-rank10" / "metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(cell(agent, method, r10, empty=3 if agent == "agentic" else 0)),
            encoding="utf-8",
        )
    # A cell directory without metrics.json is unfinished and must not be collected.
    (tmp_path / "musique" / "agentic" / "graphrag" / "k20-rank10").mkdir(parents=True)

    assert len(collect_cells(tmp_path)) == 2
    result = collect(tmp_path, load())
    assert {(c["agent"], c["method"]) for c in result["cells"]} == {
        ("agentic", "bge"),
        ("ircot", "bge"),
    }
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["cells"]) == 2
    rows = list(csv.DictReader((tmp_path / "table.csv").open(encoding="utf-8-sig")))
    assert [(row["组"], row["检索方法"]) for row in rows] == [("Agentic", "BGE"), ("IRCoT", "BGE")]
    # Empty answers are recorded in summary.json, not as a table column or a failure.
    assert "空答案题数" not in rows[0]
    assert [c["empty_answers"]["count"] for c in summary["cells"]] == [3, 0]
    assert float(rows[0]["R@10"]) == 80.0
    assert (tmp_path / "table.xlsx").is_file()


def test_collect_summary_recomputes_empty_answers_and_agent_failures(tmp_path):
    from agentic_sensitivity.collect_summary import collect

    cell_dir = tmp_path / "musique" / "agentic" / "bm25" / "k20-rank10"
    cell_dir.mkdir(parents=True)
    cell = {
        "dataset": "musique",
        "agent": "agentic",
        "method": "bm25",
        "preset": "rank10",
        "return_k": 20,
        "rank_k": 10,
        "status": "completed",
        "question_count": 2,
        "failures": 0,
        # Written under the old definition (empty answers counted as agent
        # failures); the collector recomputes it from the raw rows.
        "agent_failures": 2,
        "metrics": {"R@10": 0.5},
        "timing": {},
        "calls": {},
        "usage": {},
        "artifacts": {},
        "cost": {},
        "build": {},
        "config": {},
    }
    (cell_dir / "metrics.json").write_text(json.dumps(cell), encoding="utf-8")
    rows = [
        {"question_index": 0, "dataset_sample_id": "a", "question": "Q a", "agent_answer": ""},
        {
            "question_index": 1,
            "dataset_sample_id": "b",
            "question": "Q b",
            "agent_answer": "Paris",
            "agent_final": {"fallback_rationale": "the answer contained no JSON object with ranked_ids"},
        },
        # The newest row for a sample wins, exactly as the runner resumes cells.
        {"question_index": 0, "dataset_sample_id": "a", "question": "Q a", "agent_answer": "Paris"},
        {"question_index": 2, "dataset_sample_id": "c", "question": "Q c", "agent_answer": "  "},
    ]
    (cell_dir / "details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    result = collect(tmp_path, load())

    assert result["cells"][0]["empty_answers"] == {
        "count": 1,
        "questions": [{"question_index": 2, "dataset_sample_id": "c", "question": "Q c"}],
    }
    # Only the fallback row is an agent failure; the empty answers are not.
    assert result["cells"][0]["agent_failures"] == 1
    table = list(csv.DictReader((tmp_path / "table.csv").open(encoding="utf-8-sig")))
    assert "空答案题数" not in table[0]


