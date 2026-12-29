"""IRCoT: interleaved retrieval and chain-of-thought.

Retrieve for the question, then let the model answer or produce a reasoning
sentence to use as the next query. Stop after an answer or at the search cap.

The evidence prompt interleaves the rounds so the model sees later results.
The unified reader scores the final evidence ranking for every agent.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from model_api import write_json

from .llm import ChatLLM

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_examples(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def render_paragraphs(passages: list[dict], limit: int) -> str:
    parts = []
    for passage in passages[:limit]:
        title = passage.get("title", "")
        content = passage.get("content") or passage.get("text") or passage.get("full_doc", "")
        parts.append(f"Wikipedia Title: {title}\n{content}")
    return "\n\n".join(parts)


def render_example(example: dict) -> str:
    return (
        f"{render_paragraphs(example['paragraphs'], len(example['paragraphs']))}\n"
        f"Question: {example['question']}\n"
        f"Thought: {example['thought']}"
    )


def build_messages(
    config: dict,
    examples: dict,
    question: str,
    passages: list[dict],
    thoughts: list[str],
    searches_remaining: int,
) -> list[dict]:
    blocks = [render_example(example) for example in examples.get("examples", [])]
    evidence = render_paragraphs(passages, int(config["paragraphs_in_prompt"]))
    if evidence:
        blocks.append(evidence)
    if searches_remaining:
        blocks.append(
            f"Up to {searches_remaining} more searches are available. Answer now if the evidence "
            "is sufficient. Otherwise, give a new inference that can guide the next search."
        )
    else:
        blocks.append(
            'The search budget is exhausted. Give the supported final answer using "so the answer '
            'is <answer>." or say "Insufficient evidence."'
        )
    reasoning = [f"Thought: {thought}" for thought in thoughts]
    blocks.append("\n".join([f"Question: {question}", *reasoning, "Thought:"]))
    return [
        {"role": "system", "content": examples.get("system", "")},
        {"role": "user", "content": "\n\n".join(blocks)},
    ]


def first_sentence(text: str) -> str:
    text = (text or "").strip()
    if text.lower().startswith("thought:"):
        text = text[len("thought:") :].strip()
    return text.splitlines()[0].strip() if text else ""


def extract_answer(thought: str) -> str | None:
    marker = "answer is"
    position = thought.lower().rfind(marker)
    if position < 0:
        return None
    # The official IRCoT demonstrations end with "So the answer is: X." — accept
    # both that form and the older "so the answer is X." one.
    answer = thought[position + len(marker) :].strip().lstrip(":").strip().rstrip(".").strip()
    return answer or None


def interleave_evidence(retrievals: list[list[dict]]) -> list[dict]:
    evidence = {}
    for group in zip_longest(*reversed(retrievals)):
        for candidate in group:
            if candidate is not None:
                evidence.setdefault(candidate["document_id"], candidate)
    return list(evidence.values())


def rank_evidence(evidence: dict[int, dict], retrievals: list[list[dict]], ranking: str) -> list[dict]:
    if ranking == "earliest_first":
        return list(evidence.values())
    scores = Counter()
    for candidates in retrievals:
        for rank, candidate in enumerate(candidates, start=1):
            scores[candidate["document_id"]] += 1 / (60 + rank)
    return sorted(evidence.values(), key=lambda candidate: -scores[candidate["document_id"]])


async def run_ircot_cell(
    *,
    backend,
    question: str,
    journal,
    llm_settings: dict,
    hp,
    return_k: int,
    rank_k: int,
) -> dict:
    config = hp.section("ircot")
    fewshot = Path(config["fewshot"])
    examples = load_examples(fewshot if fewshot.is_absolute() else PROMPTS_DIR.parent / fewshot)
    llm = ChatLLM(
        journal,
        base_url=llm_settings["base_url"],
        model=llm_settings["model"],
        api_key=llm_settings["api_key"],
        temperature=0.0,
        max_tokens=int(config.get("max_new_tokens", 256)),
        enable_thinking=False,
        service="ircot",
        api=llm_settings["api"],
    )
    started = time.perf_counter()
    evidence: dict[int, dict] = {}
    retrievals: list[list[dict]] = []
    rounds: list[dict] = []
    conversation_path = journal.directory / "conversation.json"
    max_rounds = int(config["max_rounds"])
    query = question
    stop_answer: str | None = None
    stop_reason = "search_budget_exhausted"

    for round_index in range(max_rounds):
        step = {"round": round_index + 1, "query": query}
        try:
            outcome = await backend.search(
                query,
                return_k,
                context={"original_question": question, "round": round_index + 1, "mode": "ircot"},
            )
        except Exception as error:
            step["error"] = f"{type(error).__name__}: {error}"
            write_json(conversation_path, {"rounds": [*rounds, step]})
            raise
        retrievals.append(outcome.candidates)
        new_candidates = [
            candidate
            for candidate in outcome.candidates
            if candidate["document_id"] not in evidence
        ]
        for candidate in new_candidates:
            evidence[candidate["document_id"]] = candidate
        messages = build_messages(
            config,
            examples,
            question,
            interleave_evidence(retrievals),
            [step["thought"] for step in rounds],
            max_rounds - round_index - 1,
        )
        step.update(
            retrieved_ids=[candidate["id"] for candidate in outcome.candidates],
            new_ids=[candidate["id"] for candidate in new_candidates],
            retrieval_trace=outcome.trace,
            retrieval_ms=outcome.elapsed_ms,
        )
        rounds.append(step)
        write_json(conversation_path, {"rounds": rounds})
        reply = await llm.complete(
            messages,
            stop=["\n"],
            max_tokens=int(config.get("max_new_tokens", 256)),
        )
        thought = first_sentence(reply["text"])
        answer = extract_answer(thought)
        step.update(
            thought=thought,
            answer=answer,
            response=reply["text"],
            finish_reason=reply["finish_reason"],
            llm_usage=reply["usage"],
            llm_ms=reply["elapsed_ms"],
        )
        if answer:
            stop_answer = answer
            stop_reason = "answered"
            break
        if not thought:
            stop_reason = "empty_thought"
            break
        if thought.lower().rstrip(".") == "insufficient evidence":
            stop_reason = "insufficient_evidence"
            break
        query = thought
        write_json(conversation_path, {"rounds": rounds})

    final = {
        "answer": stop_answer or "",
        "thought": rounds[-1]["thought"] if rounds else "",
        "stop_reason": stop_reason,
    }
    write_json(conversation_path, {"rounds": rounds, "final": final})
    candidates = rank_evidence(evidence, retrievals, config.get("ranking", "rrf"))
    return {
        "algorithm": f"IRCoT + {backend.display_name}",
        "candidates": candidates,
        "ranked_docs": list(dict.fromkeys(candidate["full_doc"] for candidate in candidates)),
        "search_calls": len(rounds),
        "rounds": rounds,
        "final": final,
        "usage": backend.usage_summary(),
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "rank_k": rank_k,
    }
