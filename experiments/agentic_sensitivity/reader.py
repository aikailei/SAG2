"""The one reader used by every method, so EM/F1 is comparable across cells.

Prompt, evidence budget and answer extraction follow the alignment sheet:
HippoRAG2-style prompt with `Wikipedia Title:` paragraphs, no few-shot, answer
taken after the last `Answer:`, 4,096 o200k evidence tokens, top 10 distinct
passages, temperature 0.
"""

from __future__ import annotations

import time
from typing import Any

import tiktoken

from .agents.llm import ChatLLM
from .retry import retry_until

READER_SYSTEM_PROMPT = (
    "You are an advanced reading comprehension assistant. Read the provided Wikipedia "
    "passages and answer the question at the end. Think briefly, then output your final "
    'answer on a new line prefixed with "Answer: ".'
)


def _document_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("full_doc") or f"{item.get('title', '')}\n{item.get('content', '')}"
    raise TypeError(f"unsupported document type: {type(item)!r}")


class Reader:
    def __init__(self, journal, settings: dict[str, Any], service: str = "reader") -> None:
        self.journal = journal
        self.settings = settings
        self.encoding = tiktoken.get_encoding("o200k_base")
        self.llm = ChatLLM(
            journal,
            base_url=settings["base_url"],
            model=settings["model"],
            api_key=settings["api_key"],
            temperature=float(settings["temperature"]),
            max_tokens=int(settings["max_tokens"]),
            enable_thinking=bool(settings["enable_thinking"]),
            service=service,
        )

    # ------------------------------------------------------------------ prompt
    def _truncate(self, text: str, max_tokens: int) -> str:
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if len(self.encoding.encode(text[:middle])) <= max_tokens:
                low = middle
            else:
                high = middle - 1
        return text[:low]

    def _fit_evidence(self, documents: list[str]) -> str:
        budget = int(self.settings["max_evidence_tokens"])
        parts: list[str] = []
        used = 0
        for document in documents:
            block = f"Wikipedia Title: {document}\n\n"
            tokens = len(self.encoding.encode(block))
            if used + tokens <= budget:
                parts.append(block)
                used += tokens
                continue
            remaining = budget - used
            if remaining > 32:
                parts.append(self._truncate(block, remaining))
            break
        return "".join(parts)

    def build_messages(self, question: str, documents: list[str]) -> list[dict]:
        evidence = self._fit_evidence(documents)
        return [
            {"role": "system", "content": READER_SYSTEM_PROMPT},
            {"role": "user", "content": f"{evidence}Question: {question}\nThought: "},
        ]

    # ------------------------------------------------------------------- answer
    def extract_answer(self, text: str) -> str:
        marker = str(self.settings.get("answer_marker", "Answer:"))
        position = text.lower().rfind(marker.lower())
        if position < 0:
            return ""
        answer = text[position + len(marker) :].strip()
        return answer.splitlines()[0].strip() if answer else ""

    async def answer(self, question: str, documents: list[Any]) -> dict:
        started = time.perf_counter()
        texts = list(dict.fromkeys(_document_text(item) for item in documents))
        texts = [text for text in texts if text.strip()]
        selected = texts[: int(self.settings["top_k"])]
        messages = self.build_messages(question, selected)
        usage: dict[str, Any] = {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "provider_cost_usd": 0.0,
        }

        def failure(result: dict) -> str | None:
            if not result["answer"].strip():
                return "missing_answer"
            if result["finish_reason"] in ("length", "content_filter"):
                return f"finish_reason={result['finish_reason']}"
            return None

        def correction(problem: str) -> str:
            if problem.startswith("finish_reason="):
                return (
                    "Your previous response was cut off before the final answer. "
                    "Do not repeat the passages. Answer in one short sentence of reasoning, "
                    'then put the final answer on a new line prefixed with "Answer: " and '
                    "nothing after it."
                )
            return (
                'Your previous response did not contain a line starting with "Answer: ". '
                'Reply with the final answer on a new line prefixed with "Answer: ".'
            )

        async def attempt(index: int, previous: dict | None, problem: str | None) -> dict:
            if previous is not None:
                # Same payload -> RequestJournal replay -> same bad response, so
                # the retry carries a corrective follow-up.
                if previous["finish_reason"] not in ("length", "content_filter"):
                    messages.append({"role": "assistant", "content": previous["raw"]})
                messages.append({"role": "user", "content": correction(problem or "")})
            reply = await self.llm.complete(
                messages,
                temperature=float(self.settings["temperature"]),
                max_tokens=int(self.settings["max_tokens"]),
            )
            for key in ("requests", "input_tokens", "output_tokens"):
                usage[key] += reply["usage"].get(key) or 0
            cost = reply["usage"].get("provider_cost_usd")
            usage["provider_cost_usd"] = (
                usage["provider_cost_usd"] + cost
                if usage["provider_cost_usd"] is not None and cost is not None
                else None
            )
            return {
                "answer": self.extract_answer(reply["text"]),
                "raw": reply["text"],
                "finish_reason": reply["finish_reason"],
                "evidence_count": len(selected),
                "usage": dict(usage),
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
            }

        result, problem, attempts = await retry_until(
            attempt,
            retries=int(self.settings["retries"]),
            failure=failure,
        )
        result["attempts"] = attempts
        result["retry_problem"] = problem
        return result
