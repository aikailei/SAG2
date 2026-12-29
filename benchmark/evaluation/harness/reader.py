"""The one reader used by every baseline, so EM/F1 stays comparable.

Prompt, evidence budget and answer extraction mirror
``scripts/agentic_sensitivity/reader.py``: HippoRAG2-style ``Wikipedia Title:``
paragraphs, no few-shot, the answer is the text after the last ``Answer:``,
4,096 o200k evidence tokens and the top-k distinct passages.

The only deviation is configurable ``top_k``: NarrativeQA has no source labels
and is scored from the top-5 evidence, as requested.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

import tiktoken

from .clients import ChatClient

READER_SYSTEM_PROMPT = (
    "You are an advanced reading comprehension assistant. Read the provided Wikipedia "
    "passages and answer the question at the end. Think briefly, then output your final "
    'answer on a new line prefixed with "Answer: ".'
)

_ENCODING = None
_ENCODING_LOCK = threading.Lock()


def _encoding():
    global _ENCODING
    with _ENCODING_LOCK:
        if _ENCODING is None:
            _ENCODING = tiktoken.get_encoding("o200k_base")
    return _ENCODING


@dataclass
class AnswerResult:
    prediction: str
    raw: str
    finish_reason: str
    attempts: int
    problem: str | None
    evidence_count: int
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def format_failed(self) -> bool:
        return self.problem == "missing_answer"


class Reader:
    def __init__(self, settings: dict, stats: Any = None) -> None:
        self.settings = settings
        self.top_k = int(settings.get("top_k", 10))
        self.max_evidence_tokens = int(settings.get("max_evidence_tokens", 4096))
        self.answer_marker = str(settings.get("answer_marker", "Answer:"))
        self.retries = int(settings.get("retries", 6))
        self.llm = ChatClient(settings, name="reader", stats=stats)

    # -- prompt ---------------------------------------------------------------
    def _truncate(self, text: str, max_tokens: int) -> str:
        encoding = _encoding()
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if len(encoding.encode(text[:middle])) <= max_tokens:
                low = middle
            else:
                high = middle - 1
        return text[:low]

    def fit_evidence(self, documents: Sequence[str]) -> str:
        encoding = _encoding()
        parts: list[str] = []
        used = 0
        for document in documents:
            block = f"Wikipedia Title: {document}\n\n"
            tokens = len(encoding.encode(block))
            if used + tokens <= self.max_evidence_tokens:
                parts.append(block)
                used += tokens
                continue
            remaining = self.max_evidence_tokens - used
            if remaining > 32:
                parts.append(self._truncate(block, remaining))
            break
        return "".join(parts)

    def build_messages(self, question: str, documents: Sequence[str]) -> list[dict]:
        evidence = self.fit_evidence(documents)
        return [
            {"role": "system", "content": READER_SYSTEM_PROMPT},
            {"role": "user", "content": f"{evidence}Question: {question}\nThought: "},
        ]

    # -- answer ---------------------------------------------------------------
    def extract_answer(self, text: str) -> str | None:
        """None when the model ignored the output contract, "" when it complied emptily."""
        marker = self.answer_marker
        position = (text or "").lower().rfind(marker.lower())
        if position < 0:
            return None
        answer = text[position + len(marker):].strip()
        return answer.splitlines()[0].strip() if answer else ""

    @staticmethod
    def _correction(problem: str) -> str:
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

    def answer(self, question: str, documents: Sequence[str]) -> AnswerResult:
        started = time.perf_counter()
        texts = list(dict.fromkeys(text for text in documents if text and text.strip()))
        selected = texts[: self.top_k]
        messages = self.build_messages(question, selected)

        input_tokens = 0
        output_tokens = 0
        last_reply = None
        problem: str | None = None
        answer: str | None = None

        for attempt in range(1, self.retries + 1):
            if last_reply is not None:
                if last_reply.finish_reason not in ("length", "content_filter"):
                    messages.append({"role": "assistant", "content": last_reply.text})
                messages.append({"role": "user", "content": self._correction(problem or "")})

            reply = self.llm.chat(messages)
            last_reply = reply
            input_tokens += reply.usage.get("input_tokens", 0)
            output_tokens += reply.usage.get("output_tokens", 0)

            extracted = self.extract_answer(reply.text)
            if extracted is not None and reply.finish_reason not in ("length", "content_filter"):
                answer = extracted
                problem = None
                break
            if extracted is None:
                problem = "missing_answer"
            else:
                problem = f"finish_reason={reply.finish_reason}"
            # A missing answer is worth correcting; a truncated one too.
            if attempt >= self.retries:
                break

        if answer is None and last_reply is not None:
            # Exhausted: keep whatever contract violation we ended on.
            extracted = self.extract_answer(last_reply.text)
            answer = extracted if extracted is not None else ""
            if problem is None:
                problem = "missing_answer"

        seconds = time.perf_counter() - started
        return AnswerResult(
            prediction=answer or "",
            raw=last_reply.text if last_reply else "",
            finish_reason=last_reply.finish_reason if last_reply else "",
            attempts=min(self.retries, 1 if last_reply else 0) if last_reply else 0,
            problem=problem,
            evidence_count=len(selected),
            seconds=seconds,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
