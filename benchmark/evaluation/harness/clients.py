"""OpenAI-compatible chat client with classification, retries and accounting.

One call = one completion, exactly like the main experiment.  Every failure is
mapped onto the retry taxonomy, every success reports token usage into the
active :class:`StageStatistics`, and ``chat_template_kwargs`` is sent when the
endpoint is a local vLLM/Qwen server so thinking can be switched off.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import requests

from .retry import (
    ProtocolError,
    RetryPolicy,
    classify_http_status,
    classify_requests_error,
    retryable,
)

try:  # tiktoken is only needed for the fallback estimate
    import tiktoken
except ImportError:  # pragma: no cover - the venv always ships it
    tiktoken = None


_ENCODING = None
_ENCODING_LOCK = threading.Lock()


def estimate_tokens(text: str) -> int:
    """Cheap fallback when a server omits usage; o200k is close enough for Qwen."""
    global _ENCODING
    if tiktoken is None:
        return max(1, len(text) // 4)
    with _ENCODING_LOCK:
        if _ENCODING is None:
            _ENCODING = tiktoken.get_encoding("o200k_base")
    return len(_ENCODING.encode(text or ""))


def messages_text(messages: Sequence[dict]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return "\n".join(parts)


@dataclass
class ChatReply:
    text: str
    finish_reason: str
    usage: dict[str, int]
    latency_s: float
    model: str = ""
    raw: dict | None = field(default=None, repr=False)

    @property
    def empty(self) -> bool:
        return not self.text.strip()


class ChatClient:
    """Thread-safe: one requests session per thread, shared configuration."""

    def __init__(self, settings: dict, *, name: str = "llm", stats: Any = None) -> None:
        self.name = name
        self.stats = stats
        self.base_url = str(settings["base_url"]).rstrip("/")
        if not self.base_url.endswith("/v1") and "/v1/" not in self.base_url:
            # Accept both http://host:port and http://host:port/v1.
            pass
        self.endpoint = self.base_url + "/chat/completions"
        self.model = settings["model"]
        self.api_key = settings.get("api_key") or ""
        self.temperature = float(settings.get("temperature", 0))
        self.max_tokens = int(settings.get("max_tokens", 512))
        self.timeout = float(settings.get("timeout_s", 300))
        self.enable_thinking = settings.get("enable_thinking")
        self.extra_body = dict(settings.get("extra_body") or {})
        self.extra_headers = dict(settings.get("extra_headers") or {})
        self.retry_policy = RetryPolicy(
            attempts=int(settings.get("retries", 4)),
            base_delay=float(settings.get("base_delay", 0.5)),
            max_delay=float(settings.get("max_delay", 20.0)),
        )
        self._local = threading.local()

    # -- plumbing -------------------------------------------------------------
    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)
        return headers

    def build_payload(
        self,
        messages: Sequence[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict | None = None,
        stop: Sequence[str] | None = None,
        enable_thinking: bool | None = None,
        extra_body: dict | None = None,
    ) -> dict:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature if temperature is None else float(temperature),
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
        }
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        if thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        if response_format is not None:
            payload["response_format"] = response_format
        if stop:
            payload["stop"] = list(stop)
        payload.update(self.extra_body)
        if extra_body:
            payload.update(extra_body)
        return payload

    # -- the call -------------------------------------------------------------
    @retryable("self", label="llm.chat")
    def chat(
        self,
        messages: Sequence[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict | None = None,
        stop: Sequence[str] | None = None,
        enable_thinking: bool | None = None,
        extra_body: dict | None = None,
    ) -> ChatReply:
        payload = self.build_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            stop=stop,
            enable_thinking=enable_thinking,
            extra_body=extra_body,
        )
        started = time.perf_counter()
        try:
            response = self._session().post(
                self.endpoint,
                json=payload,
                headers=self._headers(),
                timeout=self.timeout,
            )
        except requests.RequestException as error:
            if self.stats is not None:
                self.stats.count("llm.failures")
            raise classify_requests_error(error) from error

        if response.status_code != 200:
            if self.stats is not None:
                self.stats.count("llm.failures")
                self.stats.error(f"http_{response.status_code}", response.text[:300], client=self.name)
            raise classify_http_status(response.status_code, response.text)

        try:
            body = response.json()
        except ValueError as error:
            if self.stats is not None:
                self.stats.count("llm.failures")
            raise ProtocolError(f"non-JSON completion body: {response.text[:200]}") from error

        choices = body.get("choices") or []
        if not choices:
            if self.stats is not None:
                self.stats.count("llm.failures")
            raise ProtocolError(f"completion without choices: {json.dumps(body)[:300]}")
        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        if isinstance(text, list):  # some servers return content parts
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        finish_reason = str(choice.get("finish_reason") or "")

        usage = body.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        estimated = False
        if input_tokens <= 0:
            input_tokens = estimate_tokens(messages_text(messages))
            estimated = True
        if output_tokens <= 0:
            output_tokens = estimate_tokens(text)
            estimated = True

        latency = time.perf_counter() - started
        if self.stats is not None:
            self.stats.count("llm.calls")
            self.stats.tokens(input_tokens, output_tokens, prefix="llm")
            self.stats.timing("llm.latency", latency)
            if estimated:
                self.stats.count("llm.usage_estimated")

        return ChatReply(
            text=text,
            finish_reason=finish_reason,
            usage={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated": int(estimated),
            },
            latency_s=latency,
            model=self.model,
            raw=body,
        )

    # -- conveniences ---------------------------------------------------------
    def complete(self, prompt: str, *, system: str | None = None, **kwargs: Any) -> ChatReply:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        return self.chat(messages, **kwargs)

    def json_chat(self, messages: Sequence[dict], **kwargs: Any) -> dict:
        """Ask for JSON and parse it; a bad shape raises ParseError (retryable)."""
        reply = self.chat(messages, response_format={"type": "json_object"}, **kwargs)
        return parse_json_reply(reply.text)


def parse_json_reply(text: str) -> dict:
    from .retry import ParseError

    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ParseError(f"model did not return JSON: {text[:200]!r}") from error
    if not isinstance(value, dict):
        raise ParseError(f"expected a JSON object, got {type(value).__name__}")
    return value
