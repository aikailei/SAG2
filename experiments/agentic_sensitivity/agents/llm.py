"""Text generation through the project's request journal."""

from __future__ import annotations

import time
from typing import Any

from model_api import RequestJournal, token_usage


class ChatLLM:
    """One completion per call; replay and retries come from `RequestJournal`."""

    def __init__(
        self,
        journal: RequestJournal,
        *,
        base_url: str,
        model: str,
        api_key: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        enable_thinking: bool | None = None,
        timeout: float = 300.0,
        service: str = "reader",
        api: str = "chat",
    ) -> None:
        self.journal = journal
        self.api = api
        self.endpoint = base_url.rstrip("/") + (
            "/responses" if api == "responses" else "/chat/completions"
        )
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.service = service
        # vLLM/Qwen 的思考开关；OpenAI 官方端点不认这个字段。
        self.enable_thinking = (
            None if "api.openai.com" in base_url else enable_thinking
        )
        self.timeout = timeout

    def _payload(self, messages: list[dict], **overrides: Any) -> dict:
        max_tokens = overrides.get("max_tokens", self.max_tokens)
        if self.api == "responses":
            return {
                "model": self.model,
                "input": messages,
                "max_output_tokens": max_tokens,
                "store": False,
            }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": overrides.get("temperature", self.temperature),
            "max_tokens": max_tokens,
        }
        thinking = overrides.get("enable_thinking", self.enable_thinking)
        if thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        if overrides.get("stop"):
            payload["stop"] = overrides["stop"]
        return payload

    async def complete(self, messages: list[dict], **overrides: Any) -> dict:
        started = time.perf_counter()
        payload = self._payload(messages, **overrides)
        response = await self.journal.post(self.service, self.endpoint, self.api_key, payload)
        if self.api == "responses":
            text = "".join(
                part["text"]
                for item in response.get("output", [])
                if item.get("type") == "message"
                for part in item.get("content", [])
                if part.get("type") == "output_text"
            )
            finish_reason = "stop" if response.get("status") == "completed" else "length"
        else:
            choice = (response.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            finish_reason = choice.get("finish_reason")
        usage = token_usage(response)
        provider_cost = (response.get("usage") or {}).get("cost")
        return {
            "text": text,
            "finish_reason": finish_reason,
            "usage": {
                "requests": 1,
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "provider_cost_usd": provider_cost,
            },
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
        }
