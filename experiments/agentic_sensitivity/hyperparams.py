"""Load and validate the aligned hyperparameters and the experiment cells.

`config/hyperparams.json` is the single source of truth for every knob that must
match across methods. Edit this file (or pass `--hyperparams`), and every run follows.

Endpoint credentials and model names come from the repository-root `.env` (`LLM_*`, `JEV_*`,
`ANSWER_LLM_*`, `EMBEDDING_*`). The JSON only carries defaults for the reader endpoint.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
SAG2_ROOT = PACKAGE_DIR.parents[1]
DEFAULT_CONFIG = PACKAGE_DIR / "config" / "hyperparams.json"
DEFAULT_CELLS = PACKAGE_DIR / "config" / "cells.json"


class Hyperparameters:
    def __init__(self, raw: dict[str, Any], source: Path):
        self.raw = raw
        self.source = source
        self._validate()

    def _validate(self) -> None:
        for key in (
            "retrieval",
            "agent",
            "ircot",
            "reader",
            "evaluation",
            "runtime",
            "backends",
        ):
            if key not in self.raw:
                raise ValueError(f"{self.source}: missing section {key!r}")
        agent = self.raw["agent"]
        if not 1 <= int(agent["max_tool_calls"]) <= 3:
            raise ValueError("agent.max_tool_calls must be between 1 and 3")
        if not 1 <= int(self.raw["ircot"]["max_rounds"]) <= 3:
            raise ValueError("ircot.max_rounds must be between 1 and 3")
        if self.raw["ircot"].get("ranking", "rrf") not in ("rrf", "earliest_first"):
            raise ValueError("ircot.ranking must be rrf or earliest_first")
        if not 1 <= int(agent["rank_k"]) <= int(agent["return_k"]):
            raise ValueError("agent.rank_k must be between 1 and agent.return_k")
        if int(agent["return_k"]) > int(self.raw["retrieval"]["candidate_k"]):
            raise ValueError("agent.return_k cannot exceed retrieval.candidate_k")
        evaluation = self.raw["evaluation"]
        if not evaluation["k_list"] or min(evaluation["k_list"]) <= 0:
            raise ValueError("evaluation.k_list must be positive")
        if "max_hops" in self.raw["retrieval"] and not 0 <= int(
            self.raw["retrieval"]["max_hops"]
        ) <= 4:
            raise ValueError("retrieval.max_hops must be 0-4")

    # --------------------------------------------------------------- accessors
    def section(self, name: str) -> dict[str, Any]:
        return self.raw[name]

    @property
    def k_list(self) -> list[int]:
        return list(self.raw["evaluation"]["k_list"])

    @property
    def all_evidence_k(self) -> int:
        return int(self.raw["evaluation"]["all_evidence_k"])

    def effective_k_list(self, rank_k: int) -> list[int]:
        """R@k is only meaningful up to the number of ranked passages."""
        return [k for k in self.k_list if k <= rank_k]

    # ------------------------------------------------------------ flattened view
    def flatten(self) -> dict[str, str | int | float | bool]:
        return flatten(self.raw)


def flatten(value: Any, prefix: str = "") -> dict[str, str | int | float | bool]:
    flat: dict[str, str | int | float | bool] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        flat[prefix] = ",".join(str(item) for item in value)
    elif value is None or isinstance(value, (str, int, float, bool)):
        flat[prefix] = "" if value is None else value
    else:
        flat[prefix] = str(value)
    return flat


def load(path: Path | str | None = None, *, env_file: Path | str | None = None) -> Hyperparameters:
    source = Path(path) if path else DEFAULT_CONFIG
    load_dotenv(Path(env_file) if env_file else SAG2_ROOT / ".env")
    return Hyperparameters(json.loads(source.read_text(encoding="utf-8")), source)


def load_cells(path: Path | str | None = None) -> dict[str, Any]:
    source = Path(path) if path else DEFAULT_CELLS
    cells = json.loads(source.read_text(encoding="utf-8"))
    presets = cells.get("presets") or {}
    defaults = cells.get("default_presets") or list(presets)
    missing = [name for name in defaults if name not in presets]
    if missing:
        raise ValueError(f"{source}: unknown presets {missing}")
    return cells


# ------------------------------------------------------------------ endpoints


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_number(name: str, default: Any) -> Any:
    value = _env(name)
    if value is None:
        return default
    return float(value) if isinstance(default, float) else int(value)


def _env_flag(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def llm_settings(hp: Hyperparameters) -> dict[str, Any]:
    agent = hp.section("agent")
    return {
        "base_url": _env("LLM_BASE_URL", "http://localhost:8000/v1"),
        "model": _env("LLM_MODEL", "Qwen3.6-35B-A3B-FP8"),
        "api": _env("LLM_API", agent.get("api", "responses")),
        "reasoning_effort": _env("LLM_REASONING_EFFORT", agent.get("reasoning_effort", "high")),
        "api_key": _env("LLM_API_KEY") or _env("OPENAI_API_KEY") or "",
    }


def jev_settings(hp: Hyperparameters) -> dict[str, Any]:
    retrieval = hp.section("retrieval")
    return {
        "base_url": _env("JEV_BASE_URL", "https://openrouter.ai/api/alpha/decisions"),
        "model": _env("JEV_MODEL", retrieval.get("jev_model")),
        "api_key": _env("OPENROUTER_API_KEY") or _env("JEV_API_KEY") or "",
        "question_type": retrieval.get("jev_question_type", "noul"),
        "timeout_s": _env_number("JEV_TIMEOUT", retrieval.get("jev_timeout_s", 300)),
    }


def reader_settings(hp: Hyperparameters) -> dict[str, Any]:
    reader = hp.section("reader")
    return {
        "base_url": _env("ANSWER_LLM_BASE_URL", reader["base_url"]),
        "model": _env("ANSWER_LLM_MODEL", reader["model"]),
        "api_key": _env("ANSWER_LLM_API_KEY") or _env("LLM_API_KEY") or "",
        "temperature": _env_number("ANSWER_LLM_TEMPERATURE", float(reader["temperature"])),
        "max_tokens": _env_number("ANSWER_LLM_MAX_TOKENS", int(reader["max_tokens"])),
        "max_evidence_tokens": int(reader["max_evidence_tokens"]),
        "top_k": int(reader["top_k"]),
        "retries": int(reader["retries"]),
        "enable_thinking": _env_flag("ANSWER_LLM_ENABLE_THINKING", bool(reader["enable_thinking"])),
        "answer_marker": reader.get("answer_marker", "Answer:"),
    }


def embedding_settings(hp: Hyperparameters | None = None) -> dict[str, Any]:
    return {
        "base_url": _env("EMBEDDING_BASE_URL"),
        "model": _env("EMBEDDING_MODEL_NAME"),
        "api_key": _env("EMBEDDING_API_KEY"),
    }


def require_embedding(settings: dict[str, Any]) -> dict[str, Any]:
    missing = [name for name in ("base_url", "model") if not settings.get(name)]
    if missing:
        raise ValueError(
            "BGE/GraphRAG 需要 embedding 服务：请在仓库根 .env 里设置 "
            "EMBEDDING_BASE_URL / EMBEDDING_MODEL_NAME / EMBEDDING_API_KEY"
        )
    return settings


# --------------------------------------------------------------- backend paths


def backend_paths(hp: Hyperparameters) -> dict[str, dict[str, Any]]:
    """Resolve every adapter path (`baselines/adapters/...`) relative to the repository root."""
    backends = hp.section("backends")
    resolved: dict[str, dict[str, Any]] = {}
    for name in ("graphrag", "linearrag"):
        config = dict(backends.get(name) or {})
        root = config.get("project_root")
        if root:
            root = _env(f"{name.upper()}_ROOT", root)
        if root:
            config["project_root"] = str((SAG2_ROOT / root).resolve())
            python = config.get("python_env")
            default_python = Path(config["project_root"]) / ".venv" / "bin" / "python"
            config["python"] = _env(python, str(default_python)) if python else str(default_python)
        for key in ("workspace", "working_dir", "chunks"):
            if config.get(key):
                config[key] = str((SAG2_ROOT / config[key]).resolve())
        resolved[name] = config
    return resolved


def cell_list(
    hp: Hyperparameters,
    cells: dict[str, Any],
    presets: list[str] | None = None,
    methods: list[str] | None = None,
    agents: list[str] | None = None,
) -> list[dict[str, Any]]:
    names = presets or list(cells.get("default_presets") or (cells.get("presets") or {}))
    available = cells.get("presets") or {}
    result = []
    for preset in names:
        if preset not in available:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(available)}")
        spec = available[preset]
        for method in methods or cells.get("methods") or ["sag2"]:
            for agent in agents or cells.get("agents") or ["agentic"]:
                result.append(
                    {
                        "preset": preset,
                        "method": method,
                        "agent": agent,
                        "return_k": int(spec["return_k"]),
                        "rank_k": int(spec["rank_k"]),
                        "rank_k_effective": min(int(spec["rank_k"]), int(spec["return_k"])),
                    }
                )
    return result
