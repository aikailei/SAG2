"""Configuration: one YAML file, environment variables expanded from .env.

Every value that names a model endpoint is written as ``${VAR}`` so the same
file works for any deployment, and a literal value in the YAML simply overrides
the environment (that is the "extra field overrides .env" rule).  Secrets are
never printed: :meth:`Config.fingerprint` drops them and :func:`describe`
redacts any key that looks like a credential.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

import yaml
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "baselines" / "configs" / "pipeline.yaml"

_SECRET_NAMES = frozenset(
    {"api_key", "apikey", "secret", "password", "token", "access_token"}
)
class ConfigError(RuntimeError):
    """Raised when a configuration key is missing or malformed."""


# --------------------------------------------------------------------------- env


def load_env(env_file: Path | None) -> dict[str, str]:
    """Process environment wins over the .env file; empty values count as unset."""
    values: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        for key, value in dotenv_values(env_file).items():
            if value is not None:
                values[key] = value
    values.update(os.environ)
    return {key: value for key, value in values.items() if value != ""}


def _expand(value: Any, env: Mapping[str, str], where: str) -> Any:
    if isinstance(value, str):
        return _expand_string(value, env, where)
    if isinstance(value, dict):
        return {key: _expand(item, env, f"{where}.{key}") for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item, env, f"{where}[{index}]") for index, item in enumerate(value)]
    return value


def _expand_string(text: str, env: Mapping[str, str], where: str) -> str:
    """Substitute ``${NAME}`` / ``${NAME:-default}``, defaults may nest.

    ``${ANSWER_LLM_BASE_URL:-${LLM_BASE_URL}}`` is the common case: the reader
    falls back to the internal model when no dedicated answer model is
    configured.  A plain regex cannot parse that (the default contains braces),
    so the closing brace is found by counting.
    """
    pieces: list[str] = []
    index = 0
    length = len(text)
    while True:
        start = text.find("${", index)
        if start < 0:
            pieces.append(text[index:])
            return "".join(pieces)
        pieces.append(text[index:start])
        depth = 0
        cursor = start
        while cursor < length:
            if text.startswith("${", cursor):
                depth += 1
                cursor += 2
                continue
            if text[cursor] == "}":
                depth -= 1
                if depth == 0:
                    break
            cursor += 1
        if cursor >= length:
            raise ConfigError(f"{where}: unterminated ${{ in {text!r}")
        name, has_default, default = text[start + 2:cursor].partition(":-")
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ConfigError(f"{where}: bad variable reference ${{{name}}}")
        if env.get(name):
            pieces.append(env[name])
        elif has_default:
            pieces.append(_expand_string(default, env, where))
        else:
            raise ConfigError(f"{where}: environment variable {name} is not set")
        index = cursor + 1


def _strip_secrets(value: Any, key: str = "") -> Any:
    normalized = key.lower().replace("-", "_")
    if (normalized in _SECRET_NAMES or normalized == "authorization"
            or normalized.endswith(("_api_key", "_token", "_secret", "_password"))):
        return "<redacted>"
    if isinstance(value, dict):
        return {k: _strip_secrets(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_secrets(item) for item in value]
    return value


# ------------------------------------------------------------------------- config


class Config:
    """Dotted access over the parsed YAML with project-relative path helpers."""

    def __init__(self, data: dict, *, env: Mapping[str, str], source: Path) -> None:
        self.data = data
        self.env = dict(env)
        self.source = source

    # -- plain access ---------------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        missing = object()
        value = self.get(dotted, missing)
        if value is missing:
            raise ConfigError(f"missing configuration key: {dotted}")
        return value

    def section(self, dotted: str) -> dict:
        value = self.get(dotted, {})
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ConfigError(f"{dotted} must be a mapping, got {type(value).__name__}")
        return value

    # -- paths ----------------------------------------------------------------
    def path(self, value: str | Path, *, base: Path = PROJECT_ROOT, resolve: bool = True) -> Path:
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        combined = base / path
        # ``resolve`` follows symlinks, which is wrong for interpreters: a
        # virtualenv's ``bin/python`` is a link to the base interpreter, and
        # resolving it makes the subprocess lose the virtualenv.
        return combined.resolve() if resolve else Path(os.path.normpath(combined))

    def output_dir(self) -> Path:
        path = self.path(self.get("run.output_dir", "output/main_table_baselines"))
        path.mkdir(parents=True, exist_ok=True)
        return path

    # -- identity -------------------------------------------------------------
    def fingerprint(self, *dotted_keys: str) -> str:
        """Stable hash of selected keys, secrets removed, for cache invalidation."""
        payload = {key: self.get(key) for key in dotted_keys}
        blob = json.dumps(_strip_secrets(payload), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def describe(self) -> dict:
        """The config as it can be logged: every credential replaced."""
        return _strip_secrets(self.data)


def load_config(path: str | Path | None = None) -> Config:
    source = Path(path).resolve() if path else DEFAULT_CONFIG
    raw = _read_yaml(source, seen=set())
    env_file_value = raw.get("env_file")
    env_file = None
    if env_file_value:
        env_file = Path(env_file_value)
        if not env_file.is_absolute():
            env_file = PROJECT_ROOT / env_file
    env = load_env(env_file)
    data = _expand(raw, env, "config")
    data["_meta"] = {"source": str(source), "env_file": str(env_file) if env_file else None}
    return Config(data, env=env, source=source)


def _read_yaml(path: Path, *, seen: set[Path]) -> dict:
    """Read one YAML file, merging any ``extends:`` chain underneath it.

    ``configs/pipeline.yaml`` is the single control file.  To run an
    experiment, copy it, edit the copy (dataset, baselines, output directory),
    and pass the copy to :class:`~harness.experiment.Experiment`.  A copy may also
    ``extends`` the shared file and state only what differs::

        extends: pipeline.yaml
        run:
          datasets: [musique]
          output_dir: output/main_table_baselines/musique

    Mappings merge key by key (the child wins), everything else is replaced.
    """
    if path in seen:
        chain = " -> ".join(str(item) for item in [*seen, path])
        raise ConfigError(f"cyclic extends: {chain}")
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    parent_path = Path(parent)
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    base = _read_yaml(parent_path.resolve(), seen=seen | {path})
    return _deep_merge(base, raw)


def _deep_merge(base: dict, extra: dict) -> dict:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# ------------------------------------------------------------------------ models


def llm_settings(config: Config, section: str = "llm") -> dict:
    """Resolve one chat-model section into a flat, validated mapping."""
    block = config.section(section)
    merged = {
        "base_url": block.get("base_url"),
        "model": block.get("model"),
        "api_key": block.get("api_key", ""),
        "temperature": float(block.get("temperature", 0)),
        "max_tokens": int(block.get("max_tokens", 512)),
        "timeout_s": float(block.get("timeout_s", 300)),
        "retries": int(block.get("retries", 6)),
        "base_delay": float(block.get("base_delay", 0.5)),
        "max_delay": float(block.get("max_delay", 20.0)),
        "json_mode": bool(block.get("json_mode", False)),
        "enable_thinking": block.get("enable_thinking"),
        "extra_body": dict(block.get("extra_body") or {}),
        "extra_headers": dict(block.get("extra_headers") or {}),
    }
    for key in ("base_url", "model"):
        if not merged[key]:
            raise ConfigError(f"{section}.{key} is empty")
    return merged


def embedding_settings(config: Config, section: str = "embedding") -> dict:
    block = config.section(section)
    merged = {
        "base_url": block.get("base_url"),
        "model": block.get("model"),
        "api_key": block.get("api_key", ""),
        "timeout_s": float(block.get("timeout_s", 120)),
        "retries": int(block.get("retries", 6)),
        "batch_size": int(block.get("batch_size", 32)),
        "dims": block.get("dims"),
    }
    for key in ("base_url", "model"):
        if not merged[key]:
            raise ConfigError(f"{section}.{key} is empty")
    return merged
