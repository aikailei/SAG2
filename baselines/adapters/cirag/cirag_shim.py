#!/usr/bin/env python3
"""Make the CIRAG checkout importable without its missing first-party files.

The published repository does not run as checked in:

* ``src/cirag/llm/openai_gpt.py`` (and five more modules) are absent — only
  stale 3.10 bytecode remains — yet ``information_extraction/openie_openai.py``
  imports ``CacheOpenAI`` from it at module import time;
* ``prompt/prompt_template_manager.py`` hardcodes the package name
  ``src.hipporag.prompts.templates`` when it loads a template, a leftover from
  the fork it grew out of;
* the template modules use relative imports (``from .ner import ...``,
  ``from ...utils.llm_utils import ...``) that only resolve when the package
  name matches that hardcoded prefix;
* ``prompt/filter_default_prompt_copy.py`` is missing, taking
  ``rerank_genedata_sllm`` with it.

Only the prompt assets and the pure helpers are needed here, so this module
registers the package layout the loader expects, supplies an empty
``CacheOpenAI`` placeholder and stops there.  Everything algorithmic lives in
``cirag_worker`` and the two call the repository's prompts and parsers, never
its model wrappers.

Import cost is a few milliseconds: no torch, no igraph, no pandas.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

__all__ = ["install", "load_filter_prompt"]

_STATE: dict = {}


def _namespace(name: str, path: Path) -> types.ModuleType:
    """Register ``name`` as a namespace package rooted at ``path``.

    ``__init__.py`` files in these directories import optional dependencies
    (igraph, vllm, ...) that are not installed, so the directories are exposed
    as bare namespaces instead of being executed.
    """
    module = sys.modules.get(name)
    if module is not None:
        return module
    module = types.ModuleType(name)
    module.__path__ = [str(path)]  # type: ignore[attr-defined]
    module.__package__ = name
    if "." in name:
        parent, _, child = name.rpartition(".")
        setattr(sys.modules[parent], child, module)
    sys.modules[name] = module
    return module


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install(repo: str | Path) -> dict:
    """Import the repository's prompts and helpers; return them as a dict.

    Calling this twice with the same checkout is free.  The returned mapping
    holds exactly the pieces the worker needs:

    ``PromptTemplateManager``
        the repository's own loader, with the ``ner`` and ``triple_extraction``
        templates it ships;
    ``filter_prompt``
        the DSPy signature and the two hand-written demonstrations from
        ``prompt/prompts/filter.json``, used by the recognition-memory step;
    ``compute_mdhash_id`` / ``text_processing`` / ``min_max_normalize`` /
    ``filter_invalid_triples`` / ``fix_broken_generated_json``
        the helpers that define chunk keys and fact text in CIRAG.
    """
    repo = Path(repo).resolve()
    if _STATE.get("repo") == repo:
        return _STATE

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    src = repo / "src"
    cirag = src / "cirag"

    _namespace("src", src)
    _namespace("src.cirag", cirag)
    prompt = _namespace("src.cirag.prompt", cirag / "prompt")
    llm = _namespace("src.cirag.llm", cirag / "llm")
    # The template loader looks for ``src.hipporag.prompts.templates.<name>``.
    # Binding ``src.hipporag`` to ``src/cirag`` also makes the templates'
    # ``from ...utils.llm_utils import ...`` resolve to ``src/cirag/utils``.
    _namespace("src.hipporag", cirag)
    _namespace("src.hipporag.prompts", cirag / "prompt")

    # The real template manager, loaded by path so its ``__init__.py`` (which
    # pulls in the same absent modules) never runs.
    manager = _load_module(
        "src.cirag.prompt.prompt_template_manager",
        cirag / "prompt" / "prompt_template_manager.py",
    )
    prompt.PromptTemplateManager = manager.PromptTemplateManager

    # ``openie_openai`` only needs the name to exist at import time; the worker
    # never hands it a cache-backed client.
    stub = types.ModuleType("src.cirag.llm.openai_gpt")

    class CacheOpenAI:  # noqa: D401 - placeholder, never instantiated
        """Stands in for the missing cache-backed client."""

    stub.CacheOpenAI = CacheOpenAI
    sys.modules[stub.__name__] = stub
    llm.openai_gpt = stub

    from src.cirag.utils.llm_utils import (  # noqa: E402 - path set above
        filter_invalid_triples,
        fix_broken_generated_json,
    )
    from src.cirag.utils.misc_utils import (  # noqa: E402
        compute_mdhash_id,
        min_max_normalize,
        text_processing,
    )

    _STATE.update(
        {
            "repo": repo,
            "PromptTemplateManager": manager.PromptTemplateManager,
            "filter_prompt": load_filter_prompt(cirag / "prompt" / "prompts" / "filter.json"),
            "compute_mdhash_id": compute_mdhash_id,
            "text_processing": text_processing,
            "min_max_normalize": min_max_normalize,
            "filter_invalid_triples": filter_invalid_triples,
            "fix_broken_generated_json": fix_broken_generated_json,
        }
    )
    return _STATE


def load_filter_prompt(path: str | Path) -> dict:
    """Read the recognition-memory signature and its demonstrations.

    ``filter.json`` is a saved DSPy program: a ``system`` instruction and one
    two-turn demonstration.  The repository's own loader drops the
    demonstration (and the recovered loader crashes rebuilding it), so the
    turns are reconstructed here the way the template strings describe them.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    program = data.get("prog") or data
    # A saved demonstration is a list of turns; older exports store one dict.
    turns: list[dict] = []
    for entry in program.get("demos") or []:
        items = entry if isinstance(entry, list) else [entry]
        for turn in items:
            if not isinstance(turn, dict):
                continue
            turns.append(
                {
                    "query": str(turn.get("query") or ""),
                    "fact_before_filter": str(turn.get("fact_before_filter") or ""),
                    "thought": str(turn.get("thought") or ""),
                    "fact_after_filter": str(turn.get("fact_after_filter") or ""),
                }
            )
    return {"system": str(program.get("system") or ""), "turns": turns}
