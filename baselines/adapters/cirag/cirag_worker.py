#!/usr/bin/env python3
"""CIRAG worker: OpenIE build, then recognition-memory retrieval.

Reproduced from the checkout
----------------------------
Build
    every corpus passage goes through the repository's own NER and triple
    extraction prompts (``prompt/templates/ner.py`` and ``triple_extraction.py``),
    the triples are normalised with ``text_processing`` exactly as
    ``CIRAG.index`` normalises them, and passages and facts are embedded under
    the repository's keys — ``chunk-<md5(title\\ntext)>`` and
    ``fact-<md5(str(tuple))>`` — with the same text.

Retrieve
    dense passage ranking; fact scores against the query; keep the facts whose
    source passage sits inside the dense top-10 (the repository's recognition
    memory); cap at 30; one call to the DSPy filter prompt shipped in
    ``prompt/prompts/filter.json``; map the surviving facts back to their
    passages; fill the tail from the dense ranking.

Not reproduced
--------------
``CIRAG.retrieve_copy_ab_FT`` cannot run: it dereferences ``self.rerank_filter``
(never assigned), calls ``rerank`` with the wrong signature, writes a fixed
file into the working directory, and its graph branch calls ``run_ppr``, which
is not defined anywhere in the checkout.  The graph and PPR are therefore
skipped — the fact-to-passage map carries the same information for this ranking
— and the whole thing is re-expressed against the two HTTP endpoints.

The retrieved unit is the passage, not the sentence strings the repository
emits from its last loop, because the benchmark scores a ranking of corpus
documents.

Failure policy
--------------
Model calls are retried in-process.  A passage whose OpenIE keeps failing is
left out of this build, written to ``openie_failed.jsonl`` and retried on the
next build; if failures exceed a tenth of the work, the build raises so the
parent backs off and retries later (finished passages stay checkpointed).  A
retrieval whose rerank call keeps failing raises, so the parent records the
question as failed and its rerun entry point can replay it.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import gc
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime import (  # noqa: E402 - sibling module, path set above
    FatalWorkerFailure,
    UsageMeter,
    WorkerFailure,
    log,
    serve,
)

import cirag_shim  # noqa: E402

DEFAULT_LLM_TIMEOUT = 600.0
EMBED_BATCH = 64

FILTER_QUERY = "[[ ## query ## ]]\n{question}\n\n[[ ## fact_before_filter ## ]]\n{facts}"
FILTER_FACTS = "[[ ## fact_before_filter ## ]]\n{facts}"
FILTER_OUTPUT = "[[ ## thought ## ]]\n{thought}\n\n[[ ## fact_after_filter ## ]]\n{facts}"


# --------------------------------------------------------------------- HTTP


class Endpoint:
    """Minimal OpenAI-compatible client (chat + embeddings) on urllib."""

    def __init__(self, runtime: dict, meter: UsageMeter) -> None:
        self.llm = runtime.get("llm") or {}
        self.embedding = runtime.get("embedding") or {}
        self.meter = meter

    # -- transport ------------------------------------------------------------
    def _post(self, url: str, payload: dict, headers: dict, timeout: float) -> dict:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read()[:500].decode("utf-8", "replace")
            if error.code == 400 and url.endswith("/embeddings") and "truncate_prompt_tokens" not in payload:
                # vLLM reports the model's token limit. Ask its own tokenizer to
                # trim overlong inputs; shorter members of the batch stay intact.
                limit = re.search(r"maximum context length is ([0-9]+) tokens", detail)
                if limit:
                    return self._post(url, {**payload, "truncate_prompt_tokens": int(limit[1])},
                                      headers, timeout)
            kind = "timeout" if error.code in (408, 504) else "server"
            raise WorkerFailure(f"HTTP {error.code} from {url}: {detail}", kind=kind) from error
        except urllib.error.URLError as error:
            raise WorkerFailure(f"network error calling {url}: {error.reason}", kind="network") from error
        except TimeoutError as error:
            raise WorkerFailure(f"timeout calling {url}", kind="timeout") from error
        except json.JSONDecodeError as error:
            raise WorkerFailure(f"invalid JSON from {url}: {error}", kind="server") from error

    # -- chat -----------------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> tuple[str, dict]:
        base = str(self.llm.get("base_url") or "").rstrip("/")
        if not base:
            raise FatalWorkerFailure("llm.base_url is not configured")
        payload: dict[str, Any] = {
            "model": self.llm.get("model"),
            "messages": messages,
            "temperature": temperature,
            "max_tokens": int(max_tokens),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        for key, value in (self.llm.get("extra_body") or {}).items():
            payload.setdefault(key, value)
        headers = {"Content-Type": "application/json"}
        key = self.llm.get("api_key")
        if key:
            headers["Authorization"] = f"Bearer {key}"

        url = f"{base}/chat/completions"
        timeout = float(self.llm.get("timeout_s") or DEFAULT_LLM_TIMEOUT)
        data = self._post(url, payload, headers, timeout)
        choices = data.get("choices") or []
        if not choices:
            raise WorkerFailure(f"chat endpoint returned no choices: {str(data)[:300]}", kind="server")
        message = choices[0].get("message") or {}
        text = message.get("content") or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        self.meter.llm(prompt_tokens, completion_tokens)
        return str(text), {
            "finish_reason": choices[0].get("finish_reason"),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    # -- embeddings -----------------------------------------------------------
    def embed(self, texts: Sequence[str], *, batch_size: int = EMBED_BATCH) -> list[list[float]]:
        base = str(self.embedding.get("base_url") or "").rstrip("/")
        if not base:
            raise FatalWorkerFailure("embedding.base_url is not configured")
        url = f"{base}/embeddings"
        headers = {"Content-Type": "application/json"}
        key = self.embedding.get("api_key")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        timeout = float(self.embedding.get("timeout_s") or 180)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            data = self._post(
                url,
                {"model": self.embedding.get("model"), "input": batch},
                headers,
                timeout,
            )
            rows = data.get("data") or []
            if len(rows) != len(batch):
                raise WorkerFailure(
                    f"embedding endpoint returned {len(rows)} vectors for {len(batch)} inputs",
                    kind="server",
                )
            vectors.extend(row["embedding"] for row in rows)
            usage = data.get("usage") or {}
            self.meter.embed(len(batch), int(usage.get("prompt_tokens") or 0))
        return vectors


# ------------------------------------------------------------------ parsing


def json_object(text: str) -> dict | list | None:
    """Decode the first balanced JSON object/array found in ``text``."""
    for start, char in enumerate(text):
        if char not in "{[":
            continue
        opening, closing = ("{", "}") if char == "{" else ("[", "]")
        depth = 0
        quoted = False
        escaped = False
        for index in range(start, len(text)):
            current = text[index]
            if quoted:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    quoted = False
                continue
            if current == '"':
                quoted = True
            elif current == opening:
                depth += 1
            elif current == closing:
                depth -= 1
                if depth:
                    continue
                block = text[start:index + 1]
                for loader in (json.loads, ast.literal_eval):
                    try:
                        return loader(block)
                    except (ValueError, SyntaxError):
                        continue
                break
    return None


def parse_entities(text: str) -> list[str]:
    """Read ``{"named_entities": [...]}``; raise ``ValueError`` if absent."""
    data = json_object(text)
    if isinstance(data, dict):
        items = data.get("named_entities")
    else:
        items = None
    if not isinstance(items, list):
        raise ValueError(f"no named_entities list in model output: {text[:200]!r}")
    entities: list[str] = []
    for item in items:
        value = str(item).strip()
        if value and value not in entities:
            entities.append(value)
    return entities


def parse_triples(text: str) -> list[list[str]]:
    """Read ``{"triples": [["s", "p", "o"], ...]}``; raise ``ValueError`` if absent."""
    data = json_object(text)
    if isinstance(data, dict):
        items = data.get("triples")
    elif isinstance(data, list):
        items = data
    else:
        items = None
    if not isinstance(items, list):
        raise ValueError(f"no triples list in model output: {text[:200]!r}")
    triples: list[list[str]] = []
    for item in items:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            triples.append([str(part) for part in item])
    return triples


def parse_filter(text: str) -> list[list[str]]:
    """Read the ``fact_after_filter`` field; ``[]`` when the model kept none."""
    marker = "[[ ## fact_after_filter ## ]]"
    block = ""
    if marker in text:
        block = text.split(marker, 1)[1]
        for stop in ("[[ ##", "[[##"):
            if stop in block:
                block = block.split(stop, 1)[0]
    data = None
    if block.strip():
        try:
            data = ast.literal_eval(block.strip())
        except (ValueError, SyntaxError):
            data = json_object(block)
    if data is None:
        data = json_object(text)
    if isinstance(data, dict):
        data = data.get("fact")
    elif isinstance(data, list) and data and not isinstance(data[0], (list, tuple)):
        data = None
    if not isinstance(data, list):
        return []
    facts: list[list[str]] = []
    for item in data:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            facts.append([str(part) for part in item])
    return facts


# ------------------------------------------------------------------- corpus


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(as_text(item) for item in value)
    return str(value)


def load_corpus_rows(path: str | Path) -> list[dict]:
    """Rows deduplicated exactly like ``harness.datasets.load_corpus``.

    ``Document.doc_id`` — the number a retrieved passage is reported by — is the
    position in this list, so the rule has to match the parent's byte for byte.
    """
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: corpus must be a JSON list")
    documents: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        title = as_text(row.get("title"))
        text = as_text(row.get("text"))
        full = f"{title.strip()}\n{text}"
        if full in seen:
            continue
        seen.add(full)
        documents.append({"title": title.strip(), "text": text, "content": full})
    return documents


def l2_normalize(matrix):
    import numpy as np

    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def read_jsonl(path: Path, key: str) -> dict:
    if not path.is_file():
        return {}
    records: dict = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[record[key]] = record
    return records


# ------------------------------------------------------------------ states


class Dataset:
    """Rows, cached artefacts and retrieval matrices for one dataset."""

    def __init__(self, payload: dict, cache_dir: Path, options: dict) -> None:
        self.spec = payload["spec"]
        self.options = options
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self.chunk_ids: list[str] = []
        self.chunk_rows: list[int] = []
        self.chunk_vectors = None
        self.fact_ids: list[str] = []
        self.fact_texts: list[str] = []
        self.fact_to_chunks: dict[str, list[str]] = {}
        self.fact_vectors = None
        self.chunk_index: dict[str, int] = {}

    @property
    def name(self) -> str:
        return self.spec["name"]

    @property
    def openie_path(self) -> Path:
        return self.cache_dir / "openie.jsonl"

    @property
    def openie_failed_path(self) -> Path:
        return self.cache_dir / "openie_failed.jsonl"

    @property
    def meta_path(self) -> Path:
        return self.cache_dir / "meta.json"

    def load_rows(self) -> list[dict]:
        if self.rows:
            return self.rows
        self.rows = load_corpus_rows(self.spec["corpus"])
        return self.rows

    def chunk_entries(self) -> list[dict]:
        return [
            {"id": chunk_id, "row": row}
            for chunk_id, row in zip(self.chunk_ids, self.chunk_rows)
        ]

    # -- artefacts ------------------------------------------------------------
    def save(self) -> None:
        import numpy as np

        np.save(self.cache_dir / "chunk_vectors.npy", self.chunk_vectors)
        (self.cache_dir / "chunks.json").write_text(
            json.dumps(self.chunk_entries(), ensure_ascii=False), encoding="utf-8"
        )
        np.save(self.cache_dir / "fact_vectors.npy", self.fact_vectors)
        (self.cache_dir / "facts.json").write_text(
            json.dumps(
                {
                    "ids": self.fact_ids,
                    "texts": self.fact_texts,
                    "to_chunks": self.fact_to_chunks,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def load(self) -> None:
        import numpy as np

        chunks_path = self.cache_dir / "chunks.json"
        facts_path = self.cache_dir / "facts.json"
        for path in (
            chunks_path,
            facts_path,
            self.cache_dir / "chunk_vectors.npy",
            self.cache_dir / "fact_vectors.npy",
        ):
            if not path.is_file():
                raise FatalWorkerFailure(
                    f"{self.name}: {path.name} is missing; run the build stage first"
                )
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunk_ids = [entry["id"] for entry in chunks]
        self.chunk_rows = [int(entry["row"]) for entry in chunks]
        self.chunk_index = {chunk_id: index for index, chunk_id in enumerate(self.chunk_ids)}
        self.chunk_vectors = np.load(self.cache_dir / "chunk_vectors.npy")
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
        self.fact_ids = list(facts["ids"])
        self.fact_texts = list(facts["texts"])
        self.fact_to_chunks = {key: list(value) for key, value in facts["to_chunks"].items()}
        self.fact_vectors = np.load(self.cache_dir / "fact_vectors.npy")
        if len(self.fact_ids) != int(self.fact_vectors.shape[0]):
            raise FatalWorkerFailure(
                f"{self.name}: fact ids ({len(self.fact_ids)}) and vectors "
                f"({self.fact_vectors.shape[0]}) disagree; rebuild"
            )
        if len(self.chunk_ids) != int(self.chunk_vectors.shape[0]):
            raise FatalWorkerFailure(
                f"{self.name}: chunk ids ({len(self.chunk_ids)}) and vectors "
                f"({self.chunk_vectors.shape[0]}) disagree; rebuild"
            )


# ------------------------------------------------------------------ worker


class Worker:
    def __init__(self, repo: Path, options: dict, runtime: dict) -> None:
        self.repo = repo
        self.options = options
        self.runtime = runtime
        self.meter = UsageMeter()
        self.endpoint = Endpoint(runtime, self.meter)
        self.datasets: dict[str, Dataset] = {}
        self._shim: dict | None = None
        self._prompts = None
        self._write_lock = threading.Lock()

    # -- repository -----------------------------------------------------------
    @property
    def shim(self) -> dict:
        if self._shim is None:
            self._shim = cirag_shim.install(self.repo)
        return self._shim

    @property
    def prompts(self):
        if self._prompts is None:
            self._prompts = self.shim["PromptTemplateManager"](
                role_mapping={"system": "system", "user": "user", "assistant": "assistant"}
            )
        return self._prompts

    def option(self, key: str, default):
        value = self.options.get(key)
        return default if value is None else value

    def dataset(self, payload: dict) -> Dataset:
        # ``build``/``open`` carry the full spec; ``retrieve`` only names the
        # dataset that ``open`` already registered.
        spec = payload.get("spec")
        name = str(spec["name"] if spec else payload.get("dataset") or "")
        if not name:
            raise FatalWorkerFailure("request did not name a dataset")
        if name not in self.datasets:
            if spec is None:
                raise FatalWorkerFailure(f"{name}: open() must run before retrieve()")
            self.datasets[name] = Dataset(
                payload,
                cache_dir=Path(payload["cache_dir"]),
                options=dict(payload.get("options") or self.options),
            )
        return self.datasets[name]

    # ---------------------------------------------------------------- build
    def build(self, payload: dict) -> dict:
        state = self.dataset(payload)
        rows = state.load_rows()
        started = time.perf_counter()
        counters = {
            "documents": len(rows),
            "cache_hits": 0,
            "cache_misses": 0,
            "openie.failed": 0,
        }
        notes: list[str] = []

        records, openie_stats = self.run_openie(state, rows)
        counters["cache_hits"] = openie_stats["reused"]
        counters["cache_misses"] = openie_stats["processed"]
        counters["openie.failed"] = openie_stats["failed"]
        if openie_stats["failed"]:
            notes.append(
                f"OpenIE 跳过 {openie_stats['failed']} 篇（已写入 openie_failed.jsonl，下次构建重试）"
            )
        if openie_stats["failed"] > max(5, 0.1 * max(1, openie_stats["attempted"])):
            raise WorkerFailure(
                f"{state.name}: OpenIE failed for {openie_stats['failed']} of "
                f"{openie_stats['attempted']} passages; the endpoint looks unhealthy",
                kind="server",
            )

        counts = self.collect_facts(state, records)
        counters["entities"] = counts["entities"]
        counters["triples"] = counts["triples"]
        counters["facts"] = len(state.fact_ids)
        notes.append(
            f"chunks={len(state.chunk_ids)}, facts={len(state.fact_ids)}, "
            f"entities={counts['entities']}"
        )

        self.embed_all(state)
        state.save()

        counters["build_seconds"] = round(time.perf_counter() - started, 2)
        artifacts = {}
        for path in sorted(state.cache_dir.rglob("*")):
            if path.is_file():
                artifacts[path.relative_to(state.cache_dir).as_posix()] = path.stat().st_size
        state.meta_path.write_text(
            json.dumps(
                {
                    "dataset": state.name,
                    "documents": len(rows),
                    "chunks": len(state.chunk_ids),
                    "facts": len(state.fact_ids),
                    "entities": counts["entities"],
                    "openie_failed": openie_stats["failed"],
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"counters": counters, "artifacts": artifacts, "notes": notes}

    # -- OpenIE ---------------------------------------------------------------
    def run_openie(self, state: Dataset, rows: list[dict]) -> tuple[dict[int, dict], dict]:
        """Extract entities and triples for every passage, resuming from disk."""
        done = read_jsonl(state.openie_path, "row")
        records: dict[int, dict] = {}
        for row, record in done.items():
            try:
                row = int(row)
            except (TypeError, ValueError):
                continue
            if 0 <= row < len(rows) and record.get("content_hash") == hash_of(rows[row]["content"]):
                records[row] = record

        todo = [row for row in range(len(rows)) if row not in records]
        stats = {
            "reused": len(records),
            "processed": 0,
            "attempted": len(todo),
            "failed": 0,
        }
        if not todo:
            return records, stats

        workers = int(self.option("openie_workers", 8))
        log(
            f"[cirag:{state.name}] OpenIE: {len(todo)} passages to extract "
            f"({len(records)} resumed), {workers} in flight"
        )
        last_report = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.openie_one, rows[row]["content"]): row for row in todo}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    record = future.result()
                except BaseException as error:  # noqa: BLE001 - one passage must not stop the build
                    stats["failed"] += 1
                    self.append_jsonl(
                        state.openie_failed_path,
                        {
                            "row": row,
                            "content_hash": hash_of(rows[row]["content"]),
                            "error": f"{type(error).__name__}: {error}",
                            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        },
                    )
                    continue
                stats["processed"] += 1
                record.update({"row": row, "content_hash": hash_of(rows[row]["content"])})
                records[row] = record
                self.append_jsonl(state.openie_path, record)

                now = time.perf_counter()
                if now - last_report >= 30 or stats["processed"] == len(todo):
                    last_report = now
                    log(
                        f"[cirag:{state.name}] OpenIE {stats['processed']}/{len(todo)} "
                        f"done, {stats['failed']} failed"
                    )
        return records, stats

    def openie_one(self, passage: str) -> dict:
        entities = self.extract_entities(passage)
        triples = self.extract_triples(passage, entities)
        return {"entities": entities, "triples": triples}

    def extract_entities(self, passage: str) -> list[str]:
        messages = self.prompts.render(name="ner", passage=passage)
        return self._ask(
            messages,
            parse_entities,
            what="NER",
            max_tokens=int(self.option("ner_max_tokens", 1024)),
        )

    def extract_triples(self, passage: str, entities: list[str]) -> list[list[str]]:
        messages = self.prompts.render(
            name="triple_extraction",
            passage=passage,
            named_entity_json=json.dumps({"named_entities": entities}),
        )
        raw = self._ask(
            messages,
            parse_triples,
            what="triple extraction",
            max_tokens=int(self.option("triple_max_tokens", 1024)),
        )
        return self.shim["filter_invalid_triples"](triples=raw)

    def _ask(self, messages: list[dict], parser, *, what: str, max_tokens: int):
        """One prompt, retried until ``parser`` accepts the answer."""
        attempts = int(self.option("retries", 4))
        delay = float(self.option("retry_base_delay", 2.0))
        ceiling = float(self.option("retry_max_delay", 30.0))
        json_mode = bool(self.option("openie_json_mode", False))
        problem: BaseException | None = None
        for attempt in range(1, attempts + 1):
            try:
                raw, meta = self.endpoint.chat(
                    messages, max_tokens=max_tokens, json_mode=json_mode
                )
                if meta.get("finish_reason") == "length":
                    raw = self.shim["fix_broken_generated_json"](raw)
                return parser(raw)
            except WorkerFailure as error:
                problem = error
            except (ValueError, TypeError, KeyError) as error:
                problem = WorkerFailure(f"{what}: unusable model output: {error}", kind="format")
            if attempt < attempts:
                time.sleep(min(ceiling, delay * (2 ** (attempt - 1))))
        assert problem is not None
        raise problem

    # -- facts ----------------------------------------------------------------
    def collect_facts(self, state: Dataset, records: dict[int, dict]) -> dict:
        """Assign chunk ids, fold triples into facts, build the fact index."""
        md5 = self.shim["compute_mdhash_id"]
        process = self.shim["text_processing"]

        state.chunk_ids = []
        state.chunk_rows = []
        fact_ids: list[str] = []
        fact_texts: list[str] = []
        fact_index: dict[str, int] = {}
        fact_to_chunks: dict[str, list[str]] = {}
        entities: set[str] = set()
        triples_seen = 0

        for row, document in enumerate(state.rows):
            chunk_id = md5(document["content"], prefix="chunk-")
            state.chunk_ids.append(chunk_id)
            state.chunk_rows.append(row)
            record = records.get(row) or {}
            for raw in record.get("triples") or []:
                if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                    continue
                processed = tuple(process(list(raw)))
                if not all(part for part in processed):
                    continue
                triples_seen += 1
                entities.add(md5(process(processed[0]), prefix="entity-"))
                entities.add(md5(process(processed[2]), prefix="entity-"))
                fact_key = md5(str(processed), prefix="fact-")
                buckets = fact_to_chunks.setdefault(fact_key, [])
                if not buckets or buckets[-1] != chunk_id:
                    buckets.append(chunk_id)
                if fact_key not in fact_index:
                    fact_index[fact_key] = len(fact_ids)
                    fact_ids.append(fact_key)
                    fact_texts.append(str(processed))

        state.chunk_index = {chunk_id: index for index, chunk_id in enumerate(state.chunk_ids)}
        state.fact_ids = fact_ids
        state.fact_texts = fact_texts
        state.fact_to_chunks = fact_to_chunks
        return {"triples": triples_seen, "entities": len(entities)}

    # -- embeddings -----------------------------------------------------------
    def embed_all(self, state: Dataset) -> None:
        batch = int(self.option("embed_batch", EMBED_BATCH))
        dims = int(self.option("embedding_dim", 1024))

        log(f"[cirag:{state.name}] embedding {len(state.rows)} passages")
        chunk_vectors = l2_normalize(self.endpoint.embed(
            [row["content"] for row in state.rows], batch_size=batch
        ))
        if int(chunk_vectors.shape[1]) != dims:
            raise FatalWorkerFailure(
                f"embedding endpoint returned {chunk_vectors.shape[1]} dimensions, expected {dims}"
            )
        state.chunk_vectors = chunk_vectors

        log(f"[cirag:{state.name}] embedding {len(state.fact_texts)} facts")
        fact_vectors = l2_normalize(self.endpoint.embed(state.fact_texts, batch_size=batch))
        if int(fact_vectors.shape[1]) != dims:
            raise FatalWorkerFailure(
                f"embedding endpoint returned {fact_vectors.shape[1]} dimensions, expected {dims}"
            )
        state.fact_vectors = fact_vectors
        gc.collect()

    def append_jsonl(self, path: Path, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._write_lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()

    # ----------------------------------------------------------------- open
    def open(self, payload: dict) -> dict:
        state = self.dataset(payload)
        state.load_rows()
        state.load()
        log(
            f"[cirag:{state.name}] ready: {len(state.chunk_ids)} passages, "
            f"{len(state.fact_ids)} facts"
        )
        return {
            "counters": {
                "documents": len(state.rows),
                "chunks": len(state.chunk_ids),
                "facts": len(state.fact_ids),
            }
        }

    # ------------------------------------------------------------- retrieve
    def retrieve(self, payload: dict) -> dict:
        import numpy as np

        state = self.dataset(payload)
        if state.chunk_vectors is None:
            raise FatalWorkerFailure(f"{state.name}: the retrieval worker is not open")
        question = str(payload["question"])
        top_k = max(1, int(payload.get("top_k") or 100))
        started = time.perf_counter()

        query = l2_normalize([self.endpoint.embed([question])[0]])[0]

        chunk_scores = state.chunk_vectors @ query
        order = np.argsort(-chunk_scores)
        dense_top = int(self.option("dense_top", 10))
        dense_positions = order[:dense_top].tolist()
        dense_ids = [state.chunk_ids[position] for position in dense_positions]
        dense_set = set(dense_ids)

        # Recognition memory: facts whose source passage survived the dense pass.
        fact_scores = state.fact_vectors @ query
        floor, ceiling = float(fact_scores.min()), float(fact_scores.max())
        if ceiling > floor:
            fact_scores = (fact_scores - floor) / (ceiling - floor)
        candidates: list[int] = []
        candidate_limit = int(self.option("fact_candidates", 100))
        for position in np.argsort(fact_scores)[-candidate_limit:][::-1].tolist():
            fact_key = state.fact_ids[position]
            if any(chunk_id in dense_set for chunk_id in state.fact_to_chunks.get(fact_key, ())):
                candidates.append(position)
                if len(candidates) >= int(self.option("fact_cap", 30)):
                    break

        chosen: list[int] = []
        if candidates:
            items = [ast.literal_eval(state.fact_texts[position]) for position in candidates]
            chosen = self.rerank(question, items)

        ranked_ids: list[int] = []
        ranked_scores: list[float] = []
        seen_rows: set[int] = set()

        def push(chunk_id: str) -> None:
            index = state.chunk_index.get(chunk_id)
            if index is None:
                return
            row = state.chunk_rows[index]
            if row in seen_rows:
                return
            seen_rows.add(row)
            ranked_ids.append(row)
            ranked_scores.append(round(float(chunk_scores[index]), 6))

        for position in chosen:
            for chunk_id in state.fact_to_chunks.get(state.fact_ids[candidates[position]], ()):
                push(chunk_id)
        for position in order.tolist():
            if len(ranked_ids) >= top_k:
                break
            push(state.chunk_ids[position])
        del ranked_ids[top_k:], ranked_scores[top_k:]

        return {
            "ranked_ids": ranked_ids,
            "scores": ranked_scores,
            "dense_ids": [state.chunk_rows[state.chunk_index[cid]] for cid in dense_ids],
            "facts": [state.fact_texts[candidates[position]] for position in chosen],
            "seconds": round(time.perf_counter() - started, 3),
        }

    def rerank(self, question: str, candidates: list) -> list[int]:
        """One recognition-memory call; returns positions into ``candidates``."""
        prompt = self.shim["filter_prompt"]
        messages: list[dict] = [{"role": "system", "content": prompt["system"]}]
        for turn in prompt["turns"]:
            if turn.get("query"):
                user = FILTER_QUERY.format(question=turn["query"], facts=turn["fact_before_filter"])
            else:
                user = FILTER_FACTS.format(facts=turn["fact_before_filter"])
            messages.append({"role": "user", "content": user})
            messages.append(
                {
                    "role": "assistant",
                    "content": FILTER_OUTPUT.format(
                        thought=turn.get("thought", ""), facts=turn.get("fact_after_filter", "")
                    ),
                }
            )
        facts = json.dumps({"fact": [list(item) for item in candidates]}, ensure_ascii=False)
        messages.append({"role": "user", "content": FILTER_QUERY.format(question=question, facts=facts)})

        attempts = int(self.option("retries", 4))
        delay = float(self.option("retry_base_delay", 2.0))
        ceiling = float(self.option("retry_max_delay", 30.0))
        kept: list[list[str]] = []
        problem: BaseException | None = None
        for attempt in range(1, attempts + 1):
            try:
                raw, _ = self.endpoint.chat(
                    messages, max_tokens=int(self.option("rerank_max_tokens", 1024))
                )
                kept = parse_filter(raw)
                problem = None
                break
            except WorkerFailure as error:
                problem = error
            if attempt < attempts:
                time.sleep(min(ceiling, delay * (2 ** (attempt - 1))))
        if problem is not None:
            raise problem
        return match_facts(kept, candidates)


def match_facts(kept: Iterable[Sequence[str]], candidates: Sequence) -> list[int]:
    """Map the model's triples back onto the candidate list, in output order."""
    strings = [str(item) for item in candidates]
    chosen: list[int] = []
    for item in kept:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue
        key = str(tuple(str(part) for part in item))
        position = strings.index(key) if key in strings else None
        if position is None:
            close = difflib.get_close_matches(key, strings, n=1, cutoff=0.5)
            if close:
                position = strings.index(close[0])
        if position is not None and position not in chosen:
            chosen.append(position)
    return chosen


def hash_of(content: str) -> str:
    import hashlib

    return hashlib.sha1(content.encode("utf-8")).hexdigest()[:16]


# -------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CIRAG worker")
    parser.add_argument("--repo", required=True, help="path to the CIRAG checkout")
    parser.add_argument("--name", default="cirag")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        raise SystemExit(f"repo not found: {repo}")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    def handler(op: str, payload: dict, meter: UsageMeter):
        if op == "ping":
            return {"pong": True, "name": args.name}
        worker = getattr(handler, "worker", None)
        if worker is None:
            runtime = dict(payload.get("runtime") or {})
            if not runtime:
                raise FatalWorkerFailure(f"{op}: runtime endpoints were not provided")
            worker = Worker(repo, dict(payload.get("options") or {}), runtime)
            handler.worker = worker  # type: ignore[attr-defined]
        worker.meter = meter
        worker.endpoint.meter = meter
        if op == "build":
            return worker.build(payload)
        if op == "open":
            return worker.open(payload)
        if op == "retrieve":
            return worker.retrieve(payload)
        raise FatalWorkerFailure(f"unknown operation: {op}")

    return serve(handler, name=args.name)


if __name__ == "__main__":
    raise SystemExit(main())
