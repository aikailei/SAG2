#!/usr/bin/env python3
"""KiRAG worker: corpus index, knowledge-graph cache, then ranking requests.

The repository is imported unchanged.  Only two of its parts are replaced with
equivalents that talk to the local OpenAI-compatible endpoints instead of a
local Hugging Face model:

``_ApiConstructor``
    stands in for ``generator.Generator``.  It receives the same
    ``(instructions, inputs, current_generated_texts)`` triple and answers with
    the continuation of ``Thought: ...``, which is what the repository's
    ``KiRAG.one_retrieval`` consumes.

``_KgStore``
    stands in for ``knowledge_graph.kg_generator.KGGenerator``.  Triples come
    from a prebuilt cache keyed by corpus row index; NarrativeQA, which has no
    shipped cache, is generated once during ``build`` and stored the same way.

Everything else — the dense retriever, the FAISS index, the reasoning-chain
aligner, ``KiRAG.retrieve`` — is the repository's own code.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

# The parent starts this file with the repository as cwd; both the runtime
# helper (a sibling) and the repository itself have to be importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime import (  # noqa: E402 - sibling module, path set above
    FatalWorkerFailure,
    UsageMeter,
    WorkerFailure,
    log,
    serve,
)

DEFAULT_LLM_TIMEOUT = 600.0
EMBED_BATCH = 64


# --------------------------------------------------------------------- HTTP


class Endpoint:
    """Minimal OpenAI-compatible client (chat + embeddings) on urllib."""

    def __init__(self, runtime: dict, meter: UsageMeter) -> None:
        self.llm = runtime.get("llm") or {}
        self.embedding = runtime.get("embedding") or {}
        self.meter = meter
        self._local = threading.local()

    # -- transport ------------------------------------------------------------
    def _post(self, url: str, payload: dict, headers: dict, timeout: float) -> dict:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read()[:500].decode("utf-8", "replace")
            kind = "server"
            if error.code in (408, 504):
                kind = "timeout"
            elif error.code == 429:
                kind = "server"
            raise WorkerFailure(f"HTTP {error.code} from {url}: {detail}", kind=kind) from error
        except urllib.error.URLError as error:
            raise WorkerFailure(f"network error calling {url}: {error.reason}", kind="network") from error
        except TimeoutError as error:
            raise WorkerFailure(f"timeout calling {url}", kind="timeout") from error

    # -- chat -----------------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        continuation: bool = False,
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
        if continuation:
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        extra = self.llm.get("extra_body") or {}
        for key, value in extra.items():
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
        text = message.get("content")
        if text is None:
            text = ""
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


# ------------------------------------------------------------------ corpus


class Corpus:  # replaced by the repository's dataset.corpus.Corpus at runtime
    pass


def make_corpus_class(base_class):
    class JsonCorpus(base_class):
        """Rows of a ``{"title", "text"}`` JSON file, addressed by row index."""

        def __init__(self, rows: list[dict], title_prefix: str = "title: ", passage_prefix: str = "text: "):
            self.data = [
                {"id": str(index), "title": row.get("title") or "", "text": row.get("text") or ""}
                for index, row in enumerate(rows)
            ]
            self.title_prefix = title_prefix
            self.passage_prefix = passage_prefix
            self.passage_format = "{title_prefix} {title}, {passage_prefix} {passage}"
            self.index_to_passage_id = {i: example["id"] for i, example in enumerate(self.data)}
            self.passage_id_to_index = {example["id"]: i for i, example in enumerate(self.data)}
            self.kwargs: dict = {}

        def load_corpus_data(self):  # pragma: no cover - never called
            return self.data

        def get_passage_id_name(self):
            return "id"

        def __len__(self):
            return len(self.data)

        def get_document(self, passage_id):
            return self.data[self.passage_id_to_index[passage_id]]

        def doc_to_str(self, doc):
            return self.passage_format.format(
                title_prefix=self.title_prefix,
                title=doc["title"],
                passage_prefix=self.passage_prefix,
                passage=doc["text"],
            ).strip()

        def __getitem__(self, index):
            example = self.data[index]
            return {
                "id": example["id"],
                "title": example["title"],
                "text": example["text"],
                "passage": self.doc_to_str(example),
            }

    return JsonCorpus


# --------------------------------------------------------------- LLM shims


class _Tokenizer:
    """What ``Generator`` and ``KGGenerator`` need from a tokenizer."""

    padding_side = "left"
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Only used to keep a prompt under ``max_length``; a character estimate
        # is enough and never truncates a realistic prompt.
        return [0] * max(1, len(text) // 4)

    def __call__(self, texts, **kwargs):  # pragma: no cover - never used
        raise NotImplementedError

    def batch_decode(self, sequences, skip_special_tokens: bool = True):
        return [item if isinstance(item, str) else str(item) for item in sequences]


class _ApiConstructor:
    """Drop-in for ``generator.Generator`` used by ``KiRAG.one_retrieval``."""

    def __init__(self, endpoint: Endpoint, *, max_length: int = 4096, max_new_tokens: int = 64) -> None:
        import torch  # noqa: F401 - imported for its device type

        self.endpoint = endpoint
        self.tokenizer = _Tokenizer()
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def generator_generate(
        self,
        instructions: list[str],
        inputs: list[str],
        current_generated_texts: list[str] | None = None,
        **kwargs: Any,
    ) -> tuple[list[str], None]:
        texts = list(current_generated_texts or [""] * len(instructions))
        generated: list[str] = []
        for instruction, user_input, current in zip(instructions, inputs, texts):
            messages = [
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_input},
            ]
            if current:
                # ``generator_generate`` renders the chat template with a
                # generation prompt and then appends the prefilled thought as
                # raw tokens.  ``continue_final_message`` on one assistant turn
                # is the exact server-side equivalent.
                messages.append({"role": "assistant", "content": current})
            text, _ = self.endpoint.chat(
                messages,
                max_tokens=self.max_new_tokens,
                temperature=0.0,
                continuation=bool(current),
            )
            generated.append(text.strip())
        return generated, None


class _KgStore:
    """Drop-in for ``KGGenerator``: attach cached triples to retrieved documents."""

    def __init__(self, cache: dict[str, list[dict]], task_instruction: str = "") -> None:
        self.cache = cache
        self.task_instruction = task_instruction

    # ``KiRAG.one_retrieval`` and the F1 re-scoring pass re-parse the thought
    # the model just wrote, so this method is part of the interface we replace.
    @staticmethod
    def parse_triples_text(triples_text: str) -> list[str]:
        results = []
        for piece in _TRIPLE_PATTERN.findall(triples_text or ""):
            if "head entity" in piece or "tail entity" in piece:
                continue
            results.append(f"<{piece.strip()}>")
        return results

    def __call__(self, documents):
        single = isinstance(documents, dict)
        rows = [documents] if single else list(documents)
        for document in rows:
            if "triples" not in document or document["triples"] is None:
                document["triples"] = self.cache.get(str(document["id"]), [])
        return rows[0] if single else rows


# ------------------------------------------------------------------- build


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _remap_upstream_cache(upstream: dict, rows: list[dict]) -> tuple[dict, dict]:
    """Join KiRAG's own doc ids onto corpus rows by title, then by exact text."""
    by_title: dict[str, list[dict]] = {}
    for document in upstream.values():
        by_title.setdefault((document.get("title") or "").strip(), []).append(document)

    cache: dict[str, list[dict]] = {}
    exact = title_only = fuzzy = missing = 0
    for index, row in enumerate(rows):
        title = (row.get("title") or "").strip()
        candidates = by_title.get(title) or []
        chosen = None
        if candidates:
            key = _normalized(row.get("text"))
            for candidate in candidates:
                text = candidate.get("text")
                if text is None:
                    text = " ".join(candidate.get("sentences") or [])
                if _normalized(text) == key:
                    chosen = candidate
                    exact += 1
                    break
        if chosen is None and len(candidates) == 1:
            # The passage text differs but the title is unambiguous: the cache
            # still belongs to this document.  Counted separately so a build
            # log makes a systematic text mismatch visible.
            chosen = candidates[0]
            title_only += 1
        elif chosen is None and candidates:
            chosen = candidates[0]
            fuzzy += 1
        if chosen is None:
            missing += 1
            cache[str(index)] = []
            continue
        cache[str(index)] = [
            {"text": triple["text"], "sentence": int(triple.get("sentence") or 0)}
            for triple in chosen.get("triples") or []
        ]
    stats = {"exact": exact, "title_only": title_only, "fuzzy": fuzzy, "missing": missing}
    return cache, stats


KG_TASK_INSTRUCTION = (
    "You are a knowledge graph constructor tasked with extracting knowledge triples "
    "in the form of <head entity; relation; tail entity> from a document. Each triple "
    "denotes a specific relationship between entities or an event. The head entity and "
    "tail entity can be the provided title or phrases in the text. If multiple tail "
    "entities share the same relation with a head entity, aggregate these tail entities "
    "using commas. Format your output in the form of <head entity; relation; tail entity>."
)

_TRIPLE_PATTERN = re.compile(r"<([^>]*)>")


def parse_triples(text: str) -> list[str]:
    pieces = []
    for piece in _TRIPLE_PATTERN.findall(text or ""):
        if "head entity" in piece or "tail entity" in piece:
            continue
        cleaned = piece.strip()
        if cleaned.count(";") >= 2:
            pieces.append(f"<{cleaned}>")
    return pieces


def generate_triples_for_corpus(
    endpoint: Endpoint,
    rows: list[dict],
    examplars: list[dict],
    *,
    concurrency: int,
    max_new_tokens: int = 512,
    num_examplars: int = 5,
) -> dict[str, list[dict]]:
    """One LLM call per document, used only for a corpus with no shipped cache."""
    rendered = []
    for examplar in examplars[:num_examplars]:
        body = "Title: {}\nText: {}".format(examplar["title"], examplar.get("text") or "")
        rendered.append(f"{body}\nKnowledge Triples: {examplar['triples']}")
    instruction = KG_TASK_INSTRUCTION + "\n\n" + "\n\n".join(rendered)

    cache: dict[str, list[dict]] = {}
    lock = threading.Lock()
    failures: list[str] = []

    def one(index: int) -> None:
        row = rows[index]
        payload = "Title: {}\nText: {}".format(row.get("title") or "", row.get("text") or "")
        attempts = 0
        while attempts < 3:
            attempts += 1
            try:
                text, _ = endpoint.chat(
                    [{"role": "system", "content": instruction},
                     {"role": "user", "content": payload}],
                    max_tokens=max_new_tokens,
                    temperature=0.0,
                )
                break
            except WorkerFailure as error:
                if attempts >= 3:
                    with lock:
                        failures.append(f"{index}: {error}")
                    return
                time.sleep(2 ** attempts)
        triples = [
            {"text": triple, "sentence": _best_sentence(row.get("text") or "", triple)}
            for triple in parse_triples(text)
        ]
        with lock:
            cache[str(index)] = triples

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, range(len(rows))))
    if failures:
        raise WorkerFailure(
            f"{len(failures)} documents produced no triples; first: {failures[0]}", kind="server"
        )
    return cache


def _best_sentence(text: str, triple: str) -> int:
    sentences = [piece for piece in re.split(r"(?<=[.!?])\s+", text) if piece.strip()]
    if not sentences:
        return 0
    words = [word for word in triple.replace("<", "").replace(">", "").split() if word]
    counts = [sum(1 for word in words if word in sentence) for sentence in sentences]
    return int(max(range(len(counts)), key=lambda index: counts[index]))


# ------------------------------------------------------------------ states


class Dataset:
    """Rows, cache path and metadata for one dataset inside the repository."""

    def __init__(self, payload: dict, repo: Path, cache_dir: Path, options: dict) -> None:
        self.spec = payload["spec"]
        self.options = options
        self.repo = repo
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self.corpus = None
        self.retriever = None
        self.indexer = None
        self.dense = None
        self.kirag = None

    # -- helpers --------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.spec["name"]

    @property
    def examplar_type(self) -> str:
        return str(self.spec.get("options", {}).get("examplar_type") or self.spec.get("kind") or "wikipedia")

    @property
    def kg_path(self) -> Path:
        return self.cache_dir / "kg_triples.pkl"

    @property
    def index_dir(self) -> Path:
        return self.cache_dir / "index"

    @property
    def meta_path(self) -> Path:
        return self.cache_dir / "meta.json"

    def load_rows(self) -> list[dict]:
        if self.rows:
            return self.rows
        path = Path(self.spec["corpus"])
        with path.open(encoding="utf-8") as handle:
            rows = json.load(handle)
        seen = set()
        unique = []
        for row in rows:
            key = (row.get("title") or "", row.get("text") or "")
            if key in seen:
                continue
            seen.add(key)
            unique.append({"title": row.get("title") or "", "text": row.get("text") or ""})
        self.rows = unique
        return self.rows


# ------------------------------------------------------------------ worker


class Worker:
    def __init__(self, repo: Path, options: dict, runtime: dict) -> None:
        self.repo = repo
        self.options = options
        self.runtime = runtime
        self.meter = UsageMeter()
        self.endpoint = Endpoint(runtime, self.meter)
        self.datasets: dict[str, Dataset] = {}
        self.stats: dict[str, dict] = {}

    # -- imports --------------------------------------------------------------
    def imports(self) -> dict:
        if getattr(self, "_modules", None):
            return self._modules
        sys.path.insert(0, str(self.repo))
        os.chdir(self.repo)
        import torch
        from transformers import AutoTokenizer
        from dataset.corpus import Corpus as BaseCorpus
        from dataset.collators import E5Collator
        from retriever.index import Indexer
        from retriever.retrievers import BaseRetriever, InBatchRetriever, DenseRetriever
        from prompts.kg_construction.wikipedia_demonstrations import (
            generate_knowledge_triples_wikipedia_examplars,
        )
        from knowledge_graph.models import KiRAG
        import retriever.e5 as e5_module

        # ``retriever/e5.py`` hardcodes the backbone it loads for examplar
        # ranking; point it at the configured checkpoint so every component of
        # the method shares one copy of the weights.
        retriever_model = str(self.options.get("retriever_model", "intfloat/e5-large-v2"))
        e5_module.tokenizer_name_or_path = retriever_model
        e5_module.model_name_or_path = retriever_model

        self._modules = {
            "torch": torch,
            "AutoTokenizer": AutoTokenizer,
            "Corpus": make_corpus_class(BaseCorpus),
            "E5Collator": E5Collator,
            "Indexer": Indexer,
            "BaseRetriever": BaseRetriever,
            "InBatchRetriever": InBatchRetriever,
            "DenseRetriever": DenseRetriever,
            "wikipedia_examplars": generate_knowledge_triples_wikipedia_examplars,
            "KiRAG": KiRAG,
            "e5": e5_module,
        }
        return self._modules

    def device(self):
        modules = self.imports()
        torch = modules["torch"]
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -- dataset state --------------------------------------------------------
    def dataset(self, payload: dict) -> Dataset:
        name = payload["spec"]["name"]
        if name not in self.datasets:
            self.datasets[name] = Dataset(
                payload,
                repo=Path(payload.get("repo") or self.repo),
                cache_dir=Path(payload["cache_dir"]),
                options=dict(payload.get("options") or self.options),
            )
        return self.datasets[name]

    # ---------------------------------------------------------------- build
    def build(self, payload: dict) -> dict:
        state = self.dataset(payload)
        rows = state.load_rows()
        modules = self.imports()
        started = time.perf_counter()
        counters = {"documents": len(rows), "cache_hits": 0, "cache_misses": 0}
        notes: list[str] = []

        kg, kg_stats = self.build_kg(state, rows, modules)
        counters["triples"] = sum(len(triples) for triples in kg.values())
        counters["documents_without_triples"] = sum(1 for triples in kg.values() if not triples)
        counters["entities"] = 0
        counters["facts"] = counters["triples"]
        notes.append(
            "KG 对齐: exact={exact}, title_only={title_only}, fuzzy={fuzzy}, missing={missing}".format(
                **kg_stats
            )
        )
        if counters["documents_without_triples"] and not counters["triples"]:
            raise FatalWorkerFailure(
                f"{state.name}: the knowledge graph is empty; KiRAG cannot rank documents"
            )

        self.build_index(state, rows, modules)
        counters["build_seconds"] = round(time.perf_counter() - started, 2)

        artifacts = {}
        for path in sorted(state.cache_dir.rglob("*")):
            if path.is_file():
                artifacts[path.relative_to(state.cache_dir).as_posix()] = path.stat().st_size
        meta = {
            "dataset": state.name,
            "documents": len(rows),
            "triples": counters["triples"],
            "examplar_type": state.examplar_type,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        state.meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"counters": counters, "artifacts": artifacts, "notes": notes}

    def build_kg(self, state: Dataset, rows: list[dict], modules: dict) -> tuple[dict, dict]:
        if state.kg_path.is_file():
            with state.kg_path.open("rb") as handle:
                return pickle.load(handle), {"exact": 0, "title_only": 0, "fuzzy": 0, "missing": 0}

        kg_root = self.repo / str(self.options.get("kg_cache_dir", "kg_corpus"))
        upstream = kg_root / state.name / "cached_kg_triples.pkl"
        if upstream.is_file():
            log(f"[kirag:{state.name}] remapping shipped KG cache: {upstream}")
            with upstream.open("rb") as handle:
                raw = pickle.load(handle)
            cache, stats = _remap_upstream_cache(raw, rows)
            del raw
            gc.collect()
        else:
            log(f"[kirag:{state.name}] no shipped KG cache; generating {len(rows)} documents")
            examplars = modules["wikipedia_examplars"]
            cache = generate_triples_for_corpus(
                self.endpoint,
                rows,
                examplars,
                concurrency=int(state.options.get("kg_concurrency", 16)),
            )
            stats = {"exact": len(cache), "title_only": 0, "fuzzy": 0, "missing": 0}
        with state.kg_path.open("wb") as handle:
            pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return cache, stats

    def build_index(self, state: Dataset, rows: list[dict], modules: dict) -> None:
        if (state.index_dir / "index.faiss").is_file():
            log(f"[kirag:{state.name}] reusing FAISS index at {state.index_dir}")
            return
        module = modules
        torch = module["torch"]
        device = self.device()
        tokenizer = module["AutoTokenizer"].from_pretrained(
            str(self.options.get("retriever_model", "intfloat/e5-large-v2"))
        )
        if tokenizer.pad_token is None or tokenizer.pad_token_id is None:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        collator = module["E5Collator"](
            tokenizer=tokenizer,
            query_maxlength=int(self.options.get("query_maxlength", 512)),
            doc_maxlength=int(self.options.get("doc_maxlength", 512)),
        )
        retriever = module["InBatchRetriever"](
            retriever_name="E5Retriever",
            model_name_or_path=str(self.options.get("retriever_model", "intfloat/e5-large-v2")),
            local_rank=-1,
            temperature=0.01,
        )
        retriever.to(device)
        retriever.eval()
        corpus = module["Corpus"](rows, title_prefix="title: ", passage_prefix="text: ")
        dense = module["DenseRetriever"](
            retriever=retriever,
            collator=collator,
            corpus=corpus,
            batch_size=int(self.options.get("batch_size", 16)),
        )
        texts = [corpus.doc_to_str(document) for document in corpus.data]
        log(f"[kirag:{state.name}] embedding {len(texts)} documents on {device}")
        embeddings = []
        batch = int(self.options.get("batch_size", 16))
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                chunk = texts[start:start + batch]
                args = collator.encode_doc(chunk, max_length=int(self.options.get("doc_maxlength", 512)))
                args = {key: value.to(device) for key, value in args.items()}
                embeddings.append(retriever.doc(args).detach().cpu())
                self.meter.embed(len(chunk))
        matrix = torch.cat(embeddings, dim=0).numpy()
        indexer = module["Indexer"](int(matrix.shape[1]), metric="inner_product")
        indexer.index_data([int(document["id"]) for document in corpus.data], matrix)
        state.index_dir.mkdir(parents=True, exist_ok=True)
        indexer.serialize(str(state.index_dir))
        del embeddings, matrix, dense, retriever
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----------------------------------------------------------------- open
    def open(self, payload: dict) -> dict:
        state = self.dataset(payload)
        rows = state.load_rows()
        modules = self.imports()
        device = self.device()

        if not state.kg_path.is_file():
            raise FatalWorkerFailure(f"{state.name}: build the dataset first ({state.kg_path} missing)")
        with state.kg_path.open("rb") as handle:
            kg = pickle.load(handle)

        retriever = modules["InBatchRetriever"](
            retriever_name="E5Retriever",
            model_name_or_path=str(self.options.get("retriever_model", "intfloat/e5-large-v2")),
            local_rank=-1,
            temperature=0.01,
        )
        tokenizer = modules["AutoTokenizer"].from_pretrained(
            str(self.options.get("retriever_model", "intfloat/e5-large-v2"))
        )
        if tokenizer.pad_token is None or tokenizer.pad_token_id is None:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        collator = modules["E5Collator"](
            tokenizer=tokenizer,
            query_maxlength=int(self.options.get("query_maxlength", 512)),
            doc_maxlength=int(self.options.get("doc_maxlength", 512)),
        )
        retriever.to(device)
        retriever.eval()
        corpus = modules["Corpus"](rows, title_prefix="title: ", passage_prefix="text: ")
        indexer = modules["Indexer"](int(self.options.get("embedding_size", 1024)), metric="inner_product")
        indexer.deserialize_from(str(state.index_dir))
        dense = modules["DenseRetriever"](
            retriever=retriever,
            collator=collator,
            indexer=indexer,
            corpus=corpus,
            batch_size=int(self.options.get("batch_size", 16)),
        )

        # KiRAG builds the aligner itself from this path; it is a fine-tuned
        # e5-large checkpoint that ships without a tokenizer, so the backbone
        # tokenizer is loaded for it by ``load_aligner``.
        aligner_dir = self.repo / str(self.options.get("aligner_model", "trained_e5_reasoning_chain_aligner"))
        if not aligner_dir.is_dir():
            raise FatalWorkerFailure(f"{state.name}: the reasoning-chain aligner is missing at {aligner_dir}")

        constructor = _ApiConstructor(
            self.endpoint,
            max_length=4096,
            max_new_tokens=int(self.options.get("constructor_max_new_tokens", 64)),
        )
        kirag = modules["KiRAG"](
            retriever=dense,
            kg_generator=_KgStore(kg, KG_TASK_INSTRUCTION),
            constructor=constructor,
            examplar_type=state.examplar_type,
            aligner_model="e5",
            aligner_model_name_or_path=str(aligner_dir),
            num_turns=int(self.options.get("num_turns", 5)),
            topk=int(self.options.get("topk", 10)),
            num_candidate_triples=int(self.options.get("num_candidate_triples", 20)),
            maximum_possible_choices=int(self.options.get("maximum_possible_choices", 100)),
        )
        state.retriever = retriever
        state.indexer = indexer
        state.dense = dense
        state.corpus = corpus
        state.kirag = kirag
        state.kg = kg
        log(f"[kirag:{state.name}] ready: {len(rows)} documents, {sum(len(v) for v in kg.values())} triples")
        return {
            "dataset": state.name,
            "documents": len(rows),
            "triples": sum(len(triples) for triples in kg.values()),
            "device": str(device),
        }

    # ------------------------------------------------------------- retrieve
    def retrieve(self, payload: dict) -> dict:
        state = self.datasz(payload)
        if state.kirag is None:
            raise FatalWorkerFailure(f"{state.name}: open() must run before retrieve()")
        question = str(payload["question"])
        top_k = int(payload.get("top_k") or 100)
        num_beams = int(self.options.get("num_beams", 1))

        started = time.perf_counter()
        chains, docids_to_scores = state.kirag.retrieve(question=question, num_beams=num_beams)
        elapsed = time.perf_counter() - started

        ranked = sorted(docids_to_scores.items(), key=lambda item: item[1], reverse=True)
        ranked_ids, scores = [], []
        for docid, score in ranked[:top_k]:
            try:
                index = int(docid)
            except (TypeError, ValueError):
                continue
            if index < 0 or index >= len(state.rows):
                continue
            ranked_ids.append(index)
            scores.append(float(score))
        return {
            "ranked_ids": ranked_ids,
            "scores": scores,
            "chains": [[str(step)[:200] for step in chain] for chain in chains],
            "seconds": round(elapsed, 3),
        }

    def datasz(self, payload: dict) -> Dataset:
        name = payload["spec"]["name"] if "spec" in payload else payload.get("dataset")
        state = self.datasets.get(str(name))
        if state is None:
            raise FatalWorkerFailure(f"dataset {name} is not open")
        return state


# -------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KiRAG worker")
    parser.add_argument("--repo", required=True, help="path to the KiRAG checkout")
    parser.add_argument("--name", default="kirag")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        raise SystemExit(f"repo not found: {repo}")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    runtime_holder: dict = {}

    def handler(op: str, payload: dict, meter: UsageMeter):
        if op == "ping":
            return {"pong": True, "name": args.name}
        worker = getattr(handler, "worker", None)
        if worker is None:
            # ``build`` and ``open`` carry the resolved endpoints, so the worker
            # configures itself on the first operation that needs them.
            runtime = dict(payload.get("runtime") or {})
            if not runtime:
                raise FatalWorkerFailure(f"{op}: runtime endpoints were not provided")
            runtime_holder.update(runtime)
            worker = Worker(repo, dict(payload.get("options") or {}), runtime_holder)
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
