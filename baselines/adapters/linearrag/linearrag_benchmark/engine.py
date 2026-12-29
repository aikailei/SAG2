"""LinearRAG 检索引擎：建库、加载、单查询检索。

与上游 `run.py` 的区别只在调用方式：这里不让 LinearRAG 生成答案，也不跑它自带的
评测；检索结果交给 SAG benchmark 的统一 reader 和统一指标。检索逻辑本身来自
`src.LinearRAG`，只做了一处性能改写，详见 `UPSTREAM.md`。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Upstream LinearRAG is not bundled (GPL-3.0); clone it into baselines/adapters/linearrag/upstream
# at the pinned commit (see UPSTREAM.md) or point LINEARRAG_UPSTREAM at a checkout.
UPSTREAM_ROOT = Path(os.environ.get("LINEARRAG_UPSTREAM") or PROJECT_ROOT / "upstream").resolve()
for _path in (PROJECT_ROOT, UPSTREAM_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
if not (UPSTREAM_ROOT / "src" / "LinearRAG.py").is_file():
    raise ImportError(
        f"LinearRAG upstream checkout not found at {UPSTREAM_ROOT}. Clone "
        "https://github.com/DEEP-PolyU/LinearRAG at commit "
        "bcc94e66c221f798801255efba09311d6fbcd8d6 into baselines/adapters/linearrag/upstream "
        "(or set LINEARRAG_UPSTREAM to an existing checkout)."
    )

from src.config import LinearRAGConfig  # noqa: E402
from src.LinearRAG import LinearRAG  # noqa: E402

from linearrag_benchmark.config import LinearRAGSettings, ProjectPaths, resolve_device  # noqa: E402

DOC_PREFIX = re.compile(r"^(\d+):")


class CachedLinearRAG(LinearRAG):
    """Upstream retrieval with the per-call matrix rebuild hoisted out of the loop."""

    def ensure_arrays(self) -> None:
        if getattr(self, "_arrays_ready", False):
            return
        self.entity_hash_ids = list(self.entity_embedding_store.hash_id_to_text.keys())
        self.entity_embeddings = _matrix(self.entity_embedding_store.embeddings)
        self.passage_hash_ids = list(self.passage_embedding_store.hash_id_to_text.keys())
        self.passage_embeddings = _matrix(self.passage_embedding_store.embeddings)
        self.sentence_hash_ids = list(self.sentence_embedding_store.hash_id_to_text.keys())
        self.sentence_embeddings = _matrix(self.sentence_embedding_store.embeddings)
        self.node_name_to_vertex_idx = {
            v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()
        }
        self.vertex_idx_to_node_name = {
            v.index: v["name"] for v in self.graph.vs if "name" in v.attributes()
        }
        self._arrays_ready = True

    def retrieve_one(self, question: str, k: int) -> list[tuple[int, float, str]]:
        """返回 [(corpus_row_id, score, passage_text), ...]，按分数降序。"""
        self.ensure_arrays()
        question_embedding = self.config.embedding_model.encode(
            question,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=self.config.batch_size,
        )
        seed_indices, seed_texts, seed_hash_ids, seed_scores = self.get_seed_entities(question)
        if seed_texts:
            try:
                sorted_ids, sorted_scores = self.graph_search_with_seed_entities(
                    question,
                    question_embedding,
                    seed_indices,
                    seed_texts,
                    seed_hash_ids,
                    seed_scores,
                )
                ids = sorted_ids[:k]
                scores = sorted_scores[:k]
                texts = [self.passage_embedding_store.hash_id_to_text[i] for i in ids]
                return _as_rows(texts, scores)
            except (KeyError, ValueError):
                # 种子实体可能不在图里（图构建被中断或 NER 缓存与图不一致）；
                # 与上游「没有种子实体」分支一样退回稠密段落检索。
                pass
        indices, scores = self.dense_passage_retrieval(question_embedding)
        indices = indices[:k]
        scores = scores[:k]
        texts = [self.passage_embedding_store.texts[int(i)] for i in indices]
        return _as_rows(texts, scores)


def _matrix(rows: list) -> "object":
    import numpy as np

    return np.array(rows)


def _as_rows(texts: list[str], scores: list) -> list[tuple[int, float, str]]:
    rows = []
    for text, score in zip(texts, scores):
        match = DOC_PREFIX.match(text.strip())
        doc_id = int(match.group(1)) if match else -1
        rows.append((doc_id, float(score), text))
    return rows


@dataclass
class BuildResult:
    passages: int
    elapsed_seconds: float
    manifest: dict


def load_chunks(path: Path) -> list[str]:
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"{path} 不是非空的 chunks 列表")
    return [str(chunk) for chunk in chunks]


def corpus_sha256(chunks: list[str]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _config(dataset: str, model, settings: LinearRAGSettings, working_dir: Path) -> LinearRAGConfig:
    return LinearRAGConfig(
        dataset_name=dataset,
        embedding_model=model,
        spacy_model=settings.spacy_model,
        max_workers=settings.max_workers,
        chunk_token_size=settings.chunk_token_size,
        chunk_overlap_token_size=settings.chunk_overlap_token_size,
        retrieval_top_k=settings.retrieval_top_k,
        max_iterations=settings.max_iterations,
        top_k_sentence=settings.top_k_sentence,
        passage_ratio=settings.passage_ratio,
        passage_node_weight=settings.passage_node_weight,
        damping=settings.damping,
        iteration_threshold=settings.iteration_threshold,
        use_vectorized_retrieval=settings.use_vectorized_retrieval,
        working_dir=str(working_dir),
    )


def _load_model(settings: LinearRAGSettings):
    from sentence_transformers import SentenceTransformer

    device = resolve_device(settings.device)
    return SentenceTransformer(settings.embedding_model, device=device)


def manifest_path(working_dir: Path, dataset: str) -> Path:
    return working_dir / dataset / "benchmark_manifest.json"


def check_manifest(working_dir: Path, dataset: str, chunks: list[str], settings: LinearRAGSettings) -> dict | None:
    path = manifest_path(working_dir, dataset)
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "corpus_sha256": corpus_sha256(chunks),
        "passages": len(chunks),
        "embedding_model": settings.embedding_model,
        "spacy_model": settings.spacy_model,
    }
    if manifest != expected:
        raise ValueError(
            f"{path} 与当前配置不一致：{manifest} vs {expected}；"
            "换语料或换模型后请加 --rebuild 重建"
        )
    return manifest


def build(
    dataset: str,
    chunks: list[str],
    settings: LinearRAGSettings,
    working_dir: Path,
    *,
    rebuild: bool = False,
) -> BuildResult:
    """Build (or extend) the LinearRAG index; embeddings are cached on disk."""
    import shutil

    if rebuild:
        shutil.rmtree(working_dir / dataset, ignore_errors=True)
    else:
        cached = check_manifest(working_dir, dataset, chunks, settings)
        if cached is not None:
            rag, elapsed = load(dataset, chunks, settings, working_dir)
            return BuildResult(len(chunks), elapsed, cached)
    model = _load_model(settings)
    config = _config(dataset, model, settings, working_dir)
    rag = CachedLinearRAG(config)
    texts = [f"{index}:{chunk}" for index, chunk in enumerate(chunks)]
    started = time.perf_counter()
    rag.index(texts)
    rag.ensure_arrays()
    elapsed = time.perf_counter() - started
    manifest = {
        "corpus_sha256": corpus_sha256(chunks),
        "passages": len(chunks),
        "embedding_model": settings.embedding_model,
        "spacy_model": settings.spacy_model,
    }
    path = manifest_path(working_dir, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return BuildResult(len(chunks), elapsed, manifest)


def load(
    dataset: str,
    chunks: list[str],
    settings: LinearRAGSettings,
    working_dir: Path,
) -> tuple[CachedLinearRAG, float]:
    check_manifest(working_dir, dataset, chunks, settings)
    model = _load_model(settings)
    config = _config(dataset, model, settings, working_dir)
    rag = CachedLinearRAG(config)
    started = time.perf_counter()
    # index() 复用磁盘上的 embedding / NER 缓存，只重建内存里的图。
    rag.index([f"{index}:{chunk}" for index, chunk in enumerate(chunks)])
    rag.ensure_arrays()
    return rag, time.perf_counter() - started


def default_paths() -> ProjectPaths:
    return ProjectPaths()
