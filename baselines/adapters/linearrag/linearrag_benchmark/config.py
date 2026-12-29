"""LinearRAG 运行配置：路径、模型与全部可调旋钮。

所有值都可以用环境变量覆盖；默认值与 `src/config.py` 的 dataclass 默认值一致
（`run.py` 的 argparse 默认值在几个旋钮上与 dataclass 不同，这里以 dataclass 为准，
因为 benchmark 直接构造 `LinearRAGConfig`，不走 `run.py`）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value in (None, "") else int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value in (None, "") else float(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_path(name: str, default: Path) -> Path:
    # Path("") 是 Path(".") 而非假值，不能写成 `Path(os.getenv(...)) or default`：
    # 否则未设置变量时工作目录会退化成当前目录，产物位置取决于从哪执行。
    value = os.getenv(name)
    return Path(value).expanduser() if value else default


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = PROJECT_ROOT
    working_dir: Path = _env_path("LINEARRAG_WORKING_DIR", PROJECT_ROOT / "caches")

    @property
    def dataset_dir(self) -> Path:
        return self.root / "dataset"

    @property
    def output_dir(self) -> Path:
        return self.root / "outputs"


@dataclass(frozen=True)
class LinearRAGSettings:
    """Construction knobs for `src.config.LinearRAGConfig`."""

    embedding_model: str = os.getenv("LINEARRAG_EMBEDDING_MODEL", "all-mpnet-base-v2")
    spacy_model: str = os.getenv("LINEARRAG_SPACY_MODEL", "en_core_web_trf")
    device: str = os.getenv("LINEARRAG_DEVICE", "auto")
    max_workers: int = _env_int("LINEARRAG_MAX_WORKERS", 16)
    batch_size: int = _env_int("LINEARRAG_BATCH_SIZE", 128)
    use_vectorized_retrieval: bool = _env_bool("LINEARRAG_VECTORIZED", False)

    # 与 src/config.py 的默认值一致。
    chunk_token_size: int = _env_int("LINEARRAG_CHUNK_TOKEN_SIZE", 1000)
    chunk_overlap_token_size: int = _env_int("LINEARRAG_CHUNK_OVERLAP", 100)
    retrieval_top_k: int = _env_int("LINEARRAG_TOP_K", 5)
    max_iterations: int = _env_int("LINEARRAG_MAX_ITERATIONS", 3)
    top_k_sentence: int = _env_int("LINEARRAG_TOP_K_SENTENCE", 1)
    passage_ratio: float = _env_float("LINEARRAG_PASSAGE_RATIO", 1.5)
    passage_node_weight: float = _env_float("LINEARRAG_PASSAGE_NODE_WEIGHT", 0.05)
    damping: float = _env_float("LINEARRAG_DAMPING", 0.5)
    iteration_threshold: float = _env_float("LINEARRAG_ITERATION_THRESHOLD", 0.5)

    def as_dict(self) -> dict:
        return {
            key: getattr(self, key)
            for key in (
                "embedding_model",
                "spacy_model",
                "device",
                "max_workers",
                "batch_size",
                "use_vectorized_retrieval",
                "chunk_token_size",
                "chunk_overlap_token_size",
                "retrieval_top_k",
                "max_iterations",
                "top_k_sentence",
                "passage_ratio",
                "passage_node_weight",
                "damping",
                "iteration_threshold",
            )
        }


def resolve_device(requested: str) -> str:
    """`auto` 有 GPU 用 cuda，否则 cpu；显式值原样返回。"""
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # torch 缺失时交给 sentence-transformers 自己报错
        return "cpu"
