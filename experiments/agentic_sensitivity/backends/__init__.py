"""Retrieval backends. Only the retrieval layer changes between experiments."""

from __future__ import annotations

from .bge import BgeBackend
from .bm25 import Bm25Backend
from .graphrag import GraphRagBackend
from .linearrag import LinearRagBackend
from .sag2_backend import Sag2Backend

BACKENDS = {
    "bm25": Bm25Backend,
    "bge": BgeBackend,
    "graphrag": GraphRagBackend,
    "linearrag": LinearRagBackend,
    "sag2": Sag2Backend,
}

METHOD_ORDER = ("bm25", "bge", "graphrag", "linearrag", "sag2")

__all__ = [
    "BACKENDS",
    "METHOD_ORDER",
    "BgeBackend",
    "Bm25Backend",
    "GraphRagBackend",
    "LinearRagBackend",
    "Sag2Backend",
]
