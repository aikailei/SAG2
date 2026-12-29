#!/usr/bin/env python3
"""BGE embedding client shared by the BGE dense baseline (bge_es_retrieval.py).

Sends texts to an OpenAI-compatible /embeddings endpoint in batches, normalizes
the returned vectors, and caches corpus/question embeddings on disk keyed by a
content hash.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


class Embedder:
    def __init__(self, base: str, model: str, key: str, batch: int, workers: int, truncate: int | None = 512):
        self.url = base.rstrip("/") + "/embeddings"
        self.model, self.key, self.batch, self.workers = model, key, batch, workers
        # BGE 最多 512 token。vLLM 服务对超长输入直接 400，不像 sentence-transformers 那样自动截断；
        # truncate_prompt_tokens=512 在服务端只保留开头 512 token（右截断，已实测），与标准 BGE 行为一致。
        # 只影响送进编码器的文本，段落本身仍是一个完整的检索单元（不切块）。
        self.truncate = truncate
        self.requests = 0
        self.tokens = 0

    def _post(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts}
        if self.truncate:
            payload["truncate_prompt_tokens"] = self.truncate
        body = json.dumps(payload).encode()
        for attempt in range(5):
            req = urllib.request.Request(
                self.url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    out = json.load(r)
                self.requests += 1
                self.tokens += (out.get("usage") or {}).get("prompt_tokens", 0) or 0
                return [d["embedding"] for d in sorted(out["data"], key=lambda d: d["index"])]
            except (urllib.error.URLError, TimeoutError) as error:
                detail = error.read().decode()[:300] if isinstance(error, urllib.error.HTTPError) else ""
                if attempt == 4:
                    raise RuntimeError(f"embedding 请求失败：{error} {detail}") from error
                time.sleep(2 * (attempt + 1))
        raise AssertionError

    def encode(self, texts: list[str], label: str) -> np.ndarray:
        batches = [texts[i : i + self.batch] for i in range(0, len(texts), self.batch)]
        out: list[list[float] | None] = [None] * len(batches)
        done = 0
        with ThreadPoolExecutor(self.workers) as pool:
            futures = {pool.submit(self._post, b): i for i, b in enumerate(batches)}
            for future, i in futures.items():
                out[i] = future.result()
                done += 1
                if done % 20 == 0 or done == len(batches):
                    print(f"  [{label}] {done}/{len(batches)} 批", flush=True)
        vecs = np.asarray([v for b in out for v in b], dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs


def sha(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode())
        h.update(b"\0")
    return h.hexdigest()


def cached(path: Path, texts: list[str], embed: Embedder, label: str, model: str) -> np.ndarray:
    meta = path.with_suffix(".json")
    key = {"sha256": sha(texts), "count": len(texts), "model": model}
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == key:
        print(f"  [{label}] 使用缓存 {path.name}")
        return np.load(path)
    vecs = embed.encode(texts, label)
    np.save(path, vecs)
    meta.write_text(json.dumps(key))
    return vecs
