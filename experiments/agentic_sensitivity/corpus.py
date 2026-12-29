"""Dataset access shared by every backend.

The corpus row index is the universal document key: SAG2/BM25/BGE chunks carry it
as `document_id`, GraphRAG's CSV `id` column is built from the same enumeration,
and LinearRAG passages are prefixed with it. Gold documents are matched by the
exact `f"{title}\\n{text}"` string, the same rule the SAG2 benchmark uses.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from benchmark_data import DatasetLoader


def _full_doc(row: dict[str, Any]) -> str:
    return f"{row['title'].strip()}\n{row['text']}"


class DatasetView:
    def __init__(self, name: str, directory: Path | str):
        self.name = name
        self.directory = Path(directory)
        loader = DatasetLoader(name, str(self.directory))
        loader.validate_source_pair()
        self.corpus: list[dict[str, Any]] = loader.load_corpus()
        self.samples: list[dict[str, Any]] = loader.load_samples()
        self.records = loader.get_question_records()
        self._answers = self._collect_answers()
        self.corpus_sha256 = hashlib.sha256(
            (self.directory / f"{name}_corpus.json").read_bytes()
        ).hexdigest()
        self.questions_sha256 = hashlib.sha256(
            (self.directory / f"{name}.json").read_bytes()
        ).hexdigest()

    # ------------------------------------------------------------------ answers
    def _collect_answers(self) -> dict[str, list[str]]:
        by_id: dict[str, list[str]] = {}
        for sample in self.samples:
            key = sample.get("id", sample.get("_id"))
            answers: list[str] = []
            for field in ("answer", "gold_answers", "answer_aliases"):
                value = sample.get(field)
                if isinstance(value, str) and value.strip():
                    answers.append(value.strip())
                elif isinstance(value, list):
                    answers.extend(str(item).strip() for item in value if str(item).strip())
            if answers:
                by_id[str(key)] = list(dict.fromkeys(answers))
        for record in self.records:
            answers = record.get("gold_answers") or []
            if answers:
                by_id.setdefault(str(record["id"]), list(dict.fromkeys(map(str, answers))))
        return by_id

    def gold_answers(self, record: dict[str, Any]) -> list[str]:
        return self._answers.get(str(record["id"]), [])

    # ------------------------------------------------------------------- corpus
    def full_doc(self, document_id: int) -> str:
        return _full_doc(self.corpus[document_id])

    def document(self, document_id: int) -> dict[str, Any]:
        return self.corpus[document_id]

    def rows(self, limit: int | None = None, offset: int = 0) -> list[dict[str, Any]]:
        end = None if limit is None else offset + limit
        return self.records[offset:end]

    def question_text(self, record: dict[str, Any]) -> str:
        return record["question"]

    # ---------------------------------------------------------------- integrity
    def verify_gold(self) -> int:
        """Count gold passages that do not exactly match a corpus row."""
        known = {_full_doc(row) for row in self.corpus}
        return sum(doc not in known for row in self.records for doc in row["gold_docs"])

    def describe(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "questions": len(self.records),
            "corpus_rows": len(self.corpus),
            "corpus_sha256": self.corpus_sha256,
            "questions_sha256": self.questions_sha256,
            "gold_not_in_corpus": self.verify_gold(),
        }

    def write_index_inputs(self, target: Path) -> Path:
        """Write the corpus exactly as external methods need to enumerate it."""
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {"id": index, "title": row.get("title", ""), "text": row.get("text", "")}
            for index, row in enumerate(self.corpus)
        ]
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return target
