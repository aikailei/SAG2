"""Dataset adapters.

One normalized schema for every corpus:

    Document(doc_id, title, text, source_id)     doc_id = 0-based unique index
    Question(qid, ordinal, question, gold_doc_ids, gold_answers, extra)

``Document.doc_id`` indexes the *deduplicated* corpus, exactly like
``list(dict.fromkeys(...))`` in ``benchmark/datasets/benchmark_data.py``, so a ranking of
doc ids can be compared with gold ids without any further mapping.

Only the standard library is imported at module level: the baseline workers
import this module too, inside their own virtualenvs.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

KINDS = ("musique", "2wikimultihopqa", "hotpotqa", "narrativeqa")

#: Gold-passage reconstruction rules used by the main experiments.
_JOIN_SEPARATOR = {
    "hotpotqa": "",
    "2wikimultihopqa": " ",
    "2wiki": " ",
}


@dataclass(frozen=True)
class Document:
    doc_id: int
    title: str
    text: str
    source_id: str = ""

    @property
    def full_text(self) -> str:
        return f"{self.title.strip()}\n{self.text}"

    def as_dict(self) -> dict:
        return {"doc_id": self.doc_id, "title": self.title, "text": self.text,
                "source_id": self.source_id}


@dataclass
class Question:
    qid: str
    ordinal: int
    question: str
    gold_doc_ids: list[int] = field(default_factory=list)
    gold_answers: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "qid": self.qid,
            "ordinal": self.ordinal,
            "question": self.question,
            "gold_doc_ids": list(self.gold_doc_ids),
            "gold_answers": list(self.gold_answers),
        }


@dataclass
class DatasetBundle:
    name: str
    kind: str
    documents: list[Document]
    questions: list[Question]
    stats: dict

    def document_text(self, doc_id: int) -> str:
        return self.documents[doc_id].full_text


# ------------------------------------------------------------------ normalization


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(_as_text(item) for item in value)
    return str(value)


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [item for item in (_as_text(entry) for entry in value) if item]
    return [_as_text(value)]


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _normalized_key(title: str, text: str) -> str:
    return f"{title.strip()}\n{text.strip()}"


# ------------------------------------------------------------------------ corpus


def load_corpus(path: str | Path) -> tuple[list[Document], dict[str, int], dict[str, int]]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: corpus must be a JSON list")
    documents: list[Document] = []
    exact: dict[str, int] = {}
    normalized: dict[str, int] = {}
    for source_index, row in enumerate(rows):
        title = _as_text(row.get("title"))
        text = _as_text(row.get("text"))
        if text is None:
            text = ""
        full = f"{title.strip()}\n{text}"
        if full in exact:
            continue
        doc_id = len(documents)
        exact[full] = doc_id
        normalized.setdefault(_normalized_key(title, text), doc_id)
        documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                text=text,
                source_id=str(row.get("idx", row.get("id", source_index))),
            )
        )
    return documents, exact, normalized


def resolve_gold_ids(
    texts: Sequence[str],
    exact: dict[str, int],
    normalized: dict[str, int],
) -> tuple[list[int], int]:
    ids: list[int] = []
    missing = 0
    for text in texts:
        doc_id = exact.get(text)
        if doc_id is None:
            title, _, body = text.partition("\n")
            doc_id = normalized.get(_normalized_key(title, body))
        if doc_id is None:
            missing += 1
            continue
        if doc_id not in ids:
            ids.append(doc_id)
    return ids, missing


# --------------------------------------------------------------------- questions


def _musique_gold(sample: dict) -> list[str]:
    return [
        f"{paragraph['title']}\n{paragraph.get('paragraph_text') or paragraph.get('text') or ''}"
        for paragraph in sample.get("paragraphs", [])
        if paragraph.get("is_supporting")
    ]


def _multi_hop_gold(sample: dict, kind: str) -> list[str]:
    titles = {fact[0] for fact in sample.get("supporting_facts", [])}
    separator = _JOIN_SEPARATOR.get(kind, " ")
    return [
        f"{title}\n{separator.join(_as_text(sentence) for sentence in sentences)}"
        for title, sentences in sample.get("context", [])
        if title in titles
    ]


def _answers(sample: dict, kind: str) -> list[str]:
    if kind == "narrativeqa":
        return _unique(_as_list(sample.get("answer") or sample.get("answers")))
    answers = _as_list(sample.get("answer") or sample.get("answers"))
    answers.extend(_as_list(sample.get("answer_aliases")))
    answers.extend(_as_list(sample.get("aliases")))
    return _unique(answers)


def _qid(sample: dict, index: int) -> str:
    for key in ("_id", "id", "qid", "question_id"):
        value = sample.get(key)
        if value not in (None, ""):
            return str(value)
    return f"q{index}"


def load_questions(
    path: str | Path,
    kind: str,
    exact: dict[str, int],
    normalized: dict[str, int],
) -> tuple[list[Question], dict]:
    samples = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(samples, list):
        raise ValueError(f"{path}: questions must be a JSON list")
    questions: list[Question] = []
    seen: set[str] = set()
    gold_sizes: Counter[int] = Counter()
    missing_total = 0
    missing_questions = 0
    for index, sample in enumerate(samples):
        qid = _qid(sample, index)
        if qid in seen:
            qid = f"{qid}#{index}"
        seen.add(qid)

        if kind == "musique":
            gold_texts = _musique_gold(sample)
        elif kind in ("2wikimultihopqa", "2wiki", "hotpotqa"):
            gold_texts = _multi_hop_gold(sample, kind)
        elif kind == "narrativeqa":
            gold_texts = []  # the subset ships no source labels
        else:
            raise ValueError(f"unsupported dataset kind: {kind}")

        gold_ids, missing = resolve_gold_ids(gold_texts, exact, normalized)
        missing_total += missing
        if missing:
            missing_questions += 1
        gold_sizes[len(gold_ids)] += 1

        extra: dict[str, Any] = {}
        if kind == "narrativeqa":
            document = sample.get("document") or {}
            extra = {
                "document_id": document.get("id"),
                "kind": document.get("kind"),
                "summary": (document.get("summary") or {}).get("text"),
            }

        questions.append(
            Question(
                qid=qid,
                ordinal=index,
                question=_as_text(sample.get("question")).strip(),
                gold_doc_ids=gold_ids,
                gold_answers=_answers(sample, kind),
                extra=extra,
            )
        )
    stats = {
        "questions": len(questions),
        "gold_per_question": dict(sorted(gold_sizes.items())),
        "gold_text_missing": missing_total,
        "questions_with_missing_gold": missing_questions,
        "without_gold": sum(1 for question in questions if not question.gold_doc_ids),
    }
    return questions, stats


# ------------------------------------------------------------------------ bundle


def load_bundle(spec: dict) -> DatasetBundle:
    """Load one dataset from a normalized spec (paths already absolute)."""
    name = spec["name"]
    kind = spec.get("kind", name)
    documents, exact, normalized = load_corpus(spec["corpus"])
    questions, stats = load_questions(spec["questions"], kind, exact, normalized)
    stats.update(
        {
            "name": name,
            "kind": kind,
            "corpus_rows": len(documents),
            "corpus_path": spec["corpus"],
            "questions_path": spec["questions"],
        }
    )
    return DatasetBundle(name=name, kind=kind, documents=documents, questions=questions, stats=stats)


def specs_from_config(config) -> list[dict]:
    """Resolve the ``datasets:`` mapping of pipeline.yaml into worker specs."""
    block = config.section("datasets")
    if not block:
        raise ValueError("configuration has no datasets")
    specs: list[dict] = []
    reserved = {"kind", "questions", "corpus", "reader_top_k", "retrieval_metrics"}
    for name, options in block.items():
        if not isinstance(options, dict):
            options = {}
        kind = options.get("kind", name)
        questions = config.path(options.get("questions", f"datasets/{name}.json"))
        corpus = config.path(options.get("corpus", f"datasets/{name}_corpus.json"))
        specs.append(
            {
                "name": name,
                "kind": kind,
                "questions": str(questions),
                "corpus": str(corpus),
                "reader_top_k": int(options.get("reader_top_k", 10)),
                "retrieval_metrics": bool(options.get("retrieval_metrics", kind != "narrativeqa")),
                # Anything else (e.g. a per-dataset prompt set) rides along for the
                # baseline workers; the pipeline itself never reads it.
                "options": {key: value for key, value in options.items() if key not in reserved},
            }
        )
    return specs
