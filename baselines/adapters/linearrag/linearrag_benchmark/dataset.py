"""把 SAG2 的 MuSiQue/2Wiki/HotpotQA 语料转成 LinearRAG 的 dataset 目录。

产物（`dataset/<name>/`）：

- `corpus.json`   [{"id": i, "title": ..., "text": ...}, ...]，顺序即语料行号
- `chunks.json`   ["{title}\\n{text}", ...]，上游 `run.py` 直接消费的格式
- `questions.json`[{"id", "question", "answer", "gold_docs", "gold_answers"}, ...]

注意：`serve.py` / `engine.py` 会用 `f"{row_index}:{chunk}"` 作为 LinearRAG 的
passage 文本（上游 `add_adjacent_passage_edges` 依赖这个前缀做相邻段落连边），
所以 `chunks.json` 里不要自带行号前缀。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _full_doc(row: dict) -> str:
    return f"{row['title'].strip()}\n{row['text']}"


def convert(
    dataset: str, dataset_root: Path, output_root: Path, *, chunks_path: Path | None = None
) -> Path:
    corpus_path = dataset_root / f"{dataset}_corpus.json"
    questions_path = dataset_root / f"{dataset}.json"
    if not corpus_path.is_file() or not questions_path.is_file():
        raise FileNotFoundError(
            f"缺少 {corpus_path} 或 {questions_path}；先把 SAG2 数据下载/放到 dataset 目录"
        )
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    raw_questions = json.loads(questions_path.read_text(encoding="utf-8"))

    rows = [
        {"id": index, "title": row.get("title", ""), "text": row.get("text", "")}
        for index, row in enumerate(corpus)
    ]
    chunks = [row["text"] if not row["title"] else f"{row['title']}\n{row['text']}" for row in rows]

    questions = []
    for sample in raw_questions:
        answers = []
        # MuSiQue 的上游字段；2Wiki/HotpotQA 用 answer。
        for key in ("answer", "answer_aliases"):
            value = sample.get(key)
            if isinstance(value, str):
                answers.append(value)
            elif isinstance(value, list):
                answers.extend(str(item) for item in value)
        if "paragraphs" in sample:
            gold = [
                f"{p['title']}\n{p.get('paragraph_text') or p.get('text') or ''}"
                for p in sample["paragraphs"]
                if p.get("is_supporting")
            ]
        elif "supporting_facts" in sample and "context" in sample:
            # HotpotQA / 2WikiMultiHopQA 的上游格式；与 sag2/benchmark_data.py 同规则。
            titles = {fact[0] for fact in sample["supporting_facts"]}
            separator = "" if dataset == "hotpotqa" else " "
            gold = [
                f"{title}\n{separator.join(sentences)}"
                for title, sentences in sample["context"]
                if title in titles
            ]
        else:
            gold = list(sample.get("gold_docs") or [])
        questions.append(
            {
                "id": sample.get("id", sample.get("_id")),
                "question": sample["question"].strip(),
                "answer": answers[0] if answers else "",
                "gold_answers": list(dict.fromkeys(answers)),
                "gold_docs": list(dict.fromkeys(gold)),
            }
        )

    target = output_root / dataset
    target.mkdir(parents=True, exist_ok=True)
    (target / "corpus.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    chunks_path = chunks_path or target / "chunks.json"
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )
    (target / "questions.json").write_text(
        json.dumps(questions, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"[convert] {dataset}: {len(rows)} passages / {len(questions)} questions -> {target}",
        flush=True,
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "dataset")
    args = parser.parse_args()
    convert(args.dataset, args.dataset_root, args.output_root)


if __name__ == "__main__":
    main()
