"""NarrativeQA 只做输入适配：没有 gold 证据段落，身份用行号。"""

import json

from benchmark.datasets.benchmark_data import DatasetLoader


def test_narrativeqa_records_use_row_index_ids(tmp_path):
    rows = [
        {
            "question": "Who is Mary?",
            "answer": ["A crossword writer.", "A puzzle writer."],
            "document": {"id": "doc-a", "summary": {"text": "Mary writes crosswords."}},
        },
        {
            "question": "Who is Steve?",
            "answer": ["A cameraman."],
            "document": {"id": "doc-b", "summary": {"text": "Steve films the news."}},
        },
    ]
    corpus = [
        {"idx": "doc-a_0", "title": "All About Steve", "text": "Mary writes crosswords."}
    ]
    (tmp_path / "narrativeqa.json").write_text(json.dumps(rows))
    (tmp_path / "narrativeqa_corpus.json").write_text(json.dumps(corpus))

    loader = DatasetLoader("narrativeqa", str(tmp_path))
    records = loader.get_question_records()

    assert [row["id"] for row in records] == ["narrativeqa-0000", "narrativeqa-0001"]
    assert [row["gold_docs"] for row in records] == [[], []]
    assert records[0]["gold_answers"] == ["A crossword writer.", "A puzzle writer."]
    assert loader.get_docs() == ["All About Steve\nMary writes crosswords."]
