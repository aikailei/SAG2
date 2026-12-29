"""Load the four paper QA datasets (musique, 2wikimultihopqa, hotpotqa, narrativeqa)."""

import json
from pathlib import Path

from sample_identity import index_unique_records


class DatasetLoader:
    def __init__(self, name, directory):
        self.name = name
        self.samples_path = Path(directory) / f"{name}.json"
        self.corpus_path = Path(directory) / f"{name}_corpus.json"

    def validate_source_pair(self):
        for path in (self.samples_path, self.corpus_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing dataset source: {path}")

    def load_corpus(self):
        return json.loads(self.corpus_path.read_text())

    def load_samples(self):
        return json.loads(self.samples_path.read_text())

    def get_docs(self):
        return list(
            dict.fromkeys(
                f"{row['title'].strip()}\n{row['text']}" for row in self.load_corpus()
            )
        )

    def get_question_records(self):
        samples = self.load_samples()
        if samples and "question" in samples[0] and "gold_docs" in samples[0]:
            records = []
            for sample in samples:
                record = {
                    "id": sample["id"],
                    "question": sample["question"].strip(),
                    "gold_docs": list(dict.fromkeys(sample["gold_docs"])),
                }
                if "gold_ids" in sample:
                    record["gold_ids"] = sample["gold_ids"]
                if "question_type" in sample:
                    record["question_type"] = sample["question_type"]
                records.append(record)
            index_unique_records(records, "id", f"{self.name} questions")
            return records
        records = []
        for sample in samples:
            if self.name == "narrativeqa":
                records.append(
                    {
                        "id": f"narrativeqa-{len(records):04d}",
                        "question": sample["question"].strip(),
                        "gold_docs": [],
                        "gold_answers": list(dict.fromkeys(sample["answer"])),
                    }
                )
                continue
            if self.name == "musique":
                gold = [
                    f"{p['title']}\n{p.get('paragraph_text') or p.get('text') or ''}"
                    for p in sample["paragraphs"]
                    if p["is_supporting"]
                ]
            else:
                titles = {fact[0] for fact in sample["supporting_facts"]}
                separator = "" if self.name == "hotpotqa" else " "
                gold = [
                    f"{title}\n{separator.join(sentences)}"
                    for title, sentences in sample["context"]
                    if title in titles
                ]
            records.append(
                {
                    "id": sample.get("_id", sample.get("id")),
                    "question": sample["question"].strip(),
                    "gold_docs": list(dict.fromkeys(gold)),
                }
            )
            if "answer" in sample:
                # Reader/EM/F1 后处理使用；不影响 gold_docs/recall，也不进入 SAG2
                # 的决策模型请求。
                records[-1]["gold_answers"] = list(
                    dict.fromkeys(
                        [sample["answer"], *sample.get("answer_aliases", [])]
                    )
                )
        index_unique_records(records, "id", f"{self.name} questions")
        return records

