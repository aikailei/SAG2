"""Regression tests for the GraphRAG subprocess worker's ID mapping."""

import pandas as pd

from agentic_sensitivity.workers.graphrag_worker import _text_unit_map


def _write_text_units(root, document_ids):
    output = root / "output"
    output.mkdir()
    frame = pd.DataFrame(
        {
            "id": [f"unit-{position}" for position in range(len(document_ids))],
            "human_readable_id": list(range(1, len(document_ids) + 1)),
            "text": [f"text {position}" for position in range(len(document_ids))],
            "document_ids": document_ids,
        }
    )
    frame.to_parquet(output / "text_units.parquet")


def test_text_unit_map_keys_on_the_displayed_row_position(tmp_path):
    """The Sources table prints short_id = row position, not human_readable_id.

    On a GraphRAG index human_readable_id is position + 1, so keying the map on
    it (the old bug) hands back the previous corpus document for every passage.
    """
    _write_text_units(tmp_path, [["10"], ["11"], ["12"]])

    mapping = _text_unit_map(tmp_path)

    assert mapping == {"0": 10, "1": 11, "2": 12}


def test_text_unit_map_keeps_positions_when_a_row_has_no_documents(tmp_path):
    _write_text_units(tmp_path, [["10"], [], ["12"]])

    mapping = _text_unit_map(tmp_path)

    assert mapping == {"0": 10, "2": 12}


def test_text_unit_map_accepts_a_single_document_id_string(tmp_path):
    _write_text_units(tmp_path, ["7", "8"])

    mapping = _text_unit_map(tmp_path)

    assert mapping == {"0": 7, "1": 8}
