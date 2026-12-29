"""Result tables (`table.csv`, `table.xlsx`, `table.md`) written next to each run."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .backends import METHOD_ORDER
from .xlsx import column_letter, write_workbook

AGENT_ORDER = ("agentic", "ircot")
AGENT_LABEL = {"agentic": "Agentic", "ircot": "IRCoT"}
METHOD_LABEL = {
    "bm25": "BM25",
    "bge": "BGE",
    "graphrag": "GraphRAG",
    "linearrag": "linearRAG",
    "sag2": "SAG2",
}
MAIN_COLUMNS = [
    "组",
    "检索方法",
    "R@2",
    "R@5",
    "R@10",
    "AE@10",
    "EM",
    "F1",
    "index total time",
    "index prompt token",
    "index complement token",
    "ave query time",
    "平均每题调用次数",
    "query prompt token",
    "query complement token",
    "jev prompt token",
    "jev cost($)",
    "失败题数",
]
DETAIL_COLUMNS = [
    "数据集",
    "组",
    "工具",
    "档位",
    "Agent 模型",
    "Reader 模型",
    "return_k",
    "rank_k",
    "题数",
    "失败题数",
    "Agent / IRCoT 作答失败题数",
    "R@1",
    "R@2",
    "R@5",
    "R@10",
    "AE@1",
    "AE@2",
    "AE@5",
    "AE@10",
    "Hit@10",
    "nDCG@10",
    "EM",
    "F1",
    "建库时间 s",
    "建库 $",
    "整批墙钟 s",
    "每题耗时 s/题",
    "中位耗时 s/题",
    "P90 耗时 s/题",
    "平均调用次数/题",
    "总调用次数",
    "工具成本 $",
    "Agent LLM $",
    "Reader LLM $",
    "LLM $",
    "TOTAL COST $",
    "工具请求数",
    "工具输入 tokens",
    "工具输出 tokens",
    "Agent 请求数",
    "Agent 输入 tokens",
    "Agent 输出 tokens",
    "Reader 请求数",
    "Reader 输入 tokens",
    "Reader 输出 tokens",
    "建库输入 tokens",
    "建库输出 tokens",
    "建库 embedding tokens",
]


def _percent(value: Any) -> Any:
    if value is None:
        return ""
    return round(float(value) * 100, 2)


def _number(value: Any, digits: int = 3) -> Any:
    if value is None:
        return ""
    return round(float(value), digits)


def _model(summary: dict, service: str) -> str | None:
    return ((summary.get("config") or {}).get(service) or {}).get("model")


def _index_tokens(summary: dict) -> tuple[int | None, int | None]:
    if summary.get("method") in {"bm25", "bge", "sag2"}:
        return 0, 0
    build_usage = (summary.get("build") or {}).get("usage") or {}
    return build_usage.get("chat_input_tokens"), build_usage.get("chat_output_tokens")


def _query_tokens(*usages: dict, direction: str) -> int | None:
    """Sum one direction over several services; blank when any request failed to report."""
    total = 0
    for usage in usages:
        if usage.get(f"unreported_{direction}_requests"):
            return None
        total += usage.get(f"{direction}_tokens") or 0
    return total


def main_row(
    summary: dict, include_dataset: bool, include_preset: bool, include_model: bool = False
) -> list[Any]:
    metrics = summary.get("metrics") or {}
    build = summary.get("build") or {}
    timing = summary.get("timing") or {}
    calls = summary.get("calls") or {}
    usage = summary.get("usage") or {}
    llm = usage.get("llm") or {}
    reader = usage.get("reader") or {}
    jev = usage.get("jev", usage.get("tool")) or {}
    index_prompt, index_completion = _index_tokens(summary)
    uses_jev = summary.get("method") == "sag2"
    row: list[Any] = []
    if include_dataset:
        row.append(summary.get("dataset"))
    row.extend(
        [
            AGENT_LABEL.get(summary.get("agent"), summary.get("agent")),
            METHOD_LABEL.get(summary.get("method"), summary.get("method")),
        ]
    )
    if include_preset:
        row.append(summary.get("preset"))
    if include_model:
        row.append(_model(summary, "llm"))
    row.extend(
        [
            _percent(metrics.get("R@2")),
            _percent(metrics.get("R@5")),
            _percent(metrics.get("R@10")),
            _percent(metrics.get("AE@10")),
            _percent(metrics.get("EM")),
            _percent(metrics.get("F1")),
            _number(build.get("seconds")),
            index_prompt,
            index_completion,
            _number(timing.get("mean_question_seconds")),
            _number(calls.get("mean_per_question")),
            _query_tokens(llm, reader, direction="input"),
            _query_tokens(llm, reader, direction="output"),
            _query_tokens(jev, direction="input") if uses_jev else 0,
            None if uses_jev else 0,
            summary.get("failures"),
        ]
    )
    return row


def detail_row(summary: dict) -> list[Any]:
    metrics = summary.get("metrics") or {}
    build = summary.get("build") or {}
    timing = summary.get("timing") or {}
    calls = summary.get("calls") or {}
    cost = summary.get("cost") or {}
    usage = summary.get("usage") or {}
    tool = usage.get("tool") or {}
    llm = usage.get("llm") or {}
    reader = usage.get("reader") or {}
    build_usage = build.get("usage") or {}
    return [
        summary.get("dataset"),
        AGENT_LABEL.get(summary.get("agent"), summary.get("agent")),
        METHOD_LABEL.get(summary.get("method"), summary.get("method")),
        summary.get("preset"),
        _model(summary, "llm"),
        _model(summary, "reader"),
        summary.get("return_k"),
        summary.get("rank_k"),
        summary.get("question_count"),
        summary.get("failures"),
        summary.get("agent_failures"),
        _percent(metrics.get("R@1")),
        _percent(metrics.get("R@2")),
        _percent(metrics.get("R@5")),
        _percent(metrics.get("R@10")),
        _percent(metrics.get("AE@1")),
        _percent(metrics.get("AE@2")),
        _percent(metrics.get("AE@5")),
        _percent(metrics.get("AE@10")),
        _percent(metrics.get("Hit@10")),
        _percent(metrics.get("nDCG@10")),
        _percent(metrics.get("EM")),
        _percent(metrics.get("F1")),
        _number(build.get("seconds")),
        _number(build.get("cost_usd")),
        _number(timing.get("wall_seconds")),
        _number(timing.get("mean_question_seconds")),
        _number(timing.get("median_question_seconds")),
        _number(timing.get("p90_question_seconds")),
        _number(calls.get("mean_per_question")),
        calls.get("total"),
        _number(cost.get("tool_usd")),
        _number(cost.get("llm_agent_usd")),
        _number(cost.get("llm_reader_usd")),
        _number(cost.get("llm_usd")),
        _number(cost.get("total_usd")),
        tool.get("requests"),
        tool.get("input_tokens"),
        tool.get("output_tokens"),
        llm.get("requests"),
        llm.get("input_tokens"),
        llm.get("output_tokens"),
        reader.get("requests"),
        reader.get("input_tokens"),
        reader.get("output_tokens"),
        *_index_tokens(summary),
        build_usage.get("embed_tokens", build_usage.get("input_tokens"))
        if summary.get("method") == "bge"
        else build_usage.get("embed_tokens"),
    ]


def _sorted(summaries: list[dict]) -> list[dict]:
    def key(summary: dict):
        agent = AGENT_ORDER.index(summary["agent"]) if summary.get("agent") in AGENT_ORDER else 99
        method = (
            METHOD_ORDER.index(summary["method"])
            if summary.get("method") in METHOD_ORDER
            else 99
        )
        return (
            summary.get("dataset") or "",
            _model(summary, "llm") or "",
            summary.get("preset") or "",
            agent,
            method,
            summary.get("return_k", 0),
        )

    return sorted(summaries, key=key)


def write_report(output_root: Path, summaries: list[dict]) -> dict[str, str]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = _sorted(summaries)
    datasets = {summary.get("dataset") for summary in summaries}
    presets = {summary.get("preset") for summary in summaries}
    models = {_model(summary, "llm") for summary in summaries}
    include_dataset = len(datasets) > 1
    include_preset = len(presets) > 1
    include_model = len(models) > 1
    header = list(MAIN_COLUMNS)
    if include_dataset:
        header.insert(0, "数据集")
    identity_end = header.index("检索方法") + 1
    header[identity_end:identity_end] = [
        name for include, name in ((include_preset, "档位"), (include_model, "Agent 模型")) if include
    ]
    rows = [main_row(summary, include_dataset, include_preset, include_model) for summary in summaries]

    csv_path = output_root / "table.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

    markdown_path = output_root / "table.md"
    lines = ["| " + " | ".join(str(item) for item in header) + " |"]
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        lines.append("| " + " | ".join("" if item is None else str(item) for item in row) + " |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    groups = [
        ("效果指标", "R@2", "F1"),
        ("建库成本", "index total time", "index complement token"),
        ("检索成本", "ave query time", "jev cost($)"),
    ]
    group_row = [""] * len(header)
    merges = []
    for name, first, last in groups:
        start = header.index(first)
        end = header.index(last)
        group_row[start] = name
        merges.append(f"{column_letter(start)}1:{column_letter(end)}1")
    detail_rows = [DETAIL_COLUMNS] + [detail_row(summary) for summary in summaries]
    xlsx_path = write_workbook(
        output_root / "table.xlsx",
        {"table": [group_row, header, *rows], "details": detail_rows},
        merges={"table": merges},
    )
    return {
        "csv": str(csv_path),
        "markdown": str(markdown_path),
        "xlsx": str(xlsx_path),
    }
