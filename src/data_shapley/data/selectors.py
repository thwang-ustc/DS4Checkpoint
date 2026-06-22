"""Data Shapley 分数驱动的数据筛选策略。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Set


ScoreRow = Dict[str, Any]
DataRecord = Dict[str, Any]
SelectFunc = Callable[..., List[DataRecord]]


def load_score_rows(score_path: str | Path, score_key: str = "contribution_score") -> List[ScoreRow]:
    """读取 Shapley 分数 JSONL。"""
    path = Path(score_path)
    rows: List[ScoreRow] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid score JSONL at {path}:{line_no}: {exc}") from exc
            if score_key not in obj:
                continue
            rows.append(obj)
    if not rows:
        raise ValueError(f"No score rows with key '{score_key}' found in {path}")
    return rows


def _index_key_map(records: List[DataRecord]) -> Dict[int, DataRecord]:
    mapping: Dict[int, DataRecord] = {}
    for i, rec in enumerate(records):
        idx = rec.get("source_index", i)
        mapping[int(idx)] = rec
    return mapping


def select_by_ratio(
    records: List[DataRecord],
    score_rows: List[ScoreRow],
    *,
    ratio: float = 0.9,
    score_key: str = "contribution_score",
    index_key: str = "sample_index",
) -> List[DataRecord]:
    """按比例筛选：按 contribution_score 降序，保留前 ratio 比例样本。"""
    if not (0 < ratio <= 1):
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")

    sorted_rows = sorted(score_rows, key=lambda x: float(x[score_key]), reverse=True)
    keep_n = max(1, math.ceil(len(sorted_rows) * ratio))
    keep_indices: Set[int] = {int(r[index_key]) for r in sorted_rows[:keep_n]}

    by_index = _index_key_map(records)
    return [by_index[i] for i in sorted(keep_indices) if i in by_index]


def select_positive(
    records: List[DataRecord],
    score_rows: List[ScoreRow],
    *,
    score_key: str = "contribution_score",
    index_key: str = "sample_index",
) -> List[DataRecord]:
    """正负筛选：保留 contribution_score >= 0 的样本。"""
    keep_indices: Set[int] = {
        int(r[index_key]) for r in score_rows if float(r[score_key]) >= 0.0
    }
    by_index = _index_key_map(records)
    return [by_index[i] for i in sorted(keep_indices) if i in by_index]


def select_negative(
    records: List[DataRecord],
    score_rows: List[ScoreRow],
    *,
    score_key: str = "contribution_score",
    index_key: str = "sample_index",
) -> List[DataRecord]:
    """负贡献筛选：保留 contribution_score < 0 的样本（对 loss 降低有益）。"""
    keep_indices: Set[int] = {
        int(r[index_key]) for r in score_rows if float(r[score_key]) < 0.0
    }
    by_index = _index_key_map(records)
    return [by_index[i] for i in sorted(keep_indices) if i in by_index]


DATA_SELECT_FUNCS: Dict[str, SelectFunc] = {
    "select_by_ratio": select_by_ratio,
    "select_positive": select_positive,
    "select_negative": select_negative,
}

DEFAULT_SELECT_FUNC = "select_negative"


def get_select_func(name: str) -> SelectFunc:
    if name not in DATA_SELECT_FUNCS:
        available = ", ".join(sorted(DATA_SELECT_FUNCS))
        raise ValueError(f"Unknown data_select_func '{name}'. Available: {available}")
    return DATA_SELECT_FUNCS[name]


def apply_select_func(
    func_name: str,
    records: List[DataRecord],
    score_path: str | Path,
    *,
    ratio: float = 0.9,
    score_key: str = "contribution_score",
    index_key: str = "sample_index",
) -> List[DataRecord]:
    """加载分数并执行指定筛选策略。"""
    score_rows = load_score_rows(score_path, score_key=score_key)
    func = get_select_func(func_name)

    if func_name == "select_by_ratio":
        return func(
            records,
            score_rows,
            ratio=ratio,
            score_key=score_key,
            index_key=index_key,
        )
    return func(records, score_rows, score_key=score_key, index_key=index_key)
