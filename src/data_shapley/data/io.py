"""数据集读写与路径工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .normalize import add_source_index


def detect_format(path: str | Path) -> str:
    """根据扩展名判断 json / jsonl。"""
    suffix = Path(path).suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    raise ValueError(f"Unsupported data format: {path} (expected .json or .jsonl)")


def load_dataset(path: str | Path) -> Tuple[List[Dict[str, Any]], str]:
    """加载 JSON 数组或 JSONL 数据集。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    fmt = detect_format(path)
    records: List[Dict[str, Any]] = []
    if fmt == "json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"JSON file must contain a list: {path}")
        records = [dict(x) for x in data if isinstance(x, dict)]
    else:
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
                if isinstance(obj, dict):
                    records.append(dict(obj))
    return records, fmt


def save_dataset(
    records: List[Dict[str, Any]],
    path: str | Path,
    fmt: str | None = None,
) -> None:
    """保存为 JSON 或 JSONL。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out_fmt = fmt or detect_format(path)

    if out_fmt == "json":
        with path.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    else:
        with path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def resolve_output_paths(data_output_path: str | Path) -> Tuple[str, str]:
    """解析筛选结果的两份输出路径（含编号 / 不含编号）。"""
    p = Path(data_output_path)
    base = p.with_suffix("") if p.suffix.lower() == ".json" else p
    return str(base) + "_indexed.json", str(base) + "_plain.json"


def copy_with_index(
    data_path: str | Path,
    data_copy_index_path: str | Path,
) -> List[Dict[str, Any]]:
    """读取原始数据、增加编号并保存副本。"""
    records, fmt = load_dataset(data_path)
    indexed = add_source_index(records)
    save_dataset(indexed, data_copy_index_path, fmt=fmt)
    return indexed
