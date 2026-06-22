"""样本格式规范化与编号字段处理。"""

from __future__ import annotations

from typing import Any, Dict, List


def normalize_for_shapley(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    将常见原始格式规范化为 Shapley 评估可消费的问答对样本：
    - 补齐 user/assistant messages
    - 若仅有 user，可用 selected_response 补全 assistant
    """
    out = dict(record)
    messages = out.get("messages")
    if not isinstance(messages, list):
        messages = []
        out["messages"] = messages

    has_user = any(isinstance(m, dict) and m.get("role") == "user" for m in messages)
    has_assistant = any(isinstance(m, dict) and m.get("role") == "assistant" for m in messages)

    if has_user and not has_assistant:
        assistant_text = out.get("selected_response")
        if isinstance(assistant_text, str) and assistant_text.strip():
            messages.append({"role": "assistant", "content": assistant_text.strip()})

    return out


def add_source_index(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """为每条样本写入 source_index（保留已有编号）。"""
    indexed: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        item = normalize_for_shapley(rec)
        if "source_index" not in item:
            item["source_index"] = i
        indexed.append(item)
    return indexed


def strip_source_index(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """移除 source_index 字段，得到不含编号的副本。"""
    return [{k: v for k, v in rec.items() if k != "source_index"} for rec in records]
