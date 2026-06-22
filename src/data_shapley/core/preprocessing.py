"""
问答对 JSON → Shapley 评估用 chat 样本的预处理与路径解析（自包含，不依赖 shap/ 下旧脚本）。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import torch


def dtype_from_name(name: str) -> torch.dtype:
    """将字符串精度名称映射为 torch dtype。"""
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[name]


def load_base_model_path(lora_path: str) -> str:
    """从 LoRA 的 adapter 配置中读取 base model 路径。"""
    adapter_cfg = os.path.join(lora_path, "adapter_config.json")
    with open(adapter_cfg, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    base_path = cfg["base_model_name_or_path"]
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"Base model path not found: {base_path}")
    return base_path


def load_lora_configs(lora_path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """读取 LoRA 目录下的 args.json 与 adapter_config.json。"""
    args_path = os.path.join(lora_path, "args.json")
    adapter_path = os.path.join(lora_path, "adapter_config.json")
    lora_args: Dict[str, Any] = {}
    adapter_cfg: Dict[str, Any] = {}
    if os.path.exists(args_path):
        with open(args_path, "r", encoding="utf-8") as f:
            lora_args = json.load(f)
    if os.path.exists(adapter_path):
        with open(adapter_path, "r", encoding="utf-8") as f:
            adapter_cfg = json.load(f)
    return lora_args, adapter_cfg


def resolve_path_from_lora_root(lora_path: str, maybe_rel_path: str) -> str:
    """将相对路径解析为绝对路径，按常见候选位置依次尝试。"""
    if os.path.isabs(maybe_rel_path):
        return maybe_rel_path
    lora_root = os.path.abspath(lora_path)
    project_root = os.path.abspath(os.path.join(lora_root, "..", "..", "..", ".."))
    candidates = [
        os.path.join(lora_root, maybe_rel_path),
        os.path.join(os.path.dirname(lora_root), maybe_rel_path),
        os.path.join(os.path.dirname(os.path.dirname(lora_root)), maybe_rel_path),
        os.path.join(project_root, maybe_rel_path),
        os.path.join(os.getcwd(), maybe_rel_path),
    ]
    if "Data/" in maybe_rel_path:
        data_suffix = maybe_rel_path.split("Data/", 1)[1]
        candidates.append(os.path.join(project_root, "Data", data_suffix))
    for cand in candidates:
        abs_cand = os.path.abspath(cand)
        if os.path.exists(abs_cand):
            return abs_cand
    # 全部候选不存在时，返回一个基于 project_root 的兜底绝对路径。
    return os.path.abspath(os.path.join(project_root, maybe_rel_path))


def infer_proj_layers(adapter_cfg: Dict[str, Any]) -> str:
    """根据 LoRA target_modules 推断 proj_layers 配置字符串。"""
    target_modules = adapter_cfg.get("target_modules") or []
    if not target_modules:
        return (
            "q_proj.base_layer,k_proj.base_layer,v_proj.base_layer,o_proj.base_layer,"
            "gate_proj.base_layer,up_proj.base_layer,down_proj.base_layer"
        )
    return ",".join(f"{m}.base_layer" for m in target_modules)


def resolve_runtime_config(args: Any) -> Tuple[Any, Dict[str, str], Dict[str, Any], Dict[str, Any]]:
    """
    从 LoRA 目录的 args.json / adapter_config.json 补全未通过 CLI 指定的路径与超参。
    若 args 含 ``proj_layers`` 且为 None，则从 adapter 推断（供其他工具兼容）。
    """
    source: Dict[str, str] = {}
    lora_args, adapter_cfg = load_lora_configs(args.lora_path)

    if args.reasoning_train_json is None:
        datasets = lora_args.get("dataset") or []
        if datasets:
            args.reasoning_train_json = resolve_path_from_lora_root(args.lora_path, datasets[0])
            source["reasoning_train_json"] = "LoRA args.json: dataset[0]"
        else:
            raise ValueError("--reasoning_train_json 未提供，且在 LoRA args.json 中未找到 dataset 字段。")
    else:
        source["reasoning_train_json"] = "CLI"

    if args.model_dtype is None:
        args.model_dtype = lora_args.get("torch_dtype", "bfloat16")
        source["model_dtype"] = "LoRA args.json: torch_dtype (fallback=bfloat16)"
    else:
        source["model_dtype"] = "CLI"

    if args.max_length is None:
        args.max_length = int(lora_args.get("max_length", 1024))
        source["max_length"] = "LoRA args.json: max_length (fallback=1024)"
    else:
        source["max_length"] = "CLI"

    if getattr(args, "batch_size", None) is None:
        args.batch_size = int(lora_args.get("per_device_eval_batch_size", 1))
        source["batch_size"] = "LoRA args.json: per_device_eval_batch_size (fallback=1)"
    else:
        source["batch_size"] = "CLI"

    if hasattr(args, "proj_layers") and getattr(args, "proj_layers", None) is None:
        args.proj_layers = infer_proj_layers(adapter_cfg)
        source["proj_layers"] = "LoRA adapter_config.json: target_modules"
    elif hasattr(args, "proj_layers"):
        source["proj_layers"] = "CLI"

    return args, source, lora_args, adapter_cfg


def _extract_user_assistant_messages(sample: Dict[str, Any]) -> List[Dict[str, str]]:
    """从样本中抽取 user/assistant 对话轮次（保留原始问答内容）。"""
    messages = sample.get("messages")
    if not isinstance(messages, list):
        messages = []

    chat_messages: List[Dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            chat_messages.append({"role": role, "content": content.strip()})

    has_user = any(m["role"] == "user" for m in chat_messages)
    has_assistant = any(m["role"] == "assistant" for m in chat_messages)
    if has_user and not has_assistant:
        assistant_text = sample.get("selected_response")
        if isinstance(assistant_text, str) and assistant_text.strip():
            chat_messages.append({"role": "assistant", "content": assistant_text.strip()})

    return chat_messages


def build_chat_inputs(data: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """将问答对数据集转换为 Shapley 评估用的 chat 样本，并统计跳过原因。"""
    built: List[Dict[str, Any]] = []
    skipped = {
        "missing_messages": 0,
        "missing_user": 0,
        "missing_assistant": 0,
    }

    for idx, sample in enumerate(data):
        if not isinstance(sample, dict):
            skipped["missing_messages"] += 1
            continue

        chat_messages = _extract_user_assistant_messages(sample)
        if not chat_messages:
            skipped["missing_messages"] += 1
            continue
        if not any(m["role"] == "user" for m in chat_messages):
            skipped["missing_user"] += 1
            continue
        if not any(m["role"] == "assistant" for m in chat_messages):
            skipped["missing_assistant"] += 1
            continue

        try:
            source_index = int(sample.get("source_index", idx))
        except (TypeError, ValueError):
            source_index = idx
        built.append(
            {
                "source_index": source_index,
                "messages": chat_messages,
            }
        )
    return built, skipped


# 向后兼容旧名称
build_rating_inputs = build_chat_inputs


def _build_chat_ids(
    tokenizer,
    messages: List[Dict[str, str]],
    max_length: int,
    add_generation_prompt: bool,
) -> torch.Tensor:
    """调用 chat_template，将消息编码为 token ids。"""
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return ids.squeeze(0)


def build_input_ids_and_labels(
    tokenizer,
    messages: List[Dict[str, str]],
    max_length: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    构造 input_ids 与 labels：
    - 仅监督最后一条 assistant 回复
    - prompt 部分 labels 置为 -100
    """
    input_ids = _build_chat_ids(
        tokenizer=tokenizer,
        messages=messages,
        max_length=max_length,
        add_generation_prompt=False,
    )
    labels = torch.full_like(input_ids, -100)
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        labels.copy_(input_ids)
        return input_ids, labels

    prompt_messages = messages[:-1]
    prompt_candidates: List[torch.Tensor] = [
        _build_chat_ids(
            tokenizer=tokenizer,
            messages=prompt_messages,
            max_length=max_length,
            add_generation_prompt=True,
        ),
        _build_chat_ids(
            tokenizer=tokenizer,
            messages=prompt_messages,
            max_length=max_length,
            add_generation_prompt=False,
        ),
    ]
    prompt_len = 0
    for cand in prompt_candidates:
        n = int(cand.shape[0])
        if n <= int(input_ids.shape[0]) and torch.equal(input_ids[:n], cand):
            prompt_len = max(prompt_len, n)
    labels[prompt_len:] = input_ids[prompt_len:]
    return input_ids, labels


def collate_batch(
    tokenizer,
    samples: List[Dict[str, Any]],
    max_length: int,
    device: torch.device,
):
    """将样本列表动态 padding 成一个 batch，并同步构造 labels 与 attention_mask。"""
    encoded = [build_input_ids_and_labels(tokenizer, s["messages"], max_length) for s in samples]
    ids_list = [x[0] for x in encoded]
    labels_list = [x[1] for x in encoded]
    max_len = max(x.shape[0] for x in ids_list)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    input_ids = torch.full((len(ids_list), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(ids_list), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(ids_list), max_len), dtype=torch.long)

    for i, seq in enumerate(ids_list):
        seq_len = seq.shape[0]
        input_ids[i, :seq_len] = seq
        labels[i, :seq_len] = labels_list[i]
        attention_mask[i, :seq_len] = 1

    return input_ids.to(device), labels.to(device), attention_mask.to(device)
