"""固定 checkpoint Shapley 评估入口。"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from ..core.checkpoint import run_fixed_checkpoint


def run_fixed_checkpoint_shapley(
    *,
    model_path: str,
    adapter_path: str,
    data_path: str,
    result_dir: str,
    output_jsonl: Optional[str] = None,
    built_rating_input_json: Optional[str] = None,
    device: str = "cuda",
    max_samples: Optional[int] = None,
    max_length: Optional[int] = None,
    model_dtype: Optional[str] = None,
    grad_params: str = "lora",
    val_sample_index: int = 0,
    exclude_val_from_train: bool = True,
    learning_rate: Optional[float] = None,
    second_order: bool = True,
    ghost_first_order: bool = True,
    ghost_batch_size: int = 16,
    interaction_scope: str = "all_scored",
    sort_by: str = "contribution_score",
    extra_args: Optional[Dict[str, Any]] = None,
) -> str:
    """在固定 checkpoint 上计算 Data Shapley 分数，返回 output_jsonl 路径。"""
    kwargs: Dict[str, Any] = dict(
        lora_path=os.path.abspath(adapter_path),
        base_model_path=os.path.abspath(model_path),
        reasoning_train_json=os.path.abspath(data_path),
        result_dir=os.path.abspath(result_dir),
        built_rating_input_json=built_rating_input_json,
        output_jsonl=output_jsonl,
        device=device,
        max_samples=max_samples,
        max_length=max_length,
        model_dtype=model_dtype,
        grad_params=grad_params,
        val_sample_index=val_sample_index,
        exclude_val_from_train=exclude_val_from_train,
        learning_rate=learning_rate,
        second_order=second_order,
        ghost_first_order=ghost_first_order,
        ghost_batch_size=ghost_batch_size,
        interaction_scope=interaction_scope,
        sort_by=sort_by,
    )
    if extra_args:
        kwargs.update(extra_args)
    return run_fixed_checkpoint(**kwargs)
