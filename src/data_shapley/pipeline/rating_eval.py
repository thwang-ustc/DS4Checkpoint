"""Rating Eval 完整流水线。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from ..data.io import copy_with_index, detect_format, resolve_output_paths, save_dataset
from ..data.normalize import strip_source_index
from ..data.selectors import apply_select_func
from ..evaluation.checkpoint import run_fixed_checkpoint_shapley
from .config import RatingEvalConfig, RatingEvalResult


def _default_result_dir(data_copy_index_path: str) -> str:
    parent = Path(data_copy_index_path).resolve().parent
    return str(parent / "shapley_eval_result")


def run_rating_eval_pipeline(config: RatingEvalConfig) -> RatingEvalResult:
    """
    完整工具链：
    1. 原始数据增加 source_index 并保存副本
    2. 固定 checkpoint 计算 Data Shapley 分数
    3. 按 data_select_func 筛选数据
    4. 输出含编号 / 不含编号两份数据
    """
    result_dir = config.result_dir or _default_result_dir(config.data_copy_index_path)
    os.makedirs(result_dir, exist_ok=True)

    indexed_path = os.path.abspath(config.data_copy_index_path)
    indexed_records = copy_with_index(config.data_path, indexed_path)
    total_count = len(indexed_records)

    shapley_input_path = indexed_path
    if detect_format(indexed_path) == "jsonl":
        shapley_input_path = os.path.join(result_dir, "indexed_for_shapley.json")
        save_dataset(indexed_records, shapley_input_path, fmt="json")

    score_path = config.shapley_score_path or os.path.join(result_dir, "checkpoint_data_shapley.jsonl")
    if not config.skip_shapley:
        score_path = run_fixed_checkpoint_shapley(
            model_path=config.model_path,
            adapter_path=config.adapter_path,
            data_path=shapley_input_path,
            result_dir=result_dir,
            output_jsonl=score_path,
            device=config.device,
            max_samples=config.max_samples,
            max_length=config.max_length,
            model_dtype=config.model_dtype,
            grad_params=config.grad_params,
            val_sample_index=config.val_sample_index,
            exclude_val_from_train=config.exclude_val_from_train,
            learning_rate=config.learning_rate,
            second_order=config.second_order,
            ghost_first_order=config.ghost_first_order,
            ghost_batch_size=config.ghost_batch_size,
            interaction_scope=config.interaction_scope,
            sort_by=config.sort_by,
            extra_args=config.shapley_extra_args,
        )
    elif not os.path.exists(score_path):
        raise FileNotFoundError(
            f"skip_shapley=True but score file not found: {score_path}"
        )

    selected = apply_select_func(
        config.data_select_func,
        indexed_records,
        score_path,
        ratio=config.select_ratio,
        score_key=config.score_key,
    )

    out_indexed, out_plain = resolve_output_paths(config.data_output_path)
    out_fmt = detect_format(out_indexed)
    save_dataset(selected, out_indexed, fmt=out_fmt)
    save_dataset(strip_source_index(selected), out_plain, fmt=out_fmt)

    meta = {
        "timestamp": datetime.now().isoformat(),
        "model_path": os.path.abspath(config.model_path),
        "adapter_path": os.path.abspath(config.adapter_path),
        "data_path": os.path.abspath(config.data_path),
        "data_copy_index_path": indexed_path,
        "data_select_func": config.data_select_func,
        "select_ratio": config.select_ratio,
        "score_key": config.score_key,
        "shapley_score_path": os.path.abspath(score_path),
        "data_output_indexed_path": os.path.abspath(out_indexed),
        "data_output_plain_path": os.path.abspath(out_plain),
        "total_count": total_count,
        "selected_count": len(selected),
    }
    run_config_path = os.path.join(result_dir, "rating_eval_pipeline.run_config.json")
    with open(run_config_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[DONE] indexed data copy: {indexed_path}")
    print(f"[DONE] shapley scores: {score_path}")
    print(f"[DONE] selected indexed: {out_indexed} ({len(selected)}/{total_count})")
    print(f"[DONE] selected plain: {out_plain}")
    print(f"[DONE] run config: {run_config_path}")

    return RatingEvalResult(
        data_copy_index_path=indexed_path,
        shapley_score_path=os.path.abspath(score_path),
        data_output_indexed_path=os.path.abspath(out_indexed),
        data_output_plain_path=os.path.abspath(out_plain),
        selected_count=len(selected),
        total_count=total_count,
        run_config_path=run_config_path,
        meta=meta,
    )
