#!/usr/bin/env python3
"""Data Shapley — 命令行入口。"""

from __future__ import annotations

import argparse
import sys

from .data.selectors import DATA_SELECT_FUNCS, DEFAULT_SELECT_FUNC
from .pipeline import RatingEvalConfig, run_rating_eval_pipeline


def build_parser() -> argparse.ArgumentParser:
    available = ", ".join(sorted(DATA_SELECT_FUNCS))
    parser = argparse.ArgumentParser(
        description=(
            "Data Shapley rating eval for checkpoint: "
            "index data -> fixed-checkpoint Shapley -> filter -> export."
        )
    )
    parser.add_argument("--model_path", required=True, help="基础模型路径")
    parser.add_argument("--adapter_path", required=True, help="LoRA 适配器路径")
    parser.add_argument("--data_path", required=True, help="原始数据路径 (.json / .jsonl)")
    parser.add_argument(
        "--data_copy_index_path",
        required=True,
        help="增加 source_index 后的数据副本输出路径",
    )
    parser.add_argument(
        "--data_select_func",
        default=DEFAULT_SELECT_FUNC,
        choices=sorted(DATA_SELECT_FUNCS),
        help=f"数据筛选策略（可选: {available}）",
    )
    parser.add_argument(
        "--data_output_path",
        required=True,
        help="筛选后数据输出基路径（将生成 *_indexed.json 与 *_plain.json）",
    )
    parser.add_argument("--select_ratio", type=float, default=0.9)
    parser.add_argument("--result_dir", default=None)
    parser.add_argument("--shapley_score_path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--model_dtype", default=None)
    parser.add_argument("--grad_params", default="lora", choices=["lora", "all"])
    parser.add_argument("--val_sample_index", type=int, default=0)
    parser.add_argument(
        "--exclude_val_from_train",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--second_order", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ghost_first_order", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ghost_batch_size", type=int, default=16)
    parser.add_argument(
        "--interaction_scope",
        default="all_scored",
        choices=["batch_like", "all_scored"],
    )
    parser.add_argument("--sort_by", default="contribution_score")
    parser.add_argument("--score_key", default="contribution_score")
    parser.add_argument("--skip_shapley", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = RatingEvalConfig(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        data_path=args.data_path,
        data_copy_index_path=args.data_copy_index_path,
        data_output_path=args.data_output_path,
        data_select_func=args.data_select_func,
        select_ratio=args.select_ratio,
        result_dir=args.result_dir,
        shapley_score_path=args.shapley_score_path,
        device=args.device,
        max_samples=args.max_samples,
        max_length=args.max_length,
        model_dtype=args.model_dtype,
        grad_params=args.grad_params,
        val_sample_index=args.val_sample_index,
        exclude_val_from_train=args.exclude_val_from_train,
        learning_rate=args.learning_rate,
        second_order=args.second_order,
        ghost_first_order=args.ghost_first_order,
        ghost_batch_size=args.ghost_batch_size,
        interaction_scope=args.interaction_scope,
        sort_by=args.sort_by,
        score_key=args.score_key,
        skip_shapley=args.skip_shapley,
    )
    run_rating_eval_pipeline(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
