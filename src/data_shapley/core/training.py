"""
训练循环内累积 In-Run Data Shapley：φ_z(U) ≈ ∑_t φ_z(U^(t))（论文式 (2) 与定理 3/4）。

每步：在权重 w_t 上先计算本 batch 的 φ 并累加到全局数组，再执行常规
forward(loss)→backward→optimizer.step()。

说明：二阶项每步需多次反传与 HVP，开销极大；默认仅开启一阶累积，可用
``--second_order`` 打开完整式 (3)。
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from . import preprocessing as prep
from .accumulation import (
    accumulate_in_run_shapley_for_batch,
    set_trainable_for_grad,
)
from .gradients import attribution_param_list


class IndexedBuiltDataset(Dataset):
    """仅使用 global_indices 对应的样本（如排除验证下标后的训练集）。"""

    def __init__(self, built_data: List[Dict[str, Any]], global_indices: List[int]):
        self.built_data = built_data
        self.global_indices = global_indices

    def __len__(self) -> int:
        return len(self.global_indices)

    def __getitem__(self, pos: int) -> Tuple[int, Dict[str, Any]]:
        g = self.global_indices[pos]
        return g, self.built_data[g]


def collate_indices_samples(
    batch: List[Tuple[int, Dict[str, Any]]],
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """DataLoader 的 collate_fn：拆出全局下标列表与样本列表。"""
    idxs = [b[0] for b in batch]
    samples = [b[1] for b in batch]
    return idxs, samples


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune Rating LoRA while accumulating In-Run Data Shapley ∑_t φ_z(U^(t))."
    )
    p.add_argument(
        "--lora_path",
        type=str,
        required=True,
        help="初始化 LoRA 权重（从此目录加载 adapter）。",
    )
    p.add_argument(
        "--reasoning_train_json",
        type=str,
        required=True,
        help="Reasoning 训练数据 JSON 路径",
    )
    p.add_argument(
        "--built_rating_input_json",
        type=str,
        default=None,
        help="预处理后 Rating 输入保存路径（默认写入 output_dir）",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="output/train_in_run_shapley_run",
    )
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--max_length", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--model_dtype", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_epochs", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument(
        "--grad_params",
        type=str,
        default="lora",
        choices=["lora", "all"],
    )
    p.add_argument("--val_sample_index", type=int, default=0)
    p.add_argument(
        "--exclude_val_from_train",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--second_order",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="每步计算式 (3) 二阶项（极慢、显存大）。默认仅一阶 ∑φ^(t)。",
    )
    p.add_argument(
        "--ghost_first_order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="一阶时使用 ghost 风格单次反传计算 batch 内 train-val 梯度点积。",
    )
    p.add_argument(
        "--shapley_every",
        type=int,
        default=1,
        help="每多少 optimizer step 累积一次 Shapley（>1 可减负）。",
    )
    p.add_argument("--max_steps", type=int, default=-1, help="-1 表示跑满 num_epochs。")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--proj_layers", type=str, default=None)
    return p.parse_args()


def _resolve_lr(args: argparse.Namespace, lora_args: Dict[str, Any]) -> float:
    """优先级：CLI > LoRA args.json > 代码默认值。"""
    if args.learning_rate is not None:
        return float(args.learning_rate)
    lr = lora_args.get("learning_rate")
    if lr is not None:
        return float(lr)
    return 3e-5


def main() -> None:
    args = parse_args()
    args, source, lora_args, adapter_cfg = prep.resolve_runtime_config(args)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.built_rating_input_json is None:
        args.built_rating_input_json = os.path.join(
            args.output_dir, "rating_train_input_from_reasoning.json"
        )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 1) 构建用于 Shapley 的 chat 训练输入。
    with open(args.reasoning_train_json, "r", encoding="utf-8") as f:
        reasoning_data = json.load(f)
    built_data, skipped = prep.build_chat_inputs(reasoning_data)
    if args.max_samples is not None and args.max_samples > 0:
        built_data = built_data[: args.max_samples]
    if not built_data:
        raise ValueError("No valid chat input samples.")

    n_all = len(built_data)
    if args.val_sample_index < 0 or args.val_sample_index >= n_all:
        raise ValueError("val_sample_index out of range.")

    with open(args.built_rating_input_json, "w", encoding="utf-8") as f:
        json.dump(built_data, f, ensure_ascii=False, indent=2)

    # 2) 构建训练样本索引（可选排除验证样本本身）。
    train_indices: List[int] = list(range(n_all))
    if args.exclude_val_from_train:
        train_indices = [i for i in train_indices if i != args.val_sample_index]
    if not train_indices:
        raise ValueError("No training indices after excluding validation.")

    lr_init = _resolve_lr(args, lora_args)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model_dtype = prep.dtype_from_name(args.model_dtype)
    base_model_path = prep.load_base_model_path(args.lora_path)

    print(f"[INFO] base_model={base_model_path}")
    print(f"[INFO] lora_path={args.lora_path}")
    print(f"[INFO] n_samples={n_all} train_n={len(train_indices)} skipped={skipped}")
    print(f"[INFO] batch_size={args.batch_size} epochs={args.num_epochs} lr={lr_init}")
    print(f"[INFO] second_order={args.second_order} shapley_every={args.shapley_every}")
    print(f"[INFO] ghost_first_order={args.ghost_first_order}")

    # 3) 加载 tokenizer + base model + LoRA adapter。
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        dtype=model_dtype,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, args.lora_path, is_trainable=True)
    model = model.to(device)
    model.train()
    set_trainable_for_grad(model, args.grad_params)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # 4) 初始化优化器与学习率调度器。
    param_list = attribution_param_list(model, args.grad_params)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr_init, weight_decay=args.weight_decay)

    steps_per_epoch = (len(train_indices) + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.num_epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(total_steps, 1),
    )

    # 5) 全局累计数组：按样本下标记录训练全程贡献。
    phi_1 = np.zeros(n_all, dtype=np.float64)
    phi_2 = np.zeros(n_all, dtype=np.float64)
    phi_tot = np.zeros(n_all, dtype=np.float64)

    val_sample = built_data[args.val_sample_index]
    ds = IndexedBuiltDataset(built_data, train_indices)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_indices_samples,
        num_workers=0,
    )

    global_step = 0
    eta_by_step: List[float] = []
    shapley_steps: List[int] = []
    pbar = tqdm(total=total_steps, desc="train+shapley", unit="step")
    epoch_loop = 0
    # 6) 训练主循环：每步可先累计 Shapley，再执行常规优化步骤。
    while global_step < total_steps:
        epoch_loop += 1
        for batch_indices, samples in dl:
            if global_step >= total_steps:
                break
            eta = float(optimizer.param_groups[0]["lr"])
            eta_by_step.append(eta)
            do_shapley = (global_step % args.shapley_every == 0)

            if do_shapley:
                shapley_steps.append(global_step)
                accumulate_in_run_shapley_for_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prep=prep,
                    device=device,
                    built_data=built_data,
                    batch_indices=list(batch_indices),
                    val_sample=val_sample,
                    max_length=args.max_length,
                    eta=eta,
                    grad_params=args.grad_params,
                    second_order=args.second_order,
                    phi_1_sum=phi_1,
                    phi_2_sum=phi_2,
                    phi_total_sum=phi_tot,
                    param_list=param_list,
                    use_ghost_first_order=args.ghost_first_order,
                )

            optimizer.zero_grad(set_to_none=True)
            input_ids, labels, attention_mask = prep.collate_batch(
                tokenizer, list(samples), max_length=args.max_length, device=device
            )
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            global_step += 1
            pbar.update(1)
            pbar.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}", lr=f"{eta:.2e}")
        if global_step >= total_steps:
            break

    pbar.close()

    # 7) 导出累计结果与运行配置，便于后续分析与复现实验。
    out_jsonl = os.path.join(args.output_dir, "in_run_shapley_cumulative.jsonl")
    rows: List[Dict[str, Any]] = []
    for i in range(n_all):
        if args.exclude_val_from_train and i == args.val_sample_index:
            continue
        rows.append(
            {
                "sample_index": i,
                "phi_1_cumulative": float(phi_1[i]),
                "phi_2_cumulative": float(phi_2[i]),
                "phi_total_cumulative": float(phi_tot[i]),
                "contribution_score": float(phi_tot[i]),
            }
        )
    rows.sort(key=lambda r: r["phi_total_cumulative"], reverse=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_optimizer_steps": global_step,
        "epochs_ran": epoch_loop,
        "second_order": args.second_order,
        "shapley_every": args.shapley_every,
        "eta_schedule": {
            "first": eta_by_step[0] if eta_by_step else None,
            "last": eta_by_step[-1] if eta_by_step else None,
            "min": min(eta_by_step) if eta_by_step else None,
            "max": max(eta_by_step) if eta_by_step else None,
            "num_steps": len(eta_by_step),
        },
        "shapley_steps_count": len(shapley_steps),
        "output_jsonl": out_jsonl,
        "top5": rows[:5],
        "bottom5": rows[-5:] if len(rows) >= 5 else rows,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    run_cfg = {
        "timestamp": datetime.now().isoformat(),
        "method": "in_run_data_shapley_sum_over_training_steps",
        "paths": {
            "output_dir": args.output_dir,
            "lora_path": args.lora_path,
            "base_model_path": base_model_path,
            "reasoning_train_json": args.reasoning_train_json,
            "built_rating_input_json": args.built_rating_input_json,
        },
        "hyperparams": {
            "batch_size": args.batch_size,
            "num_epochs_requested": args.num_epochs,
            "max_steps": args.max_steps,
            "learning_rate_init": lr_init,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
        },
        "shapley": {
            "second_order": args.second_order,
            "ghost_first_order": args.ghost_first_order,
            "shapley_every": args.shapley_every,
            "shapley_steps": shapley_steps,
            "val_sample_index": args.val_sample_index,
            "exclude_val_from_train": args.exclude_val_from_train,
        },
        "eta_by_step": eta_by_step,
        "param_source": source,
        "build_stats": {"valid_samples": n_all, "skipped": skipped},
    }
    with open(os.path.join(args.output_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, ensure_ascii=False, indent=2)

    save_adapter = os.path.join(args.output_dir, "adapter")
    os.makedirs(save_adapter, exist_ok=True)
    model.save_pretrained(save_adapter)
    print(f"[DONE] cumulative shapley: {out_jsonl}")
    print(f"[DONE] adapter saved: {save_adapter}")


if __name__ == "__main__":
    main()
