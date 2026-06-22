"""
固定 checkpoint 下的 In-Run Data Shapley 计算脚本。

核心用途：
- 在单个权重快照 w 上，估计“局部一步更新”对验证点的影响
- 输出每个训练样本的一阶/二阶贡献分数与排序结果

公式对应：
- 定理 3（一阶）：φ ≈ −η ∇ℓ(w,z^(val))·∇ℓ(w,z)
- 定理 4 / Eq.(3)：φ ≈ −η g_val·g_z + (η²/2) g_z^T H(z^(val))(Σ_j g_j)

说明：
- 这里是“单 checkpoint”的局部估计，不是训练全程累积。
- 若需计算 ∑_t φ_z(U^(t))，请使用 training 模块。
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import preprocessing as prep
from .gradients import (
    attribution_param_list,
    forward_sum_per_sample_mean_loss_causal_lm,
    grad_vector_sum_per_sample_causal_lm_losses,
    ghost_dots_with_probe_vector_linear,
    ghost_first_order_dots_linear,
    grad_dot_cosine,
    grad_vector_for_param_list,
    hessian_vector_product_val_loss,
    in_run_shapley_first_order,
    in_run_shapley_first_plus_second_eq3,
    iter_attribution_parameters,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="In-Run Data Shapley (Theorems 3–4) at a fixed checkpoint: validation-aligned data values."
    )
    parser.add_argument("--lora_path", type=str, required=True, help="LoRA adapter 目录")
    parser.add_argument(
        "--base_model_path",
        type=str,
        default=None,
        help="基础模型路径（默认从 adapter_config.json 读取）",
    )
    parser.add_argument(
        "--reasoning_train_json",
        type=str,
        required=True,
        help="Reasoning 训练数据 JSON 路径",
    )
    parser.add_argument(
        "--built_rating_input_json",
        type=str,
        default=None,
        help="预处理后 Rating 输入保存路径（默认写入 result_dir）",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default=None,
        help="Shapley 分数 JSONL 输出路径（默认 result_dir/checkpoint_data_shapley.jsonl）",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="result",
        help="结果输出目录",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_dtype", type=str, default=None)
    parser.add_argument(
        "--grad_params",
        type=str,
        default="lora",
        choices=["lora", "all"],
        help="Restrict gradient dot-product to LoRA adapters (recommended) or all trainable tensors.",
    )
    parser.add_argument(
        "--val_sample_index",
        type=int,
        default=0,
        help="Index into built_data (after max_samples) used as z^(val).",
    )
    parser.add_argument(
        "--exclude_val_from_train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If true, do not score the validation sample as training (hold-out val).",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="η_t in Theorems 3–4; default from LoRA args.json learning_rate or 3e-4.",
    )
    parser.add_argument(
        "--second_order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include second-order term from paper Eq. (3) (Hessian–vector interaction).",
    )
    parser.add_argument(
        "--ghost_first_order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --no_second_order, use single-backward ghost first-order dot-products.",
    )
    parser.add_argument(
        "--ghost_batch_size",
        type=int,
        default=16,
        help="Batch size for chunked ghost scoring.",
    )
    parser.add_argument(
        "--interaction_scope",
        type=str,
        default="batch_like",
        choices=["batch_like", "all_scored"],
        help=(
            "Eq.(3) second-order interaction set B. "
            "'batch_like': use current scoring chunk/sample as B; "
            "'all_scored': use all scored training samples as one global B."
        ),
    )
    parser.add_argument(
        "--sort_by",
        type=str,
        default="contribution_score",
        choices=[
            "contribution_score",
            "contribution_zscore",
            "leave_one_out_score",
            "cosine_similarity",
            "loss",
            "sample_index",
            "in_run_shapley_1st",
            "in_run_shapley_2nd",
            "in_run_shapley_eq3_total",
            "dot_val_train",
            "dot_train_hess_batch",
        ],
    )
    # Satisfy prep.resolve_runtime_config (unused proj fields)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--proj_layers", type=str, default=None)
    return parser.parse_args()


def _resolve_learning_rate(args, lora_args: Dict[str, Any]) -> float:
    """学习率优先级：CLI > LoRA args.json > 默认值 3e-4。"""
    if args.learning_rate is not None:
        return float(args.learning_rate)
    lr = lora_args.get("learning_rate")
    if lr is not None:
        return float(lr)
    return 3e-4


def _set_trainable_for_grad(model: torch.nn.Module, grad_params: str) -> None:
    """仅保留归因参数 requires_grad=True，减少无关梯度开销。"""
    for p in model.parameters():
        p.requires_grad_(False)
    selected = list(iter_attribution_parameters(model, grad_params))
    for p in selected:
        p.requires_grad_(True)
    if not selected:
        raise ValueError(
            f"No attribution parameters selected for grad_params='{grad_params}'. "
            "Check LoRA parameter naming and grad_params option."
        )


def _redirect_to_result_dir(path: str, result_dir: str) -> str:
    """将输出文件统一重定向到 result_dir 下（保留原文件名）。"""
    os.makedirs(result_dir, exist_ok=True)
    filename = os.path.basename(path.rstrip("/"))
    if not filename:
        raise ValueError(f"Invalid output path: {path}")
    return os.path.join(result_dir, filename)


def _ensure_parent_dir(path: str) -> None:
    """确保目标文件的父目录存在。"""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _only_user_assistant_messages(sample: Dict[str, Any]) -> List[Dict[str, str]]:
    """从样本中抽取最终 user/assistant 对话，便于导出训练可读文件。"""
    messages = sample.get("messages", [])
    out: List[Dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in {"user", "assistant"} and isinstance(content, str):
            out.append({"role": role, "content": content})
    return out


def _configure_attention_backend_for_second_order(args) -> None:
    """
    二阶梯度(HVP)场景下关闭 Flash/Memory-efficient SDPA，强制走 math 后端。
    这样可避免:
    RuntimeError: derivative for aten::_scaled_dot_product_flash_attention_backward is not implemented
    """
    if not args.second_order:
        return
    if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        return
    if not hasattr(torch.backends, "cuda") or not hasattr(torch.backends.cuda, "enable_flash_sdp"):
        return

    torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)

    print("[INFO] second_order=True：已关闭 flash/mem-efficient SDPA，启用 math SDPA 以支持二阶梯度")


def _numeric_metric_keys(rows: List[Dict[str, Any]]) -> List[str]:
    """从结果行中提取可绘图的数值指标列。"""
    if not rows:
        return []
    exclude = {"sample_index", "built_index"}
    keys: List[str] = []
    for k in rows[0].keys():
        if k in exclude:
            continue
        v = rows[0].get(k)
        if isinstance(v, (int, float)):
            keys.append(k)
    return keys


def _plot_metric_histograms(rows: List[Dict[str, Any]], result_dir: str) -> List[str]:
    """
    为每个数值指标绘制“负值/正值”直方图，并保存到 result_dir/image。
    返回生成的图片路径列表。
    """
    if not rows:
        return []

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] matplotlib 不可用，跳过绘图：{e}")
        return []

    image_dir = os.path.join(result_dir, "image")
    os.makedirs(image_dir, exist_ok=True)
    metric_keys = _numeric_metric_keys(rows)
    saved_paths: List[str] = []

    for metric in metric_keys:
        vals = [float(r.get(metric, 0.0)) for r in rows]
        if not vals:
            continue
        neg = [v for v in vals if v < 0]
        pos = [v for v in vals if v > 0]

        fig, ax = plt.subplots(figsize=(12, 7))
        bins = 40
        if neg:
            ax.hist(neg, bins=bins, alpha=0.75, color="#3b82f6", label=f"{metric} < 0")
        if pos:
            ax.hist(pos, bins=bins, alpha=0.65, color="#ef4444", label=f"{metric} > 0")
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.5, label=f"{metric} = 0")
        ax.set_title(f"Histogram of {metric} (negative vs positive)")
        ax.set_xlabel(metric)
        ax.set_ylabel("count")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend()
        fig.tight_layout()

        out_path = os.path.join(image_dir, f"{metric}_hist.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


def main(args: Optional[argparse.Namespace] = None) -> str:
    if args is None:
        args = parse_args()
    args, source, lora_args, adapter_cfg = prep.resolve_runtime_config(args)
    args.result_dir = os.path.abspath(args.result_dir)
    os.makedirs(args.result_dir, exist_ok=True)
    if args.built_rating_input_json is None:
        args.built_rating_input_json = os.path.join(
            args.result_dir, "rating_train_input_from_reasoning.json"
        )
    else:
        args.built_rating_input_json = _redirect_to_result_dir(
            args.built_rating_input_json, args.result_dir
        )
    if args.output_jsonl is None:
        args.output_jsonl = os.path.join(args.result_dir, "checkpoint_data_shapley.jsonl")
    else:
        args.output_jsonl = _redirect_to_result_dir(args.output_jsonl, args.result_dir)
    shapley_train_data_json = os.path.join(args.result_dir, "shapley_train_data.json")
    _configure_attention_backend_for_second_order(args)
    total_steps = 6

    def log_step(step: int, action: str) -> None:
        print(f"[STEP {step}/{total_steps}] {action}")

    # 1) 读取并构建 chat 输入样本。
    log_step(1, "读取问答对数据并构建 chat 输入样本")
    with open(args.reasoning_train_json, "r", encoding="utf-8") as f:
        reasoning_data = json.load(f)

    built_data, skipped = prep.build_chat_inputs(reasoning_data)
    if args.max_samples is not None and args.max_samples > 0:
        built_data = built_data[: args.max_samples]
    if not built_data:
        raise ValueError("No valid chat input samples were built from training data.")

    n_all = len(built_data)
    if args.val_sample_index < 0 or args.val_sample_index >= n_all:
        raise ValueError(f"val_sample_index {args.val_sample_index} out of range [0, {n_all - 1}]")

    with open(args.built_rating_input_json, "w", encoding="utf-8") as f:
        json.dump(built_data, f, ensure_ascii=False, indent=2)

    # 额外导出：仅保留最终 user/assistant message，便于直接检查 Shapley 输入样本。
    shapley_train_data = [
        {"messages": _only_user_assistant_messages(sample)}
        for sample in built_data
    ]
    with open(shapley_train_data_json, "w", encoding="utf-8") as f:
        json.dump(shapley_train_data, f, ensure_ascii=False, indent=2)

    # 2) 解析运行参数与模型加载信息。
    log_step(2, "解析运行参数并确定模型/设备配置")
    learning_rate = _resolve_learning_rate(args, lora_args)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model_dtype = prep.dtype_from_name(args.model_dtype)
    if args.base_model_path:
        base_model_path = os.path.abspath(args.base_model_path)
        if not os.path.exists(base_model_path):
            raise FileNotFoundError(f"Base model path not found: {base_model_path}")
    else:
        base_model_path = prep.load_base_model_path(args.lora_path)

    print(f"[INFO] base_model={base_model_path}")
    print(f"[INFO] lora_path={args.lora_path}")
    print(f"[INFO] reasoning_train_json={args.reasoning_train_json}")
    print(f"[INFO] result_dir={args.result_dir}")
    print(f"[INFO] built_rating_input_json={args.built_rating_input_json}")
    print(f"[INFO] shapley_train_data_json={shapley_train_data_json}")
    print(f"[INFO] output_jsonl={args.output_jsonl}")
    print(f"[INFO] valid_samples={n_all} skipped={skipped}")
    val_source_index = int(built_data[args.val_sample_index].get("source_index", args.val_sample_index))
    print(
        f"[INFO] val_sample_index={args.val_sample_index} "
        f"val_source_index={val_source_index} "
        f"exclude_val_from_train={args.exclude_val_from_train}"
    )
    print(f"[INFO] learning_rate(η)={learning_rate}")
    print(f"[INFO] grad_params={args.grad_params}")
    print(f"[INFO] second_order(Eq.3)={args.second_order}")
    print(f"[INFO] ghost_first_order={args.ghost_first_order}")
    print(f"[INFO] ghost_batch_size={args.ghost_batch_size}")
    print(f"[INFO] interaction_scope={args.interaction_scope}")

    run_config = {
        "timestamp": datetime.now().isoformat(),
        "method": "in_run_data_shapley_theorem3_and_theorem4_eq3_fixed_checkpoint",
        "formula": {
            "theorem3_first_order": "phi_1 = -eta * dot(nabla L_val, nabla L_train)",
            "theorem4_eq3": "phi = phi_1 + (eta^2/2) * dot(nabla L_train, H_val * sum_j nabla L_train_j)",
            "note": "Single checkpoint w; one local-utility snapshot. B = all scored train indices by default.",
        },
        "paths": {
            "lora_path": args.lora_path,
            "base_model_path": base_model_path,
            "base_model_path_source": "CLI" if args.base_model_path else "adapter_config.json",
            "reasoning_train_json": args.reasoning_train_json,
            "built_rating_input_json": args.built_rating_input_json,
            "shapley_train_data_json": shapley_train_data_json,
            "output_jsonl": args.output_jsonl,
            "summary_json": args.output_jsonl.replace(".jsonl", ".summary.json"),
        },
        "runtime": {
            "device": str(device),
            "max_samples": args.max_samples,
            "max_length": args.max_length,
            "model_dtype": args.model_dtype,
            "sort_by": args.sort_by,
            "val_sample_index": args.val_sample_index,
            "val_source_index": val_source_index,
            "exclude_val_from_train": args.exclude_val_from_train,
            "learning_rate": learning_rate,
            "grad_params": args.grad_params,
            "second_order": args.second_order,
            "ghost_first_order": args.ghost_first_order,
            "ghost_batch_size": args.ghost_batch_size,
            "interaction_scope": args.interaction_scope,
        },
        "param_source": source,
        "lora_args_subset": {
            k: lora_args.get(k)
            for k in (
                "model",
                "learning_rate",
                "torch_dtype",
                "max_length",
                "dataset",
                "lora_rank",
                "lora_alpha",
            )
        },
        "adapter_config_subset": {
            "base_model_name_or_path": adapter_cfg.get("base_model_name_or_path"),
            "peft_type": adapter_cfg.get("peft_type"),
            "task_type": adapter_cfg.get("task_type"),
            "target_modules": adapter_cfg.get("target_modules"),
            "r": adapter_cfg.get("r"),
            "lora_alpha": adapter_cfg.get("lora_alpha"),
            "lora_dropout": adapter_cfg.get("lora_dropout"),
            "bias": adapter_cfg.get("bias"),
            "inference_mode": adapter_cfg.get("inference_mode"),
        },
        "build_stats": {"valid_samples": n_all, "skipped": skipped},
    }
    run_config_path = args.output_jsonl.replace(".jsonl", ".run_config.json")
    _ensure_parent_dir(run_config_path)
    with open(run_config_path, "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)
    print(f"[INFO] run_config={run_config_path}")

    # 3) 加载 tokenizer / base model / LoRA adapter。
    log_step(3, "加载 tokenizer、base model 和 LoRA adapter")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, Any] = {
        "dtype": model_dtype,
        "trust_remote_code": True,
    }
    # 二阶梯度场景优先使用 eager attention，避免部分 SDPA/Flash 内核缺失 double backward。
    if args.second_order:
        load_kwargs["attn_implementation"] = "eager"
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kwargs)
    model = PeftModel.from_pretrained(base_model, args.lora_path, is_trainable=True)
    model = model.to(device)
    model.eval()
    _set_trainable_for_grad(model, args.grad_params)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # 4) 准备验证点与待打分训练索引。
    log_step(4, "准备验证样本与训练样本索引")
    val_sample = built_data[args.val_sample_index]
    train_indices: List[int] = list(range(n_all))
    if args.exclude_val_from_train:
        train_indices = [i for i in train_indices if i != args.val_sample_index]
    if not train_indices:
        raise ValueError(
            "No training samples to score: check n_all, val_sample_index, and exclude_val_from_train."
        )

    param_list = attribution_param_list(model, args.grad_params)
    # Eq.(3) 的交互集合 B：默认取“本次所有被评分的训练样本”。
    interaction_indices = list(train_indices)

    # 5) ghost 路径（分块）：
    # - 一阶：每块一次 ghost dot-product
    # - 二阶：在一阶基础上再计算 g_z^T Hv
    if args.ghost_first_order:
        log_step(5, "使用 ghost 路径计算样本贡献分数")
        rows: List[Dict[str, Any]] = []
        bs = max(1, int(args.ghost_batch_size))
        val_loss_f = 0.0
        g_val: torch.Tensor | None = None
        g_val_norm_f = 0.0
        Hv: torch.Tensor | None = None

        # 先计算验证损失与验证梯度，后续用于真实 val_loss 与 cosine。
        model.zero_grad(set_to_none=True)
        v_ids, v_labels, v_mask = prep.collate_batch(
            tokenizer, [val_sample], max_length=args.max_length, device=device
        )
        _, loss_val = forward_sum_per_sample_mean_loss_causal_lm(
            model=model,
            input_ids=v_ids,
            attention_mask=v_mask,
            labels=v_labels,
        )
        val_loss_f = float(loss_val.detach().cpu())
        loss_val.backward()
        g_val = grad_vector_for_param_list(param_list, model, torch.float32).detach()
        g_val_norm_f = float(torch.norm(g_val).detach().cpu())

        if args.second_order and args.interaction_scope == "all_scored":
            print("[STEP 5/6] 计算二阶项所需的 HVP (Eq.3)")
            # 分块累加 v_sum（逐样本 mean loss 梯度求和）。
            v_sum = torch.zeros_like(grad_vector_for_param_list(param_list, model, torch.float32))
            n_interaction_chunks = (len(interaction_indices) + bs - 1) // bs
            print(
                f"[STEP 5/6] 1/2：开始分块累加训练梯度和 v_sum "
                f"(chunk_size={bs}, chunks={n_interaction_chunks}, samples={len(interaction_indices)})"
            )
            for st in tqdm(range(0, len(interaction_indices), bs), desc="Sum train grads (batch B)", unit="chunk"):
                idx_chunk = interaction_indices[st : st + bs]
                b_ids, b_labels, b_mask = prep.collate_batch(
                    tokenizer, [built_data[j] for j in idx_chunk], max_length=args.max_length, device=device
                )
                v_sum = v_sum + grad_vector_sum_per_sample_causal_lm_losses(
                    model=model,
                    input_ids=b_ids,
                    attention_mask=b_mask,
                    labels=b_labels,
                    param_list=param_list,
                )

            model.zero_grad(set_to_none=True)
            _, loss_v2 = forward_sum_per_sample_mean_loss_causal_lm(
                model=model,
                input_ids=v_ids,
                attention_mask=v_mask,
                labels=v_labels,
            )
            Hv = hessian_vector_product_val_loss(loss_v2, param_list, v_sum).detach()

        n_score_chunks = (len(train_indices) + bs - 1) // bs
        print(
            f"[STEP 5/6] 大循环 2/2：开始分块计算样本贡献分数 "
            f"(chunk_size={bs}, chunks={n_score_chunks}, samples={len(train_indices)})"
        )
        for st in tqdm(range(0, len(train_indices), bs), desc="Ghost scoring chunks", unit="chunk"):
            idx_chunk = train_indices[st : st + bs]
            combo_samples = [built_data[i] for i in idx_chunk] + [val_sample]
            c_ids, c_labels, c_mask = prep.collate_batch(
                tokenizer, combo_samples, max_length=args.max_length, device=device
            )
            dots = ghost_first_order_dots_linear(
                model=model,
                input_ids=c_ids,
                attention_mask=c_mask,
                labels=c_labels,
                train_count=len(idx_chunk),
            )
            b_ids, b_labels, b_mask = prep.collate_batch(
                tokenizer, [built_data[i] for i in idx_chunk], max_length=args.max_length, device=device
            )

            dots_hv: torch.Tensor | None = None
            Hv_chunk: torch.Tensor | None = None
            if args.second_order and args.interaction_scope == "batch_like":
                v_sum_chunk = grad_vector_sum_per_sample_causal_lm_losses(
                    model=model,
                    input_ids=b_ids,
                    attention_mask=b_mask,
                    labels=b_labels,
                    param_list=param_list,
                )
                model.zero_grad(set_to_none=True)
                _, loss_v_chunk = forward_sum_per_sample_mean_loss_causal_lm(
                    model=model,
                    input_ids=v_ids,
                    attention_mask=v_mask,
                    labels=v_labels,
                )
                Hv_chunk = hessian_vector_product_val_loss(loss_v_chunk, param_list, v_sum_chunk).detach()

            if args.second_order and (Hv is not None or Hv_chunk is not None):
                probe = Hv if Hv is not None else Hv_chunk
                dots_hv = ghost_dots_with_probe_vector_linear(
                    model=model,
                    input_ids=b_ids,
                    attention_mask=b_mask,
                    labels=b_labels,
                    probe_vec_flat=probe,
                    param_list=param_list,
                )

            for j, i in enumerate(idx_chunk):
                source_index = int(built_data[i].get("source_index", i))
                dot_f = float(dots[j].detach().cpu())
                # 真实单样本 loss 与余弦：逐样本前反传获得 g_z。
                model.zero_grad(set_to_none=True)
                s_ids, s_labels, s_mask = prep.collate_batch(
                    tokenizer, [built_data[i]], max_length=args.max_length, device=device
                )
                _, loss_s = forward_sum_per_sample_mean_loss_causal_lm(
                    model=model,
                    input_ids=s_ids,
                    attention_mask=s_mask,
                    labels=s_labels,
                )
                loss_f = float(loss_s.detach().cpu())
                loss_s.backward()
                g_z = grad_vector_for_param_list(param_list, model, torch.float32).detach()
                g_z_norm_f = float(torch.norm(g_z).detach().cpu())
                cos_f = dot_f / (g_val_norm_f * g_z_norm_f + 1e-12)
                first_f = float(in_run_shapley_first_order(learning_rate, dots[j]).detach().cpu())
                if args.second_order and dots_hv is not None:
                    dot_h = float(dots_hv[j].detach().cpu())
                    second_f = (float(learning_rate) ** 2 / 2.0) * dot_h
                    total_f = first_f + second_f
                else:
                    dot_h = 0.0
                    second_f = 0.0
                    total_f = first_f

                rows.append(
                    {
                        "sample_index": source_index,
                        "built_index": int(i),
                        "checkpoint_local_phi_1st": first_f,
                        "checkpoint_local_phi_2nd": second_f,
                        "checkpoint_local_phi_total": total_f,
                        "in_run_shapley_1st": first_f,
                        "in_run_shapley_2nd": second_f,
                        "in_run_shapley_eq3_total": total_f,
                        "contribution_score": total_f,
                        "dot_val_train": dot_f,
                        "dot_train_hess_batch": dot_h,
                        "cosine_similarity": cos_f,
                        "loss": loss_f,
                        "leave_one_out_score": total_f,
                        "val_loss": val_loss_f,
                    }
                )

        log_step(6, "排序并写出贡献结果与汇总文件")
        if rows:
            phis = torch.tensor([r["contribution_score"] for r in rows], dtype=torch.float32)
            m = phis.mean()
            s = phis.std(unbiased=False) + 1e-12
            z = (phis - m) / s
            for k, r in enumerate(rows):
                r["contribution_zscore"] = float(z[k].item())

        reverse_sort = args.sort_by != "sample_index"
        sort_key_map = {
            "contribution_score": "contribution_score",
        }
        sort_key = sort_key_map.get(args.sort_by, args.sort_by)
        rows.sort(key=lambda x: x[sort_key], reverse=reverse_sort)

        _ensure_parent_dir(args.output_jsonl)
        with open(args.output_jsonl, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = {
            "num_scored": len(rows),
            "val_sample_index": args.val_sample_index,
            "val_source_index": val_source_index,
            "val_loss": val_loss_f,
            "learning_rate": learning_rate,
            "second_order_eq3": args.second_order,
            "ghost_first_order": args.ghost_first_order,
            "interaction_scope": args.interaction_scope,
            "output_jsonl": args.output_jsonl,
            "top5": rows[:5],
            "bottom5": rows[-5:] if len(rows) >= 5 else rows,
        }
        image_paths = _plot_metric_histograms(rows, args.result_dir)
        summary["image_dir"] = os.path.join(args.result_dir, "image")
        summary["metric_hist_images"] = image_paths
        summary_path = args.output_jsonl.replace(".jsonl", ".summary.json")
        _ensure_parent_dir(summary_path)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[DONE] contribution file: {args.output_jsonl}")
        print(f"[DONE] summary file: {summary_path}")
        if image_paths:
            print(f"[DONE] metric hist images: {len(image_paths)} files -> {os.path.join(args.result_dir, 'image')}")
        return args.output_jsonl

    # 6) 非 ghost 常规路径：先算验证梯度 g_val。
    log_step(5, "使用非 ghost 路径计算验证梯度与样本贡献")
    model.zero_grad(set_to_none=True)
    v_ids, v_labels, v_mask = prep.collate_batch(
        tokenizer, [val_sample], max_length=args.max_length, device=device
    )
    _, val_loss = forward_sum_per_sample_mean_loss_causal_lm(
        model=model,
        input_ids=v_ids,
        attention_mask=v_mask,
        labels=v_labels,
    )
    val_loss.backward()
    g_val = grad_vector_for_param_list(param_list, model, torch.float32).detach()
    val_loss_f = float(val_loss.detach().cpu())

    # 再算 Eq.(3) 二阶项所需的 v_sum 与 Hv = H_val @ v_sum。
    Hv: torch.Tensor | None = None
    if args.second_order and args.interaction_scope == "all_scored":
        v_sum = torch.zeros_like(g_val)
        for j in tqdm(interaction_indices, desc="Sum train grads (batch B)", unit="sample"):
            model.zero_grad(set_to_none=True)
            sj = built_data[j]
            input_ids, labels, attention_mask = prep.collate_batch(
                tokenizer, [sj], max_length=args.max_length, device=device
            )
            _, loss_j = forward_sum_per_sample_mean_loss_causal_lm(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss_j.backward()
            v_sum = v_sum + grad_vector_for_param_list(param_list, model, torch.float32).detach()

        model.zero_grad(set_to_none=True)
        _, loss_v2 = forward_sum_per_sample_mean_loss_causal_lm(
            model=model,
            input_ids=v_ids,
            attention_mask=v_mask,
            labels=v_labels,
        )
        Hv = hessian_vector_product_val_loss(loss_v2, param_list, v_sum)
        Hv = Hv.detach()
        del loss_v2

    # 最后按样本计算贡献（Eq.(3) 或仅定理 3）。
    rows: List[Dict[str, Any]] = []

    for i in tqdm(train_indices, desc="Per-sample Shapley", unit="sample"):
        model.zero_grad(set_to_none=True)
        s = built_data[i]
        source_index = int(s.get("source_index", i))
        input_ids, labels, attention_mask = prep.collate_batch(
            tokenizer, [s], max_length=args.max_length, device=device
        )
        _, loss = forward_sum_per_sample_mean_loss_causal_lm(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss.backward()
        g_z = grad_vector_for_param_list(param_list, model, torch.float32).detach()

        dot, cos = grad_dot_cosine(g_val, g_z)
        dot_f = float(dot.cpu())
        cos_f = float(cos.cpu())

        Hv_sample: torch.Tensor | None = None
        if args.second_order and args.interaction_scope == "batch_like":
            model.zero_grad(set_to_none=True)
            sb_ids, sb_labels, sb_mask = prep.collate_batch(
                tokenizer, [s], max_length=args.max_length, device=device
            )
            v_sum_one = grad_vector_sum_per_sample_causal_lm_losses(
                model=model,
                input_ids=sb_ids,
                attention_mask=sb_mask,
                labels=sb_labels,
                param_list=param_list,
            )
            model.zero_grad(set_to_none=True)
            _, loss_v_local = forward_sum_per_sample_mean_loss_causal_lm(
                model=model,
                input_ids=v_ids,
                attention_mask=v_mask,
                labels=v_labels,
            )
            Hv_sample = hessian_vector_product_val_loss(loss_v_local, param_list, v_sum_one).detach()

        Hv_use = Hv if Hv is not None else Hv_sample
        if args.second_order and Hv_use is not None:
            phi_total, phi_1, phi_2 = in_run_shapley_first_plus_second_eq3(
                learning_rate, g_val, g_z, Hv_use
            )
            dot_h = float((g_z * Hv_use).sum().cpu())
            total_f = float(phi_total.cpu())
            first_f = float(phi_1.cpu())
            second_f = float(phi_2.cpu())
            score_f = total_f
        else:
            phi_1_t = in_run_shapley_first_order(learning_rate, dot)
            first_f = float(phi_1_t.cpu()) if torch.is_tensor(phi_1_t) else float(phi_1_t)
            second_f = 0.0
            total_f = first_f
            score_f = first_f
            dot_h = 0.0

        rows.append(
            {
                "sample_index": source_index,
                "built_index": int(i),
                "checkpoint_local_phi_1st": first_f,
                "checkpoint_local_phi_2nd": second_f,
                "checkpoint_local_phi_total": total_f,
                "in_run_shapley_1st": first_f,
                "in_run_shapley_2nd": second_f,
                "in_run_shapley_eq3_total": total_f,
                "contribution_score": score_f,
                "dot_val_train": dot_f,
                "dot_train_hess_batch": dot_h,
                "cosine_similarity": cos_f,
                "loss": float(loss.detach().cpu()),
                "leave_one_out_score": score_f,
                "val_loss": val_loss_f,
            }
        )

    # z-scores on final contribution_score (Eq. (3) total when second_order)
    if rows:
        phis = torch.tensor([r["contribution_score"] for r in rows], dtype=torch.float32)
        m = phis.mean()
        s = phis.std(unbiased=False) + 1e-12
        z = (phis - m) / s
        for j, r in enumerate(rows):
            r["contribution_zscore"] = float(z[j].item())

    reverse_sort = args.sort_by != "sample_index"
    sort_key_map = {
        "contribution_score": "contribution_score",
    }
    sort_key = sort_key_map.get(args.sort_by, args.sort_by)
    rows.sort(key=lambda x: x[sort_key], reverse=reverse_sort)

    log_step(6, "排序并写出贡献结果与汇总文件")
    _ensure_parent_dir(args.output_jsonl)
    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "num_scored": len(rows),
        "val_sample_index": args.val_sample_index,
        "val_source_index": val_source_index,
        "val_loss": val_loss_f,
        "learning_rate": learning_rate,
        "second_order_eq3": args.second_order,
        "interaction_scope": args.interaction_scope,
        "output_jsonl": args.output_jsonl,
        "top5": rows[:5],
        "bottom5": rows[-5:] if len(rows) >= 5 else rows,
    }
    image_paths = _plot_metric_histograms(rows, args.result_dir)
    summary["image_dir"] = os.path.join(args.result_dir, "image")
    summary["metric_hist_images"] = image_paths
    summary_path = args.output_jsonl.replace(".jsonl", ".summary.json")
    _ensure_parent_dir(summary_path)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[DONE] contribution file: {args.output_jsonl}")
    print(f"[DONE] summary file: {summary_path}")
    if image_paths:
        print(f"[DONE] metric hist images: {len(image_paths)} files -> {os.path.join(args.result_dir, 'image')}")
    return args.output_jsonl


def run_fixed_checkpoint(
    *,
    lora_path: str,
    reasoning_train_json: str,
    base_model_path: Optional[str] = None,
    result_dir: str = "result",
    built_rating_input_json: Optional[str] = None,
    output_jsonl: Optional[str] = None,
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
) -> str:
    """函数 API：在固定 checkpoint 上计算 Data Shapley 分数。"""
    args = argparse.Namespace(
        lora_path=os.path.abspath(lora_path),
        base_model_path=os.path.abspath(base_model_path) if base_model_path else None,
        reasoning_train_json=os.path.abspath(reasoning_train_json),
        built_rating_input_json=built_rating_input_json,
        output_jsonl=output_jsonl,
        result_dir=os.path.abspath(result_dir),
        max_samples=max_samples,
        max_length=max_length,
        device=device,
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
        batch_size=None,
        proj_layers=None,
    )
    return main(args)


if __name__ == "__main__":
    main()
