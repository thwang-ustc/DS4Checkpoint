"""
单步 In-Run Data Shapley 累积：论文 ∑_t φ_z(U^(t)) 中每一步对全局数组做 +=。

在调用本模块前后，外部训练循环负责 optimizer.step()；本函数仅在当前权重 w_t
上计算 φ 并累加，不更新参数。
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch

from .gradients import (
    attribution_param_list,
    forward_sum_per_sample_mean_loss_causal_lm,
    grad_vector_sum_per_sample_causal_lm_losses,
    ghost_dots_with_probe_vector_linear,
    ghost_first_order_dots_linear,
    grad_vector_for_param_list,
    hessian_vector_product_val_loss,
    in_run_shapley_first_order,
    in_run_shapley_first_plus_second_eq3,
    iter_attribution_parameters,
)


def set_trainable_for_grad(model: torch.nn.Module, grad_params: str) -> None:
    """只打开归因所需参数的梯度开关，其余参数关闭以减少开销。"""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in iter_attribution_parameters(model, grad_params):
        p.requires_grad_(True)


def _to_float(x: torch.Tensor | float) -> float:
    """将 tensor/float 统一转为 Python float，便于写入 numpy 累加器。"""
    if torch.is_tensor(x):
        return float(x.detach().cpu())
    return float(x)


def accumulate_in_run_shapley_for_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    prep: Any,
    device: torch.device,
    built_data: List[Dict[str, Any]],
    batch_indices: List[int],
    val_sample: Dict[str, Any],
    max_length: int,
    eta: float,
    grad_params: str,
    second_order: bool,
    phi_1_sum: np.ndarray,
    phi_2_sum: np.ndarray,
    phi_total_sum: np.ndarray,
    param_list: List[torch.nn.Parameter] | None = None,
    use_ghost_first_order: bool = True,
) -> None:
    """
    在当前 w 上对 batch B_t 内每个样本计算 φ（定理 3 / 式 (3)），并做 += 到全局数组。

    phi_*_sum 长度须为 len(built_data)，按样本下标索引。
    """
    # 空 batch 直接返回，避免无意义前向/反向。
    if not batch_indices:
        return
    if param_list is None:
        param_list = attribution_param_list(model, grad_params)

    model.train()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    v_ids, v_labels, v_mask = prep.collate_batch(
        tokenizer, [val_sample], max_length=max_length, device=device
    )

    # 快速路径：仅一阶 + ghost，一次反传即可拿到整批 train-val 点积。
    if use_ghost_first_order and (not second_order):
        combo_samples = [built_data[j] for j in batch_indices] + [val_sample]
        c_ids, c_labels, c_mask = prep.collate_batch(
            tokenizer, combo_samples, max_length=max_length, device=device
        )
        dots = ghost_first_order_dots_linear(
            model=model,
            input_ids=c_ids,
            attention_mask=c_mask,
            labels=c_labels,
            train_count=len(batch_indices),
        )
        for local_i, global_i in enumerate(batch_indices):
            t1 = _to_float(in_run_shapley_first_order(eta, dots[local_i]))
            phi_1_sum[global_i] += t1
            phi_2_sum[global_i] += 0.0
            phi_total_sum[global_i] += t1
        model.zero_grad(set_to_none=True)
        return

    # 半 ghost 二阶路径：
    # 1) 在 [batch + val] 上算一阶点积
    # 2) 用 probe 向量在 batch 上算 g_z^T Hv
    # 3) Hv 仍由 HVP 计算（需要先构造 v_sum）
    if use_ghost_first_order and second_order:
        combo_samples = [built_data[j] for j in batch_indices] + [val_sample]
        c_ids, c_labels, c_mask = prep.collate_batch(
            tokenizer, combo_samples, max_length=max_length, device=device
        )
        dots_first = ghost_first_order_dots_linear(
            model=model,
            input_ids=c_ids,
            attention_mask=c_mask,
            labels=c_labels,
            train_count=len(batch_indices),
        )

        # 用一次 batched backward 精确计算 v_sum（逐样本 mean loss 梯度求和）。
        model.zero_grad(set_to_none=True)
        v_ids, v_labels, v_mask = prep.collate_batch(
            tokenizer, [val_sample], max_length=max_length, device=device
        )
        b_ids, b_labels, b_mask = prep.collate_batch(
            tokenizer, [built_data[j] for j in batch_indices], max_length=max_length, device=device
        )
        v_sum = grad_vector_sum_per_sample_causal_lm_losses(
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

        dots_hv = ghost_dots_with_probe_vector_linear(
            model=model,
            input_ids=b_ids,
            attention_mask=b_mask,
            labels=b_labels,
            probe_vec_flat=Hv,
            param_list=param_list,
        )

        eta_f = float(eta)
        for local_i, global_i in enumerate(batch_indices):
            t1 = -eta_f * _to_float(dots_first[local_i])
            t2 = (eta_f ** 2 / 2.0) * _to_float(dots_hv[local_i])
            tt = t1 + t2
            phi_1_sum[global_i] += t1
            phi_2_sum[global_i] += t2
            phi_total_sum[global_i] += tt

        model.zero_grad(set_to_none=True)
        return

    # 常规路径 (a)：先算验证样本梯度 g_val。
    model.zero_grad(set_to_none=True)
    _, val_loss = forward_sum_per_sample_mean_loss_causal_lm(
        model=model,
        input_ids=v_ids,
        attention_mask=v_mask,
        labels=v_labels,
    )
    val_loss.backward()
    g_val = grad_vector_for_param_list(param_list, model, torch.float32).detach()

    Hv: torch.Tensor | None = None
    if second_order:
        # 常规路径 (b)：构造 v_sum，并求 Hv = H_val @ v_sum。
        v_sum = torch.zeros_like(g_val)
        for j in batch_indices:
            model.zero_grad(set_to_none=True)
            sj = built_data[j]
            input_ids, labels, attention_mask = prep.collate_batch(
                tokenizer, [sj], max_length=max_length, device=device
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

    # 常规路径 (c)：遍历 batch 内样本，计算其单点贡献并累加。
    for i in batch_indices:
        model.zero_grad(set_to_none=True)
        s = built_data[i]
        input_ids, labels, attention_mask = prep.collate_batch(
            tokenizer, [s], max_length=max_length, device=device
        )
        _, loss = forward_sum_per_sample_mean_loss_causal_lm(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss.backward()
        g_z = grad_vector_for_param_list(param_list, model, torch.float32).detach()

        dot = (g_val * g_z).sum()
        if second_order and Hv is not None:
            phi_total, phi_1, phi_2 = in_run_shapley_first_plus_second_eq3(
                eta, g_val, g_z, Hv
            )
            t1 = _to_float(phi_1)
            t2 = _to_float(phi_2)
            tt = _to_float(phi_total)
        else:
            phi_1_t = in_run_shapley_first_order(eta, dot)
            t1 = _to_float(phi_1_t)
            t2 = 0.0
            tt = t1

        phi_1_sum[i] += t1
        phi_2_sum[i] += t2
        phi_total_sum[i] += tt

    model.zero_grad(set_to_none=True)
