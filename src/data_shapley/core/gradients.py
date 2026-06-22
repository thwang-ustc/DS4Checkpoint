"""
In-Run Data Shapley 的梯度工具函数（定理 3/4）。

主要提供三类能力：
1) 梯度向量拼接与点积/余弦相似度计算
2) 一阶、二阶（Eq.(3)）Shapley 闭式计算
3) ghost 风格的高效点积计算（避免显式构造逐样本全梯度）
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def forward_sum_per_sample_mean_loss_causal_lm(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    统一的 Causal LM 损失口径：
    - per_sample_mean: 每个样本的 token-mean CE（ignore_index=-100）
    - loss_sum: per_sample_mean 的逐样本求和，用于与论文推导一致的可加损失反传
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits  # [B, T, V]

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    bsz, tlen, vocab = shift_logits.shape
    flat_loss = F.cross_entropy(
        shift_logits.view(-1, vocab),
        shift_labels.view(-1),
        reduction="none",
        ignore_index=-100,
    ).view(bsz, tlen)

    valid = (shift_labels != -100).to(flat_loss.dtype)
    token_cnt = valid.sum(dim=1).clamp_min(1.0)
    per_sample_mean = (flat_loss * valid).sum(dim=1) / token_cnt
    loss_sum = per_sample_mean.sum()
    return per_sample_mean, loss_sum


def attribution_param_list(module: nn.Module, mode: str = "lora") -> List[torch.nn.Parameter]:
    """返回稳定参数顺序，保证梯度向量拼接布局一致。"""
    return list(iter_attribution_parameters(module, mode))


def iter_attribution_parameters(
    module: nn.Module, mode: str = "lora"
) -> Iterator[torch.nn.Parameter]:
    """
    选择用于归因内积的参数集合。

    mode:
      - "lora": parameters whose name suggests LoRA adapters (typical PEFT).
      - "all": every parameter (caller may toggle requires_grad afterwards).
    """
    if mode == "all":
        for p in module.parameters():
            yield p
        return
    if mode != "lora":
        raise ValueError("mode must be 'lora' or 'all'")
    for name, p in module.named_parameters():
        ln = name.lower()
        if "lora" in ln:
            yield p


def grad_vector(
    module: nn.Module,
    param_mode: str = "lora",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """将参数梯度拼成 1-D 向量（无梯度参数以 0 填充）。"""
    return grad_vector_for_param_list(
        attribution_param_list(module, param_mode), module, dtype
    )


def grad_vector_for_param_list(
    param_list: List[torch.nn.Parameter],
    module: nn.Module,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """按 param_list 顺序拼接梯度，作为统一向量表示。"""
    if not param_list:
        dev = next(module.parameters()).device
        return torch.zeros(1, device=dev, dtype=dtype)
    total_dim = sum(p.numel() for p in param_list)
    dev = param_list[0].device
    out = torch.zeros(total_dim, device=dev, dtype=dtype)
    offset = 0
    for p in param_list:
        n = p.numel()
        if p.grad is not None:
            out[offset : offset + n] = p.grad.detach().reshape(-1).to(dtype)
        offset += n
    return out


def grad_dot_cosine(
    g_a: torch.Tensor, g_b: torch.Tensor, eps: float = 1e-12
) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 (点积, 余弦相似度)。"""
    dot = (g_a * g_b).sum()
    na = torch.norm(g_a)
    nb = torch.norm(g_b)
    cos = dot / (na * nb + eps)
    return dot, cos


def in_run_shapley_first_order(
    learning_rate: float,
    dot_val_train: torch.Tensor,
) -> torch.Tensor:
    """定理 3：φ = -η * ∇ℓ(w, z^(val)) · ∇ℓ(w, z)。"""
    return -float(learning_rate) * dot_val_train


def hessian_vector_product_val_loss(
    loss_val: torch.Tensor,
    param_list: List[torch.nn.Parameter],
    v_flat: torch.Tensor,
) -> torch.Tensor:
    """
    计算 H_val @ v，其中 H_val 是验证损失对参数的 Hessian。

    使用 Pearlmutter 形式的 HVP：
      H v = ∇_w ( (∇ℓ(w, z_val))^T v )
    """
    grads = torch.autograd.grad(
        loss_val,
        param_list,
        create_graph=True,
        allow_unused=True,
    )
    parts_g: List[torch.Tensor] = []
    for p, g in zip(param_list, grads):
        if g is None:
            parts_g.append(torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
        else:
            parts_g.append(g.reshape(-1))
    g_flat = torch.cat(parts_g)
    v = v_flat.to(device=g_flat.device, dtype=g_flat.dtype)
    dot_gv = (g_flat * v).sum()
    hv_tuple = torch.autograd.grad(
        dot_gv,
        param_list,
        retain_graph=False,
        allow_unused=True,
    )
    hv_parts: List[torch.Tensor] = []
    for p, h in zip(param_list, hv_tuple):
        if h is None:
            z = torch.zeros(p.numel(), device=p.device, dtype=torch.float32)
        else:
            z = h.reshape(-1).to(torch.float32)
        hv_parts.append(z)
    return torch.cat(hv_parts, dim=0)


def in_run_shapley_second_order_interaction(
    learning_rate: float,
    g_z: torch.Tensor,
    Hv: torch.Tensor,
) -> torch.Tensor:
    """Eq.(3) 二阶项：(η²/2) * g_z^T H v。"""
    return (float(learning_rate) ** 2 / 2.0) * (g_z * Hv).sum()


def in_run_shapley_first_plus_second_eq3(
    learning_rate: float,
    g_val: torch.Tensor,
    g_z: torch.Tensor,
    Hv: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    单步 Eq.(3)：合并一阶与二阶贡献。
    返回 (总贡献, 一阶项, 二阶项)。
    """
    t1 = -float(learning_rate) * (g_val * g_z).sum()
    t2 = in_run_shapley_second_order_interaction(learning_rate, g_z, Hv)
    return t1 + t2, t1, t2


def ghost_first_order_dots_linear(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    train_count: int,
) -> torch.Tensor:
    """
    在一次反传内计算一阶点积 ``g_train · g_val``（ghost 风格）。

    约定：batch 最后一个样本是验证点，前 train_count 个是训练样本。
    输出：长度为 train_count 的张量，每项是对应训练样本与验证样本的梯度点积。
    """
    if train_count <= 0:
        return torch.zeros(0, device=input_ids.device, dtype=torch.float32)

    # 只选择含可训练权重/偏置的线性层，降低 hook 与计算开销。
    target_modules: List[nn.Linear] = []
    for m in model.modules():
        if not isinstance(m, nn.Linear):
            continue
        direct = list(m.parameters(recurse=False))
        if any(p.requires_grad for p in direct):
            target_modules.append(m)

    if not target_modules:
        return torch.zeros(train_count, device=input_ids.device, dtype=torch.float32)

    fwd_inputs: Dict[int, torch.Tensor] = {}
    bwd_grads: Dict[int, torch.Tensor] = {}
    handles = []

    def _fwd_hook(mod: nn.Module, args, _out):
        if not args:
            return
        x = args[0]
        if torch.is_tensor(x):
            fwd_inputs[id(mod)] = x.detach()

    def _bwd_hook(mod: nn.Module, _grad_in, grad_out):
        if not grad_out:
            return
        gy = grad_out[0]
        if torch.is_tensor(gy):
            bwd_grads[id(mod)] = gy.detach()

    for mod in target_modules:
        handles.append(mod.register_forward_hook(_fwd_hook))
        handles.append(mod.register_full_backward_hook(_bwd_hook))

    try:
        model.zero_grad(set_to_none=True)
        _, loss_sum = forward_sum_per_sample_mean_loss_causal_lm(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss_sum.backward()

        dots = torch.zeros(train_count, device=input_ids.device, dtype=torch.float32)
        val_idx = train_count

        for mod in target_modules:
            mid = id(mod)
            if mid not in fwd_inputs or mid not in bwd_grads:
                continue

            x = fwd_inputs[mid]
            dy = bwd_grads[mid]
            if x.dim() == 2:
                x = x.unsqueeze(1)
            if dy.dim() == 2:
                dy = dy.unsqueeze(1)
            if x.dim() != 3 or dy.dim() != 3:
                continue

            # x: [B, T, I], dy: [B, T, O]
            x = x.to(torch.float32)
            dy = dy.to(torch.float32)

            x_train = x[:train_count]
            dy_train = dy[:train_count]
            x_val = x[val_idx]
            dy_val = dy[val_idx]

            # 权重梯度内积展开（避免显式构造每个样本的 dW）。
            m_dy = torch.einsum("sto,vo->stv", dy_train, dy_val)
            m_x = torch.einsum("sti,vi->stv", x_train, x_val)
            dots = dots + (m_dy * m_x).sum(dim=(1, 2))

            # Optional bias term if trainable.
            if mod.bias is not None and mod.bias.requires_grad:
                b_train = dy_train.sum(dim=1)  # [S, O]
                b_val = dy_val.sum(dim=0)      # [O]
                dots = dots + (b_train * b_val.unsqueeze(0)).sum(dim=1)

        model.zero_grad(set_to_none=True)
        return dots
    finally:
        for h in handles:
            h.remove()


def ghost_dots_with_probe_vector_linear(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    probe_vec_flat: torch.Tensor,
    param_list: List[torch.nn.Parameter],
) -> torch.Tensor:
    """
    在一次反传内计算每个样本与探针向量的点积 ``g_sample · probe_vec``。
    probe_vec_flat 的拼接顺序必须与 param_list 完全一致。
    """
    batch_size = int(input_ids.shape[0])
    if batch_size <= 0:
        return torch.zeros(0, device=input_ids.device, dtype=torch.float32)

    # 记录每个参数在扁平向量中的切片区间，便于快速取出对应探针子向量。
    p_slice: Dict[int, Tuple[int, int]] = {}
    offset = 0
    for p in param_list:
        n = p.numel()
        p_slice[id(p)] = (offset, offset + n)
        offset += n

    if probe_vec_flat.numel() != offset:
        raise ValueError(
            f"probe_vec_flat size mismatch: got {probe_vec_flat.numel()}, expected {offset}"
        )

    # 只保留与 param_list 有交集的线性层。
    target_modules: List[nn.Linear] = []
    for m in model.modules():
        if not isinstance(m, nn.Linear):
            continue
        direct = list(m.parameters(recurse=False))
        if any(id(p) in p_slice for p in direct):
            target_modules.append(m)

    if not target_modules:
        return torch.zeros(batch_size, device=input_ids.device, dtype=torch.float32)

    fwd_inputs: Dict[int, torch.Tensor] = {}
    bwd_grads: Dict[int, torch.Tensor] = {}
    handles = []

    def _fwd_hook(mod: nn.Module, args, _out):
        if not args:
            return
        x = args[0]
        if torch.is_tensor(x):
            fwd_inputs[id(mod)] = x.detach()

    def _bwd_hook(mod: nn.Module, _grad_in, grad_out):
        if not grad_out:
            return
        gy = grad_out[0]
        if torch.is_tensor(gy):
            bwd_grads[id(mod)] = gy.detach()

    for mod in target_modules:
        handles.append(mod.register_forward_hook(_fwd_hook))
        handles.append(mod.register_full_backward_hook(_bwd_hook))

    try:
        model.zero_grad(set_to_none=True)
        _, loss_sum = forward_sum_per_sample_mean_loss_causal_lm(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss_sum.backward()

        probe = probe_vec_flat.to(device=input_ids.device, dtype=torch.float32)
        dots = torch.zeros(batch_size, device=input_ids.device, dtype=torch.float32)

        for mod in target_modules:
            mid = id(mod)
            if mid not in fwd_inputs or mid not in bwd_grads:
                continue
            x = fwd_inputs[mid]
            dy = bwd_grads[mid]
            if x.dim() == 2:
                x = x.unsqueeze(1)
            if dy.dim() == 2:
                dy = dy.unsqueeze(1)
            if x.dim() != 3 or dy.dim() != 3:
                continue

            x = x.to(torch.float32)
            dy = dy.to(torch.float32)

            # 权重项：<dY^T X, M> = sum_t dY[t] · (M @ X[t])。
            if mod.weight is not None and id(mod.weight) in p_slice:
                s, e = p_slice[id(mod.weight)]
                m_w = probe[s:e].reshape_as(mod.weight).to(torch.float32)  # [O, I]
                proj = torch.einsum("bti,oi->bto", x, m_w)
                dots = dots + (dy * proj).sum(dim=(1, 2))

            # Bias contribution if present.
            if mod.bias is not None and id(mod.bias) in p_slice:
                s, e = p_slice[id(mod.bias)]
                m_b = probe[s:e].reshape_as(mod.bias).to(torch.float32)  # [O]
                dots = dots + (dy.sum(dim=1) * m_b.unsqueeze(0)).sum(dim=1)

        model.zero_grad(set_to_none=True)
        return dots
    finally:
        for h in handles:
            h.remove()


def grad_vector_sum_per_sample_causal_lm_losses(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    param_list: List[torch.nn.Parameter],
) -> torch.Tensor:
    """
    返回 ``sum_i mean_token_ce_i`` 的梯度向量。
    其中每个 mean_token_ce_i 与单样本 language modeling loss（ignore_index=-100）保持一致。

    等价于逐样本求梯度后求和，但这里通过一次 batched backward 完成。
    """
    model.zero_grad(set_to_none=True)
    _, loss_sum = forward_sum_per_sample_mean_loss_causal_lm(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    loss_sum.backward()
    g = grad_vector_for_param_list(param_list, model, torch.float32).detach()
    model.zero_grad(set_to_none=True)
    return g
