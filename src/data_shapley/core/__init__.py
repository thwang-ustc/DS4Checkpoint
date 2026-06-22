"""In-Run Data Shapley 核心算法。"""

from .accumulation import accumulate_in_run_shapley_for_batch, set_trainable_for_grad
from .checkpoint import main as run_checkpoint_cli
from .checkpoint import run_fixed_checkpoint
from .gradients import (
    attribution_param_list,
    grad_dot_cosine,
    grad_vector,
    grad_vector_for_param_list,
    grad_vector_sum_per_sample_causal_lm_losses,
    ghost_dots_with_probe_vector_linear,
    ghost_first_order_dots_linear,
    hessian_vector_product_val_loss,
    in_run_shapley_first_order,
    in_run_shapley_first_plus_second_eq3,
    in_run_shapley_second_order_interaction,
    iter_attribution_parameters,
)

__all__ = [
    "accumulate_in_run_shapley_for_batch",
    "attribution_param_list",
    "grad_dot_cosine",
    "grad_vector",
    "grad_vector_for_param_list",
    "grad_vector_sum_per_sample_causal_lm_losses",
    "ghost_dots_with_probe_vector_linear",
    "ghost_first_order_dots_linear",
    "hessian_vector_product_val_loss",
    "in_run_shapley_first_order",
    "in_run_shapley_first_plus_second_eq3",
    "in_run_shapley_second_order_interaction",
    "iter_attribution_parameters",
    "run_checkpoint_cli",
    "run_fixed_checkpoint",
    "set_trainable_for_grad",
]
