"""Rating Eval 流水线配置与结果类型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from ..data.selectors import DEFAULT_SELECT_FUNC


@dataclass
class RatingEvalConfig:
    """Rating Eval 流水线配置。"""

    model_path: str
    adapter_path: str
    data_path: str
    data_copy_index_path: str
    data_output_path: str
    data_select_func: str = DEFAULT_SELECT_FUNC
    select_ratio: float = 0.9
    result_dir: Optional[str] = None
    shapley_score_path: Optional[str] = None
    device: str = "cuda"
    max_samples: Optional[int] = None
    max_length: Optional[int] = None
    model_dtype: Optional[str] = None
    grad_params: str = "lora"
    val_sample_index: int = 0
    exclude_val_from_train: bool = True
    learning_rate: Optional[float] = None
    second_order: bool = True
    ghost_first_order: bool = True
    ghost_batch_size: int = 16
    interaction_scope: str = "all_scored"
    sort_by: str = "contribution_score"
    score_key: str = "contribution_score"
    skip_shapley: bool = False
    shapley_extra_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RatingEvalResult:
    """流水线运行结果。"""

    data_copy_index_path: str
    shapley_score_path: str
    data_output_indexed_path: str
    data_output_plain_path: str
    selected_count: int
    total_count: int
    run_config_path: str
    meta: Dict[str, Any]
