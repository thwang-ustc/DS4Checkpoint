# Data Shapley

在固定 checkpoint 上对 LLM 微调数据做 **In-Run Data Shapley** 评估，并按贡献分数筛选高价值样本。

本包（PyPI 名 `data-shapley`）实现论文 *Data Shapley in One Training Run* 中的局部估计：在单个权重快照 `w` 上，用梯度近似每条训练样本对验证点 loss 的贡献，再据此清洗或重采样数据。

**仓库地址：** [https://github.com/thwang-ustc/DS4Checkpoint](https://github.com/thwang-ustc/DS4Checkpoint)

**快速安装：**

```bash
pip install git+https://github.com/thwang-ustc/DS4Checkpoint.git
```

---

## 目录

- [项目结构](#项目结构)
- [安装](#安装)
- [数据格式](#数据格式)
- [用法概览](#用法概览)
- [命令行指南](#命令行指南)
- [Python API 指南](#python-api-指南)
- [筛选策略](#筛选策略)
- [输出文件](#输出文件)
- [核心算法](#核心算法)
- [环境依赖](#环境依赖)

---

## 项目结构

```
DS4Checkpoint/
├── README.md
├── pyproject.toml
├── scripts/                        # Shell 入口
│   ├── run_rating_eval.sh          # 完整流水线
│   ├── run_checkpoint_shapley.sh   # 仅固定 checkpoint 评估
│   └── filter_by_score.sh          # 按分数过滤（仅 messages）
└── src/data_shapley/               # Python 包
    ├── cli.py                      # 完整流水线 CLI
    ├── pipeline/                   # 端到端流水线
    ├── data/                       # 读写、规范化、筛选
    ├── core/                       # Shapley 核心算法
    │   ├── checkpoint.py           # 固定 checkpoint 评估
    │   └── training.py             # 训练内逐步累积
    └── evaluation/                 # 评估接口封装
```

---

## 安装

**环境要求：** Python 3.10+，建议使用带 CUDA 的 GPU。

### 能否通过 pip 安装？


| 方式                    | 命令                                                                 | 说明                                                |
| --------------------- | ------------------------------------------------------------------ | ------------------------------------------------- |
| **从 GitHub 直接安装（推荐）** | `pip install git+https://github.com/thwang-ustc/DS4Checkpoint.git` | 无需手动 clone，pip 会自动拉取源码并安装                         |
| **从本地源码安装**           | `pip install .` 或 `pip install -e .`                               | 先 `git clone` 仓库，再在项目根目录执行                        |
| **从 PyPI 安装**         | `pip install data-shapley`                                         | 包名已定为 `data-shapley`，**当前尚未发布到 PyPI**；发布后可直接使用此命令 |


安装完成后，可通过以下方式验证：

```bash
python -c "import data_shapley; print(data_shapley.__file__)"
data-shapley --help
```

### 方式一：pip 从 GitHub 安装（最简单）

```bash
pip install git+https://github.com/thwang-ustc/DS4Checkpoint.git
```

需要分数分布直方图时，安装可视化可选依赖：

```bash
pip install "data-shapley[viz] @ git+https://github.com/thwang-ustc/DS4Checkpoint.git"
```

指定分支或标签（可选）：

```bash
pip install git+https://github.com/thwang-ustc/DS4Checkpoint.git@main
```

### 方式二：克隆仓库后本地安装

```bash
git clone https://github.com/thwang-ustc/DS4Checkpoint.git
cd DS4Checkpoint
pip install -e .
```

- `pip install -e .`：可编辑模式，改源码后无需重装，适合开发调试
- `pip install .`：普通安装，将包复制到 site-packages

可选可视化依赖：

```bash
pip install -e ".[viz]"
```

### 方式三：不安装，仅设置 PYTHONPATH

若只想临时运行、不写入环境：

```bash
git clone https://github.com/thwang-ustc/DS4Checkpoint.git
cd DS4Checkpoint
export PYTHONPATH="$(pwd)/src"
python -m data_shapley --help
```

### 安装后如何使用

安装成功后，包内模块名为 `data_shapley`，并注册命令行入口 `data-shapley`（与 `python -m data_shapley` 等价）。

**命令行（完整流水线）：**

```bash
data-shapley \
  --model_path /path/to/base_model \
  --adapter_path /path/to/lora \
  --data_path /path/to/train.json \
  --data_copy_index_path output/train_indexed.json \
  --data_output_path output/selected
```

**Python 中 import：**

```python
from data_shapley import RatingEvalConfig, run_rating_eval_pipeline
```

更多用法见下文 [用法概览](#用法概览) 与 [Python API 指南](#python-api-指南)。

---

## 数据格式

### 支持的文件类型


| 扩展名      | 说明                        |
| -------- | ------------------------- |
| `.json`  | JSON 数组，每个元素为一条样本（`dict`） |
| `.jsonl` | 每行一个 JSON 对象              |


流水线在内部会将 `.jsonl` 转为 `.json` 再送入 Shapley 评估。

### 输入样本字段

每条样本为 JSON 对象，核心要求：**包含可直接用于 Shapley 评估的 `messages` 问答对**（见 `core/preprocessing.py`）。

#### 推荐格式：完整 `messages` 问答对

```json
[
  {
    "messages": [
      {
        "role": "user",
        "content": "You are analyzing a user-item match for the following CDs and Vinyl:\n**Item**: \"Abbey Road\"\n\n## Summary Statistics\n- **User's Average Rating**: 4.2\n- **Item's Average Rating**: 4.8\n\n## Task\nProvide reasoning about whether this user would like the item."
      },
      {
        "role": "assistant",
        "content": "The user tends to prefer classic rock albums with high production quality. Abbey Road matches their taste profile.\n<conclusion>Strong match.</conclusion>"
      }
    ]
  }
]
```

流水线会**直接使用**上述 `messages` 作为模型输入，不再转换为评分预测（`Predicted Rating`）格式。

#### 兼容格式：`selected_response` 补全 assistant

若 `messages` 中只有 `user`，可用 `selected_response` 自动补全 assistant 轮次：

```json
[
  {
    "messages": [
      {
        "role": "user",
        "content": "You are analyzing a user-item match for the following CDs and Vinyl:\n**Item**: \"Abbey Road\"\n\n## Summary Statistics\n- **User's Average Rating**: 4.2\n- **Item's Average Rating**: 4.8\n\n## Task\nProvide reasoning about whether this user would like the item."
      }
    ],
    "selected_response": "The user tends to prefer classic rock albums with high production quality. Abbey Road matches their taste profile.\n<conclusion>Strong match.</conclusion>"
  }
]
```

#### 编号字段 `source_index`（可选）

- 流水线第一步会自动写入 `source_index`（从 0 递增）。
- 若输入已含该字段，则保留原值。
- 后续分数文件中的 `sample_index` 与此字段对齐。

### 编号后的数据副本

`--data_copy_index_path` 输出示例：

```json
[
  {
    "source_index": 0,
    "messages": [
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "..."}
    ]
  }
]
```

### Shapley 分数文件（JSONL）

默认路径：`{result_dir}/checkpoint_data_shapley.jsonl`，每行一条：

```json
{
  "sample_index": 0,
  "built_index": 0,
  "contribution_score": -0.00312,
  "contribution_zscore": -1.24,
  "checkpoint_local_phi_1st": -0.00280,
  "checkpoint_local_phi_2nd": -0.00032,
  "checkpoint_local_phi_total": -0.00312,
  "in_run_shapley_1st": -0.00280,
  "in_run_shapley_2nd": -0.00032,
  "in_run_shapley_eq3_total": -0.00312,
  "dot_val_train": 0.0412,
  "dot_train_hess_batch": -0.0081,
  "cosine_similarity": 0.67,
  "loss": 1.23,
  "leave_one_out_score": -0.00312,
  "val_loss": 0.98
}
```

筛选时默认读取 `contribution_score` 与 `sample_index`。

### 筛选后的输出

假设 `--data_output_path output/selected`，将生成：

`**output/selected_indexed.json**`（保留 `source_index`）：

```json
[
  {
    "source_index": 2,
    "messages": [...]
  }
]
```

`**output/selected_plain.json**`（移除 `source_index`）：

```json
[
  {
    "messages": [...]
  }
]
```

---

## 用法概览

本包提供 **三种** 使用方式，按场景选择：


| 方式              | 入口                            | 适用场景                         |
| --------------- | ----------------------------- | ---------------------------- |
| 完整流水线           | `python -m data_shapley`      | 编号 → 打分 → 筛选 → 导出，一步完成       |
| 仅 checkpoint 评估 | `python -m data_shapley.core` | 只需 Shapley 分数，自行后续处理         |
| 仅按分数过滤          | `python -m data_shapley.data` | 已有分数文件，快速筛出负贡献样本的 `messages` |


对应 Shell 脚本见 `scripts/` 目录。

---

## 命令行指南

### 1. 完整流水线（推荐）

```bash
python -m data_shapley \
  --model_path /path/to/base_model \
  --adapter_path /path/to/lora \
  --data_path /path/to/train.json \
  --data_copy_index_path output/train_indexed.json \
  --data_output_path output/selected \
  --data_select_func select_negative
```

或使用脚本：

```bash
bash scripts/run_rating_eval.sh \
  --model_path /path/to/base_model \
  --adapter_path /path/to/lora \
  --data_path /path/to/train.json \
  --data_copy_index_path output/train_indexed.json \
  --data_output_path output/selected \
  --data_select_func select_negative \
  --select_ratio 0.9 \
  --result_dir output/shapley \
  --max_samples 1000 \
  --no_second_order
```

**流水线步骤：**

1. 原始数据增加 `source_index` 并保存副本
2. 在固定 LoRA checkpoint 上计算 Data Shapley 分数
3. 按 `data_select_func` 筛选样本
4. 输出含编号 / 不含编号两份数据

#### 完整流水线参数

**必填**


| 参数                       | 说明                                            |
| ------------------------ | --------------------------------------------- |
| `--model_path`           | 基础模型路径                                        |
| `--adapter_path`         | LoRA 适配器目录                                    |
| `--data_path`            | 原始训练数据（`.json` / `.jsonl`）                    |
| `--data_copy_index_path` | 增加 `source_index` 后的副本路径                      |
| `--data_output_path`     | 筛选结果基路径（生成 `*_indexed.json` 与 `*_plain.json`） |


**数据筛选**


| 参数                   | 默认值                  | 说明                      |
| -------------------- | -------------------- | ----------------------- |
| `--data_select_func` | `select_negative`    | 筛选策略，见 [筛选策略](#筛选策略)    |
| `--select_ratio`     | `0.9`                | `select_by_ratio` 时保留比例 |
| `--score_key`        | `contribution_score` | 分数 JSONL 中用于筛选的字段名      |


**Shapley 评估**


| 参数                                                         | 默认值                   | 说明                                 |
| ---------------------------------------------------------- | --------------------- | ---------------------------------- |
| `--result_dir`                                             | 自动推断                  | Shapley 结果目录                       |
| `--shapley_score_path`                                     | 自动推断                  | 分数 JSONL 输出路径                      |
| `--skip_shapley`                                           | `false`               | 跳过打分，仅用已有分数文件筛选                    |
| `--device`                                                 | `cuda`                | 计算设备                               |
| `--max_samples`                                            | 无限制                   | 最多评估样本数                            |
| `--max_length`                                             | 从 LoRA `args.json` 读取 | 最大序列长度                             |
| `--model_dtype`                                            | 从 LoRA `args.json` 读取 | `float16` / `bfloat16` / `float32` |
| `--grad_params`                                            | `lora`                | 梯度计算范围：`lora` 或 `all`              |
| `--val_sample_index`                                       | `0`                   | 用作验证点 z^(val) 的样本下标                |
| `--exclude_val_from_train` / `--no-exclude_val_from_train` | `true`                | 验证样本是否参与训练集打分                      |
| `--learning_rate`                                          | 从 LoRA 配置读取           | 定理中的 η                             |
| `--second_order` / `--no-second_order`                     | `true`                | 是否包含二阶 Hessian 交互项                 |
| `--ghost_first_order` / `--no-ghost_first_order`           | `true`                | 一阶是否用 ghost 反传加速                   |
| `--ghost_batch_size`                                       | `16`                  | ghost 打分批大小                        |
| `--interaction_scope`                                      | `all_scored`          | 二阶交互集：`batch_like` 或 `all_scored`  |
| `--sort_by`                                                | `contribution_score`  | 分数文件排序字段                           |


---

### 2. 仅固定 checkpoint 评估

不筛选数据，只输出 Shapley 分数：

```bash
python -m data_shapley.core \
  --lora_path /path/to/lora \
  --base_model_path /path/to/base_model \
  --reasoning_train_json /path/to/train.json \
  --result_dir output/shapley \
  --output_jsonl output/shapley/checkpoint_data_shapley.jsonl \
  --max_samples 500 \
  --val_sample_index 0 \
  --no-second_order
```

或使用脚本：

```bash
bash scripts/run_checkpoint_shapley.sh \
  --lora_path /path/to/lora \
  --model_path /path/to/base_model \
  --reasoning_train_json /path/to/train.json \
  --result_dir output/shapley
```

**说明：**

- `--base_model_path` 可省略，默认从 `adapter_config.json` 的 `base_model_name_or_path` 读取。
- `--max_length`、`--model_dtype`、`--learning_rate` 等未指定时，会尝试从 LoRA 目录下的 `args.json` 自动补全。
- `--sort_by` 可选：`contribution_score`、`contribution_zscore`、`cosine_similarity`、`loss`、`sample_index` 等。

---

### 3. 仅按分数过滤（messages 精简版）

适用于已有分数文件，只需导出负贡献样本的 `messages` 字段：

```bash
python -m data_shapley.data \
  --score-file output/shapley/checkpoint_data_shapley.jsonl \
  --eval-file output/train_indexed.jsonl \
  --output-file output/filtered_messages.json \
  --score-key contribution_score
```

或使用脚本：

```bash
bash scripts/filter_by_score.sh \
  --score-file output/shapley/checkpoint_data_shapley.jsonl \
  --eval-file output/train_indexed.jsonl \
  --output-file output/filtered_messages.json
```

**注意：** 此入口固定保留 `contribution_score < 0` 的样本，且输出仅含 `messages` 字段。若需其他筛选策略，请使用完整流水线或 Python API 中的 `apply_select_func`。

---

## Python API 指南

安装或设置 `PYTHONPATH=src` 后，可直接 import 使用。

### 完整流水线

```python
from data_shapley import RatingEvalConfig, run_rating_eval_pipeline

result = run_rating_eval_pipeline(RatingEvalConfig(
    model_path="/path/to/base_model",
    adapter_path="/path/to/lora",
    data_path="/path/to/train.json",
    data_copy_index_path="output/train_indexed.json",
    data_output_path="output/selected",
    data_select_func="select_negative",   # 默认
    select_ratio=0.9,
    result_dir="output/shapley",
    max_samples=1000,
    second_order=True,
    val_sample_index=0,
    exclude_val_from_train=True,
))

print(result.selected_count, "/", result.total_count)
print(result.shapley_score_path)
print(result.data_output_indexed_path)
print(result.data_output_plain_path)
print(result.meta)
```

**跳过 Shapley、仅筛选已有分数：**

```python
result = run_rating_eval_pipeline(RatingEvalConfig(
    model_path="/path/to/base_model",
    adapter_path="/path/to/lora",
    data_path="/path/to/train.json",
    data_copy_index_path="output/train_indexed.json",
    data_output_path="output/selected",
    skip_shapley=True,
    shapley_score_path="output/shapley/checkpoint_data_shapley.jsonl",
))
```

---

### 仅 checkpoint 评估

```python
from data_shapley import run_fixed_checkpoint_shapley

score_path = run_fixed_checkpoint_shapley(
    model_path="/path/to/base_model",
    adapter_path="/path/to/lora",
    data_path="/path/to/train.json",
    result_dir="output/shapley",
    output_jsonl="output/shapley/checkpoint_data_shapley.jsonl",
    max_samples=500,
    second_order=False,
    val_sample_index=0,
    grad_params="lora",
)
print(score_path)
```

---

### 数据读写与编号

```python
from data_shapley import (
    load_dataset,
    save_dataset,
    copy_with_index,
    normalize_for_shapley,
    add_source_index,
    strip_source_index,
)

# 读取
records, fmt = load_dataset("data/train.json")

# 单条规范化（补 messages / selected_response）
record = normalize_for_shapley(records[0])

# 批量编号并保存副本
indexed = copy_with_index("data/train.json", "output/train_indexed.json")

# 移除编号
plain = strip_source_index(indexed)
save_dataset(plain, "output/train_plain.json", fmt="json")
```

---

### 按策略筛选

```python
from data_shapley import (
    apply_select_func,
    select_negative,
    select_positive,
    select_by_ratio,
    load_dataset,
)

records, _ = load_dataset("output/train_indexed.json")

# 方式 A：按名称调用
selected = apply_select_func(
    "select_negative",
    records,
    "output/shapley/checkpoint_data_shapley.jsonl",
    score_key="contribution_score",
)

# 方式 B：直接调用策略函数
from data_shapley.data.selectors import load_score_rows
score_rows = load_score_rows("output/shapley/checkpoint_data_shapley.jsonl")
selected = select_by_ratio(records, score_rows, ratio=0.8)
```

---

### 自定义筛选策略

在 `src/data_shapley/data/selectors.py` 中新增函数并注册：

```python
def select_top_k(records, score_rows, *, k=100, score_key="contribution_score", index_key="sample_index"):
    sorted_rows = sorted(score_rows, key=lambda x: float(x[score_key]))
    keep_indices = {int(r[index_key]) for r in sorted_rows[:k]}
    by_index = {int(r.get("source_index", i)): r for i, r in enumerate(records)}
    return [by_index[i] for i in sorted(keep_indices) if i in by_index]

# 注册到 DATA_SELECT_FUNCS 后即可通过 --data_select_func select_top_k 使用
```

---

## 筛选策略

默认策略为 `**select_negative**`。


| 名称                    | 规则                                                  | 典型用途                       |
| --------------------- | --------------------------------------------------- | -------------------------- |
| `select_negative`（默认） | 保留 `contribution_score < 0`                         | 保留对验证 loss **有益**的样本       |
| `select_positive`     | 保留 `contribution_score >= 0`                        | 保留对验证 loss **不利**的样本（排查噪声） |
| `select_by_ratio`     | 按 `contribution_score` **降序**，保留前 `select_ratio` 比例 | Top-K 比例筛选                 |


扩展方式：在 `selectors.py` 中新增函数并注册到 `DATA_SELECT_FUNCS`。

---

## 输出文件

假设 `--data_output_path output/selected`，`--result_dir output/shapley`：


| 文件                                                    | 说明                                               |
| ----------------------------------------------------- | ------------------------------------------------ |
| `output/train_indexed.json`                           | 带 `source_index` 的数据副本（`--data_copy_index_path`） |
| `output/shapley/checkpoint_data_shapley.jsonl`        | 每条样本的 Shapley 分数                                 |
| `output/shapley/checkpoint_data_shapley.summary.json` | 评估汇总（top5 / bottom5 等）                           |
| `output/shapley/image/`                               | 分数分布直方图（需安装 matplotlib）                          |
| `output/shapley/rating_eval_pipeline.run_config.json` | 完整流水线运行配置                                        |
| `output/selected_indexed.json`                        | 筛选结果（含 `source_index`）                           |
| `output/selected_plain.json`                          | 筛选结果（不含 `source_index`）                          |


---

## 核心算法

固定 checkpoint 评估实现于 `core/checkpoint.py`，对应论文 **Data Shapley in One Training Run**：

- **定理 3（一阶）**：φ ≈ −η ∇ℓ(w, z^val) · ∇ℓ(w, z)
- **定理 4 / Eq.(3)（二阶）**：在一阶基础上加入 Hessian–向量交互项

说明：

- 单 checkpoint 模式是**局部一步更新**的近似，不是训练全程累积。
- 全程累积见 `core/training.py`。
- 默认 `contribution_score` 为二阶开启时的 `eq3_total`，关闭二阶时等同一阶项。

---

## 环境依赖

- Python 3.10+
- PyTorch, transformers, peft, tqdm, numpy
- matplotlib（可选，分数直方图）
- GPU 推荐

