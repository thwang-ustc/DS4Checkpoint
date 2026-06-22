#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

# 确保 src 布局可被 import
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

print_help() {
  cat <<'EOF'
用法:
  run_rating_eval.sh [参数]

必填:
  --model_path PATH
  --adapter_path PATH
  --data_path PATH
  --data_copy_index_path PATH
  --data_output_path PATH

可选:
  --data_select_func NAME     select_negative | select_positive | select_by_ratio
  --select_ratio FLOAT
  --result_dir DIR
  --skip_shapley
  --no_second_order
  -h, --help
EOF
}

MODEL_PATH=""
ADAPTER_PATH=""
DATA_PATH=""
DATA_COPY_INDEX_PATH=""
DATA_OUTPUT_PATH=""
DATA_SELECT_FUNC="select_negative"
SELECT_RATIO="0.9"
RESULT_DIR=""
SHAPLEY_SCORE_PATH=""
DEVICE="cuda"
MAX_SAMPLES=""
SECOND_ORDER="true"
SKIP_SHAPLEY="false"
EXTRA=()

require_value() {
  local flag="$1"
  local val="${2:-}"
  if [[ -z "${val}" || "${val}" == --* ]]; then
    echo "[ERROR] 参数 ${flag} 需要一个取值" >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model_path) require_value "$1" "${2:-}"; MODEL_PATH="$2"; shift 2 ;;
    --adapter_path) require_value "$1" "${2:-}"; ADAPTER_PATH="$2"; shift 2 ;;
    --data_path) require_value "$1" "${2:-}"; DATA_PATH="$2"; shift 2 ;;
    --data_copy_index_path) require_value "$1" "${2:-}"; DATA_COPY_INDEX_PATH="$2"; shift 2 ;;
    --data_output_path) require_value "$1" "${2:-}"; DATA_OUTPUT_PATH="$2"; shift 2 ;;
    --data_select_func) require_value "$1" "${2:-}"; DATA_SELECT_FUNC="$2"; shift 2 ;;
    --select_ratio) require_value "$1" "${2:-}"; SELECT_RATIO="$2"; shift 2 ;;
    --result_dir) require_value "$1" "${2:-}"; RESULT_DIR="$2"; shift 2 ;;
    --shapley_score_path) require_value "$1" "${2:-}"; SHAPLEY_SCORE_PATH="$2"; shift 2 ;;
    --device) require_value "$1" "${2:-}"; DEVICE="$2"; shift 2 ;;
    --max_samples) require_value "$1" "${2:-}"; MAX_SAMPLES="$2"; shift 2 ;;
    --no_second_order) SECOND_ORDER="false"; shift ;;
    --skip_shapley) SKIP_SHAPLEY="true"; shift ;;
    --python_bin) require_value "$1" "${2:-}"; PYTHON_BIN="$2"; shift 2 ;;
    -h|--help) print_help; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

if [[ -z "${MODEL_PATH}" || -z "${ADAPTER_PATH}" || -z "${DATA_PATH}" \
   || -z "${DATA_COPY_INDEX_PATH}" || -z "${DATA_OUTPUT_PATH}" ]]; then
  echo "[ERROR] 缺少必填参数" >&2
  print_help
  exit 1
fi

CMD=(
  "${PYTHON_BIN}" -m data_shapley
  --model_path "${MODEL_PATH}"
  --adapter_path "${ADAPTER_PATH}"
  --data_path "${DATA_PATH}"
  --data_copy_index_path "${DATA_COPY_INDEX_PATH}"
  --data_output_path "${DATA_OUTPUT_PATH}"
  --data_select_func "${DATA_SELECT_FUNC}"
  --select_ratio "${SELECT_RATIO}"
  --device "${DEVICE}"
)

if [[ -n "${RESULT_DIR}" ]]; then CMD+=(--result_dir "${RESULT_DIR}"); fi
if [[ -n "${SHAPLEY_SCORE_PATH}" ]]; then CMD+=(--shapley_score_path "${SHAPLEY_SCORE_PATH}"); fi
if [[ -n "${MAX_SAMPLES}" ]]; then CMD+=(--max_samples "${MAX_SAMPLES}"); fi
if [[ "${SECOND_ORDER}" == "false" ]]; then CMD+=(--no-second_order); fi
if [[ "${SKIP_SHAPLEY}" == "true" ]]; then CMD+=(--skip_shapley); fi
CMD+=("${EXTRA[@]}")

cd "${PROJECT_DIR}"
echo "[INFO] 命令: ${CMD[*]}"
"${CMD[@]}"
