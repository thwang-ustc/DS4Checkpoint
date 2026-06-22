#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

print_help() {
  cat <<'EOF'
用法:
  run_checkpoint_shapley.sh [参数]

必填:
  --lora_path PATH
  --reasoning_train_json PATH

可选:
  --model_path PATH
  --result_dir DIR
  --no_second_order
  -h, --help
EOF
}

LORA_PATH=""
REASONING_TRAIN_JSON=""
MODEL_PATH=""
RESULT_DIR="output/shapley"
OUTPUT_JSONL=""
MAX_SAMPLES=""
DEVICE="cuda"
SECOND_ORDER="true"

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
    --lora_path) require_value "$1" "${2:-}"; LORA_PATH="$2"; shift 2 ;;
    --reasoning_train_json) require_value "$1" "${2:-}"; REASONING_TRAIN_JSON="$2"; shift 2 ;;
    --model_path) require_value "$1" "${2:-}"; MODEL_PATH="$2"; shift 2 ;;
    --result_dir) require_value "$1" "${2:-}"; RESULT_DIR="$2"; shift 2 ;;
    --output_jsonl) require_value "$1" "${2:-}"; OUTPUT_JSONL="$2"; shift 2 ;;
    --max_samples) require_value "$1" "${2:-}"; MAX_SAMPLES="$2"; shift 2 ;;
    --device) require_value "$1" "${2:-}"; DEVICE="$2"; shift 2 ;;
    --no_second_order) SECOND_ORDER="false"; shift ;;
    --python_bin) require_value "$1" "${2:-}"; PYTHON_BIN="$2"; shift 2 ;;
    -h|--help) print_help; exit 0 ;;
    *) echo "[ERROR] 未知参数: $1" >&2; print_help; exit 1 ;;
  esac
done

if [[ -z "${LORA_PATH}" || -z "${REASONING_TRAIN_JSON}" ]]; then
  print_help; exit 1
fi

CMD=(
  "${PYTHON_BIN}" -m data_shapley.core
  --lora_path "${LORA_PATH}"
  --reasoning_train_json "${REASONING_TRAIN_JSON}"
  --result_dir "${RESULT_DIR}"
  --device "${DEVICE}"
)

if [[ -n "${MODEL_PATH}" ]]; then CMD+=(--base_model_path "${MODEL_PATH}"); fi
if [[ -n "${OUTPUT_JSONL}" ]]; then CMD+=(--output_jsonl "${OUTPUT_JSONL}"); fi
if [[ -n "${MAX_SAMPLES}" ]]; then CMD+=(--max_samples "${MAX_SAMPLES}"); fi
if [[ "${SECOND_ORDER}" == "false" ]]; then CMD+=(--no-second_order); fi

cd "${PROJECT_DIR}"
mkdir -p "${RESULT_DIR}"
echo "[INFO] 命令: ${CMD[*]}"
"${CMD[@]}"
