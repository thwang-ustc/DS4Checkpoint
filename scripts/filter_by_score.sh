#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

SCORE_FILE=""
EVAL_FILE=""
OUTPUT_FILE=""
SCORE_KEY="contribution_score"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --score-file) SCORE_FILE="$2"; shift 2 ;;
    --eval-file) EVAL_FILE="$2"; shift 2 ;;
    --output-file) OUTPUT_FILE="$2"; shift 2 ;;
    --score-key) SCORE_KEY="$2"; shift 2 ;;
    *) echo "[ERROR] 未知参数: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${SCORE_FILE}" || -z "${EVAL_FILE}" || -z "${OUTPUT_FILE}" ]]; then
  echo "用法: filter_by_score.sh --score-file PATH --eval-file PATH --output-file PATH"
  exit 1
fi

cd "${PROJECT_DIR}"
"${PYTHON_BIN}" -m data_shapley.data \
  --score-file "${SCORE_FILE}" \
  --eval-file "${EVAL_FILE}" \
  --output-file "${OUTPUT_FILE}" \
  --score-key "${SCORE_KEY}"
