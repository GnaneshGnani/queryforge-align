#!/usr/bin/env bash
set -eu
set -o pipefail

source /fs/nexus-scratch/gnanesh/script.sh
export HF_HOME=/fs/nexus-scratch/gnanesh/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export WANDB_PROJECT=queryforge-align
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -n 65535 || true

PROJECT_DIR=/fs/nexus-scratch/gnanesh/queryforge-align
LOG_DIR=/fs/nexus-scratch/gnanesh/run_logs/queryforge_full_base
MARKER_DIR="${LOG_DIR}/markers"
mkdir -p "${LOG_DIR}" "${MARKER_DIR}"

run_step() {
  local name="$1"
  shift
  local marker="${MARKER_DIR}/${name}.done"
  local log="${LOG_DIR}/${name}.log"
  if [ -f "${marker}" ]; then
    echo "[skip] ${name}"
    return 0
  fi
  echo "[start] ${name} $(date)"
  "$@" 2>&1 | tee -a "${log}"
  local status=${PIPESTATUS[0]}
  if [ "${status}" -ne 0 ]; then
    echo "[failed] ${name} status=${status} $(date)" | tee -a "${log}"
    return "${status}"
  fi
  touch "${marker}"
  echo "[done] ${name} $(date)" | tee -a "${log}"
}

cd "${PROJECT_DIR}"

run_step base_spider_eval_full \
  python3 -u src/eval/run_eval.py \
    --config configs/eval_base_gamma_a5000_4gpu.yaml \
    --output-dir artifacts/runs/base_spider_eval_full

run_step spider_report_full \
  python3 -u src/reporting/reports.py \
    --run artifacts/runs/base_spider_eval_full \
    --run artifacts/runs/sft_spider_eval \
    --run artifacts/runs/simpo_spider_eval \
    --output-dir reports/spider_full

echo "[complete] QueryForge full base evaluation $(date)"
