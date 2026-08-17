#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:?Usage: run.sh <nq|msmarco> <tu|pq> [experiment] [gpus] [extra args...]}"
ENCODING="${2:?Usage: run.sh <nq|msmarco> <tu|pq> [experiment] [gpus] [extra args...]}"
EXPERIMENT="${3:-tca_token_absolute_hit_global}"
GPUS="${4:-${CUDA_VISIBLE_DEVICES:-0}}"
shift "$(( $# >= 4 ? 4 : $# ))"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  DEFAULT_PYTHON="${REPO_ROOT}/.venv/bin/python"
  DEFAULT_ACCELERATE="${REPO_ROOT}/.venv/bin/accelerate"
else
  DEFAULT_PYTHON="$(command -v python)"
  DEFAULT_ACCELERATE="$(command -v accelerate)"
fi
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
ACCELERATE_BIN="${ACCELERATE_BIN:-${DEFAULT_ACCELERATE}}"
IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
NUM_PROCESSES="${NUM_PROCESSES:-${#GPU_ARRAY[@]}}"
PORT="${MAIN_PROCESS_PORT:-$(${PYTHON_BIN} -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')}"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
PAPER_DATASET="${DATASET}"
if [[ "${DATASET}" == "msmarco" ]]; then
  PAPER_DATASET="ms"
fi
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/tca-grpo/${PAPER_DATASET}-${ENCODING}/${EXPERIMENT}/${TIMESTAMP}}"
mkdir -p "${OUTPUT_DIR}"

echo "TCA-GRPO profile=${PAPER_DATASET}-${ENCODING} experiment=${EXPERIMENT} gpus=${GPUS} output=${OUTPUT_DIR}"
CUDA_VISIBLE_DEVICES="${GPUS}" "${ACCELERATE_BIN}" launch \
  --num_processes="${NUM_PROCESSES}" --main_process_port="${PORT}" \
  "${SCRIPT_DIR}/train_grpo.py" \
  --dataset "${DATASET}" --encoding "${ENCODING}" \
  --experiment_mode "${EXPERIMENT}" --output_dir "${OUTPUT_DIR}" "$@" \
  2>&1 | tee "${OUTPUT_DIR}/train.log"
