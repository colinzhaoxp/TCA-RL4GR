#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:?Usage: build_gold_features.sh <nq|msmarco> <tu|pq> [gpus] [extra args...]}"
ENCODING="${2:?Usage: build_gold_features.sh <nq|msmarco> <tu|pq> [gpus] [extra args...]}"
GPUS="${3:-${CUDA_VISIBLE_DEVICES:-0}}"
shift "$(( $# >= 3 ? 3 : $# ))"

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

CUDA_VISIBLE_DEVICES="${GPUS}" "${ACCELERATE_BIN}" launch \
  --num_processes="${NUM_PROCESSES}" --main_process_port="${PORT}" \
  "${SCRIPT_DIR}/build_gold_features.py" --dataset "${DATASET}" --encoding "${ENCODING}" "$@"
