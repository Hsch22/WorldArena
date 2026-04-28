#!/bin/bash
set -euo pipefail

MODEL_NAME=${1:?model name required}
VIDEO_DIR=${2:?video dir required}
SUMMARY_JSON=${3:?summary json required}
METRICS=${4:-all}
# Optional: pass a custom config path; defaults to the repo config
CONFIG_PATH=${5:-}

ROOT_DIR=$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$ROOT_DIR/../worldarena_runtime_env.sh"
PY="$ROOT_DIR/VLM_judge.py"
PYTHON_BIN="${WORLDARENA_VLM_PY:?WORLDARENA_VLM_PY is not set}"
OUTPUT_ROOT="$ROOT_DIR/output_VLM"
TMP_ROOT="$ROOT_DIR/tmp_VLM"
DEFAULT_CONFIG="$ROOT_DIR/config/config.yaml"

# Use provided config path if set, otherwise default
CONFIG_ARG=${CONFIG_PATH:-$DEFAULT_CONFIG}

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$ROOT_DIR/../.venv_worldarena_vlm/bin:$PATH"

"$PYTHON_BIN" "$PY" \
  --model_name "$MODEL_NAME" \
  --video_dir "$VIDEO_DIR" \
  --summary_json "$SUMMARY_JSON" \
  --metrics "$METRICS" \
  --num_frames 16 \
  --output_root "$OUTPUT_ROOT" \
  --tmp_root "$TMP_ROOT" \
  --config_path "$CONFIG_ARG"
