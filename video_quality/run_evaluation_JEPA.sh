#!/bin/bash
set -euo pipefail
# Usage: run_evaluation_JEPA.sh <GEN_VIDEO_DIR> <GT_VIDEO_DIR>

GEN_VIDEO_DIR=${1:-}
GT_VIDEO_DIR=${2:-${WORLDARENA_JEPA_GT_DIR:-}}
if [ -z "$GEN_VIDEO_DIR" ] || [ -z "$GT_VIDEO_DIR" ]; then
	echo "Usage: $0 <GEN_VIDEO_DIR> <GT_VIDEO_DIR>"
	exit 1
fi

ROOT_DIR=$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUTPUT_ROOT="$ROOT_DIR/output_JEDi"
source "$ROOT_DIR/../worldarena_runtime_env.sh"
PYTHON_BIN="${WORLDARENA_JEPA_PY:?WORLDARENA_JEPA_PY is not set}"

cd "$ROOT_DIR/JEDi"
export PATH="$ROOT_DIR/../.venv_worldarena_jepa/bin:$PATH"

"$PYTHON_BIN" batch.py \
	--real_dir "$GT_VIDEO_DIR" \
	--gen_dir "$GEN_VIDEO_DIR" \
    --output_root "$OUTPUT_ROOT" 
