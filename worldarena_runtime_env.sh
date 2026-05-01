#!/usr/bin/env bash

export WORLDARENA_ROOT="${WORLDARENA_ROOT:-/datapool/husicheng/WorldArena}"
export WORLDARENA_ENV_ROOT="${WORLDARENA_ENV_ROOT:-/datapool/env/worldarena}"
export WORLDARENA_MUSA_BASE="${WORLDARENA_MUSA_BASE:-/datapool/env/memcam-musa}"

export WORLDARENA_CACHE_DIR="${WORLDARENA_CACHE_DIR:-${WORLDARENA_ROOT}/models}"
export CACHE_DIR="${CACHE_DIR:-${WORLDARENA_CACHE_DIR}}"

export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export CUDA_HOME="${CUDA_HOME:-${MUSA_HOME}}"
export PATH="${MUSA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${WORLDARENA_MUSA_BASE}/lib/mkl:${WORLDARENA_MUSA_BASE}/lib/musa:/usr/mpi/gcc/openmpi-4.1.7a1/lib:${MUSA_HOME}/lib:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

export MTHREADS_VISIBLE_DEVICES="${MTHREADS_VISIBLE_DEVICES:-all}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_USE_MUSA_DOUBLE_CAST="${TORCH_USE_MUSA_DOUBLE_CAST:-1}"
export WORLDARENA_ENABLE_MUSA_CUDA_ALIAS="${WORLDARENA_ENABLE_MUSA_CUDA_ALIAS:-1}"
export DS_ACCELERATOR="${DS_ACCELERATOR:-musa}"

export PYTHONPATH="${WORLDARENA_ROOT}/video_quality:${WORLDARENA_ROOT}/video_quality/submodel/dinov2:${WORLDARENA_ROOT}/embodied_task:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export UV_LINK_MODE=copy
unset UV_TORCH_BACKEND

export WORLDARENA_BASE_PY="${WORLDARENA_ENV_ROOT}/.venv_worldarena/bin/python"
export WORLDARENA_VLM_PY="${WORLDARENA_ENV_ROOT}/.venv_worldarena_vlm/bin/python"
export WORLDARENA_JEPA_PY="${WORLDARENA_ENV_ROOT}/.venv_worldarena_jepa/bin/python"
export WORLDARENA_EMBODIED_PY="${WORLDARENA_ENV_ROOT}/.venv_worldarena_embodied/bin/python"

export WORLDARENA_BASE_PYTHON="$WORLDARENA_BASE_PY"
export WORLDARENA_VLM_PYTHON="$WORLDARENA_VLM_PY"
export WORLDARENA_JEPA_PYTHON="$WORLDARENA_JEPA_PY"
export WORLDARENA_EMBODIED_PYTHON="$WORLDARENA_EMBODIED_PY"

export WORLDARENA_MODELS="${WORLDARENA_ROOT}/models"
export WORLDARENA_EMBODIED_MODELS="${WORLDARENA_ROOT}/embodied_task/models"
export WORLDARENA_DATA_ROOT="${WORLDARENA_ROOT}/embodied_task/data/WorldArena_WorldScore/extracted"
export WORLDARENA_DATA_SNAPSHOT="${WORLDARENA_ROOT}/embodied_task/data/WorldArena_WorldScore/modelscope_snapshot"
export WORLDARENA_TRACK2_TEST_DATA="${WORLDARENA_DATA_ROOT}/track2_data_engine_test"
export WORLDARENA_TRACK2_VALIDATION_DATA="${WORLDARENA_DATA_ROOT}/track2_data_engine_validation"
export WORLDARENA_VIDEO_QUALITY_CONFIG="${WORLDARENA_ROOT}/video_quality/config/config.yaml"
export WORLDARENA_EMBODIED_TRAIN_CONFIG="${WORLDARENA_ROOT}/embodied_task/policy_conf/VPP_wan_train.yaml"
export WORLDARENA_EMBODIED_EVAL_CONFIG="${WORLDARENA_ROOT}/embodied_task/policy_conf/wan_evaluate.yaml"
