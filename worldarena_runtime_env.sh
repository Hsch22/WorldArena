#!/usr/bin/env bash

export WORLDARENA_ROOT="/share/project/husicheng/WorldArena"
export WORLDARENA_CACHE_DIR="/share/project/husicheng/WorldArena/models"
export CACHE_DIR="/share/project/husicheng/WorldArena/models"

export CUDA_HOME="/usr/local/cuda"
export CONDA_ENV_DIR="/share/project/tanhuajie/miniconda3/envs/husicheng"
export LD_LIBRARY_PATH="/share/project/tanhuajie/miniconda3/envs/husicheng/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

export PYTHONPATH="/share/project/husicheng/WorldArena/video_quality:/share/project/husicheng/WorldArena/video_quality/submodel/dinov2:/share/project/husicheng/WorldArena/embodied_task:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export UV_LINK_MODE=copy
export UV_TORCH_BACKEND=cu128

export WORLDARENA_BASE_PY="/share/project/husicheng/WorldArena/.venv_worldarena/bin/python"
export WORLDARENA_VLM_PY="/share/project/husicheng/WorldArena/.venv_worldarena_vlm/bin/python"
export WORLDARENA_JEPA_PY="/share/project/husicheng/WorldArena/.venv_worldarena_jepa/bin/python"
export WORLDARENA_EMBODIED_PY="/share/project/husicheng/WorldArena/.venv_worldarena_embodied/bin/python"

export WORLDARENA_BASE_PYTHON="$WORLDARENA_BASE_PY"
export WORLDARENA_VLM_PYTHON="$WORLDARENA_VLM_PY"
export WORLDARENA_JEPA_PYTHON="$WORLDARENA_JEPA_PY"
export WORLDARENA_EMBODIED_PYTHON="$WORLDARENA_EMBODIED_PY"

export WORLDARENA_MODELS="/share/project/husicheng/WorldArena/models"
export WORLDARENA_EMBODIED_MODELS="/share/project/husicheng/WorldArena/embodied_task/models"
export WORLDARENA_DATA_ROOT="/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted"
export WORLDARENA_DATA_SNAPSHOT="/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/modelscope_snapshot"
export WORLDARENA_TRACK2_TEST_DATA="/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/track2_data_engine_test"
export WORLDARENA_TRACK2_VALIDATION_DATA="/share/project/husicheng/WorldArena/embodied_task/data/WorldArena_WorldScore/extracted/track2_data_engine_validation"
export WORLDARENA_VIDEO_QUALITY_CONFIG="/share/project/husicheng/WorldArena/video_quality/config/config.yaml"
export WORLDARENA_EMBODIED_TRAIN_CONFIG="/share/project/husicheng/WorldArena/embodied_task/policy_conf/VPP_wan_train.yaml"
export WORLDARENA_EMBODIED_EVAL_CONFIG="/share/project/husicheng/WorldArena/embodied_task/policy_conf/wan_evaluate.yaml"
