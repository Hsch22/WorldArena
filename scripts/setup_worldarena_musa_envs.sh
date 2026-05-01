#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${WORLDARENA_ROOT:-/datapool/husicheng/WorldArena}"
ENV_ROOT="${WORLDARENA_ENV_ROOT:-/datapool/env/worldarena}"
MUSA_BASE="${WORLDARENA_MUSA_BASE:-/datapool/env/memcam-musa}"
PYTHON_BIN="${WORLDARENA_PYTHON_BIN:-python3.10}"
MIRROR="${PIP_MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple}"
PROXY_ENV="${PROXY_ENV:-/home/mccuseradmin/.config/mihomo/proxy-env.sh}"
REQ_DIR="${ENV_ROOT}/requirements"
FAILED_INSTALLS="${ENV_ROOT}/failed_installs.txt"
FAILED_IMPORTS="${ENV_ROOT}/failed_imports.txt"

export PS4='+ [$(date +%F_%T)] '
set -x

mkdir -p "${ENV_ROOT}" "${REQ_DIR}" "${ROOT}/logs/env_setup"
: > "${FAILED_INSTALLS}"
: > "${FAILED_IMPORTS}"

source_musa_runtime() {
  export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
  export PATH="${MUSA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${MUSA_BASE}/lib/mkl:${MUSA_BASE}/lib/musa:/usr/mpi/gcc/openmpi-4.1.7a1/lib:${MUSA_HOME}/lib:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
  export MTHREADS_VISIBLE_DEVICES="${MTHREADS_VISIBLE_DEVICES:-all}"
  export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
  export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
  export TORCH_USE_MUSA_DOUBLE_CAST="${TORCH_USE_MUSA_DOUBLE_CAST:-1}"
  export WORLDARENA_ENABLE_MUSA_CUDA_ALIAS="${WORLDARENA_ENABLE_MUSA_CUDA_ALIAS:-1}"
  export DS_ACCELERATOR="${DS_ACCELERATOR:-musa}"
}

clear_proxy() {
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
}

enable_proxy() {
  if [ -f "${PROXY_ENV}" ]; then
    # shellcheck disable=SC1090
    source "${PROXY_ENV}"
    curl -I --connect-timeout 15 www.google.com || true
  fi
}

run_with_fallback() {
  local label="$1"
  shift
  echo "[worldarena-env] ${label}: domestic mirror first"
  set +e
  (
    clear_proxy
    PIP_INDEX_URL="${MIRROR}" "$@"
  )
  local rc=$?
  set -e
  if [ "${rc}" -eq 0 ]; then
    return 0
  fi
  echo "[worldarena-env] ${label}: mirror path failed with rc=${rc}; enabling proxy"
  enable_proxy
  "$@"
}

pip_install() {
  local py="$1"
  shift
  source_musa_runtime
  run_with_fallback "${py} pip $*" "${py}" -m pip "$@"
}

musa_site_packages() {
  "${MUSA_BASE}/bin/python" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
}

venv_site_packages() {
  local py="$1"
  "${py}" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
}

verify_musa_base() {
  source_musa_runtime
  "${MUSA_BASE}/bin/python" - <<'PY'
import torchada  # noqa: F401
import torch
import torch_musa

print("MUSA base python ok")
print("torch", torch.__version__)
print("torch_musa", getattr(torch_musa, "__version__", "unknown"))
print("torch.version.cuda", torch.version.cuda)
print("torch.version.musa", getattr(torch.version, "musa", None))
print("musa available", torch.musa.is_available())
print("musa count", torch.musa.device_count())
x = torch.ones(1, device="cuda")
print("cuda alias tensor device", x.device)
PY
}

write_requirements() {
  "${PYTHON_BIN}" - "${ROOT}/ENVIRONMENT_VERSIONS.md" "${REQ_DIR}" <<'PY'
from pathlib import Path
import re
import sys

versions = Path(sys.argv[1])
out_dir = Path(sys.argv[2])

skip_names = {
    "bitsandbytes",
    "cuda-bindings",
    "cuda-pathfinder",
    "cupy-cuda12x",
    "deepspeed",
    "flash-attn",
    "flash-attn-interface",
    "mamba-ssm",
    "torch",
    "torch-musa",
    "torchada",
    "torchaudio",
    "torchvision",
    "xformers",
}
skip_prefixes = ("nvidia-", "cuda-", "cupy-")

sections = {}
current = None
in_code = False
for raw in versions.read_text().splitlines():
    if raw.startswith("## .venv_"):
        current = raw.split()[1]
        sections[current] = []
        in_code = False
        continue
    if current and raw.strip() == "```text":
        in_code = True
        continue
    if current and raw.strip() == "```":
        in_code = False
        continue
    if current and in_code and raw.strip():
        line = raw.strip()
        if current == ".venv_worldarena_jepa" and line == "numpy==2.2.6":
            line = "numpy==1.26.4"
        sections[current].append(line)

def pkg_name(req: str) -> str:
    if req.startswith("-e "):
        return "editable"
    left = re.split(r"\s*@\s*|==|>=|<=|~=|!=|>|<", req, maxsplit=1)[0]
    return left.strip().lower().replace("_", "-")

for section, lines in sections.items():
    kept = []
    skipped = []
    for line in lines:
        name = pkg_name(line)
        if line.startswith("-e "):
            skipped.append(line)
            continue
        if name in skip_names or any(name.startswith(prefix) for prefix in skip_prefixes):
            skipped.append(line)
            continue
        kept.append(line)

    (out_dir / f"{section}.txt").write_text("\n".join(kept) + "\n")
    (out_dir / f"{section}.skipped.txt").write_text("\n".join(skipped) + "\n")
    print(section, "kept", len(kept), "skipped", len(skipped))
PY
}

create_env() {
  local section="$1"
  local venv="${ENV_ROOT}/${section}"
  local py="${venv}/bin/python"

  source_musa_runtime
  if [ ! -x "${py}" ]; then
    virtualenv -p "${PYTHON_BIN}" "${venv}"
  fi

  pip_install "${py}" install -U pip setuptools wheel packaging

  local site
  site="$(venv_site_packages "${py}")"
  local musa_site
  musa_site="$(musa_site_packages)"
  {
    printf '%s\n' "${musa_site}"
    if [ -d "${MUSA_BASE}/src/DeepSpeed" ]; then
      printf '%s\n' "${MUSA_BASE}/src/DeepSpeed"
    fi
  } > "${site}/worldarena_musa_base.pth"

  mkdir -p "${venv}/etc/profile.d"
  cat > "${venv}/etc/profile.d/worldarena_musa.sh" <<EOF
# Source this after activating the venv.
export MUSA_HOME="\${MUSA_HOME:-/usr/local/musa}"
export PATH="\${MUSA_HOME}/bin:\${PATH}"
export LD_LIBRARY_PATH="${MUSA_BASE}/lib/mkl:${MUSA_BASE}/lib/musa:/usr/mpi/gcc/openmpi-4.1.7a1/lib:\${MUSA_HOME}/lib:/usr/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-}"
export MTHREADS_VISIBLE_DEVICES="\${MTHREADS_VISIBLE_DEVICES:-all}"
export MUSA_VISIBLE_DEVICES="\${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_MUSA_ALLOC_CONF="\${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_USE_MUSA_DOUBLE_CAST="\${TORCH_USE_MUSA_DOUBLE_CAST:-1}"
export WORLDARENA_ENABLE_MUSA_CUDA_ALIAS="\${WORLDARENA_ENABLE_MUSA_CUDA_ALIAS:-1}"
export DS_ACCELERATOR="\${DS_ACCELERATOR:-musa}"
EOF

  if ! grep -q 'worldarena MUSA profile' "${venv}/bin/activate"; then
    cat >> "${venv}/bin/activate" <<'EOF'

# worldarena MUSA profile
if [ -n "${VIRTUAL_ENV:-}" ] && [ -f "${VIRTUAL_ENV}/etc/profile.d/worldarena_musa.sh" ]; then
  . "${VIRTUAL_ENV}/etc/profile.d/worldarena_musa.sh"
fi
EOF
  fi

  local req="${REQ_DIR}/${section}.txt"
  if [ -s "${req}" ]; then
    if ! pip_install "${py}" install --no-deps -r "${req}"; then
      echo "[worldarena-env] batch install failed for ${section}; retrying one-by-one"
      while IFS= read -r requirement; do
        [ -n "${requirement}" ] || continue
        if ! pip_install "${py}" install --no-deps "${requirement}"; then
          printf '%s %s\n' "${section}" "${requirement}" >> "${FAILED_INSTALLS}"
        fi
      done < "${req}"
    fi
  fi
}

write_sitecustomize() {
  local section="$1"
  local py="${ENV_ROOT}/${section}/bin/python"
  local site
  site="$(venv_site_packages "${py}")"
  cat > "${site}/worldarena_musa_bootstrap.py" <<'PY'
"""WorldArena MUSA bootstrap.

This keeps CUDA-oriented WorldArena code running on Moore Threads MUSA by
loading torchada before user imports torch and enabling the cuda availability
alias only inside these WorldArena virtual environments.
"""
import os

try:
    import torchada  # noqa: F401
    import torch

    if os.environ.get("WORLDARENA_ENABLE_MUSA_CUDA_ALIAS", "1") != "0":
        if hasattr(torch, "musa") and torch.musa.is_available():
            torch.cuda.is_available = torch.musa.is_available
            torch.cuda.device_count = torch.musa.device_count
            torch.cuda.current_device = torch.musa.current_device
            torch.cuda.set_device = torch.musa.set_device
            torch.cuda.synchronize = torch.musa.synchronize
            torch.cuda.empty_cache = torch.musa.empty_cache
except Exception as exc:  # pragma: no cover - startup compatibility path
    if os.environ.get("WORLDARENA_STRICT_MUSA_BOOTSTRAP") == "1":
        raise
    if os.environ.get("WORLDARENA_VERBOSE_MUSA_BOOTSTRAP") == "1":
        print(f"[worldarena_musa_bootstrap] skipped: {exc}")
PY
  local pth="${site}/worldarena_musa_base.pth"
  grep -qxF "${MUSA_BASE}/src/DeepSpeed" "${pth}" 2>/dev/null || {
    if [ -d "${MUSA_BASE}/src/DeepSpeed" ]; then
      printf '%s\n' "${MUSA_BASE}/src/DeepSpeed" >> "${pth}"
    fi
  }
  grep -qxF "import worldarena_musa_bootstrap" "${pth}" 2>/dev/null || \
    printf '%s\n' "import worldarena_musa_bootstrap" >> "${pth}"
}

install_special_packages() {
  local base_py="${ENV_ROOT}/.venv_worldarena/bin/python"
  local jepa_py="${ENV_ROOT}/.venv_worldarena_jepa/bin/python"

  pip_install "${base_py}" install --no-deps -e "${ROOT}/video_quality/processing/sam3" || \
    printf '%s %s\n' ".venv_worldarena" "editable sam3" >> "${FAILED_INSTALLS}"

  source_musa_runtime
  if ! "${jepa_py}" - <<'PY'
try:
    import videojedi  # noqa: F401
except Exception:
    raise SystemExit(1)
PY
  then
    if [ -f "${ROOT}/video_quality/JEDi/dist/videojedi-0.1.3-py3-none-any.whl" ]; then
      pip_install "${jepa_py}" install --no-deps "${ROOT}/video_quality/JEDi/dist/videojedi-0.1.3-py3-none-any.whl" || \
        printf '%s %s\n' ".venv_worldarena_jepa" "local videojedi wheel" >> "${FAILED_INSTALLS}"
    fi
  fi
}

verify_env() {
  local section="$1"
  local py="${ENV_ROOT}/${section}/bin/python"
  source_musa_runtime
  case "${section}" in
    .venv_worldarena)
      "${py}" - <<'PY' || printf '%s\n' ".venv_worldarena imports" >> "${FAILED_IMPORTS}"
import torch
import torch_musa
import cv2
import decord
import numpy
import PIL
import torchvision
import transformers
import sam3

print("base ok", torch.__version__, getattr(torch.version, "musa", None), torch.cuda.is_available(), torch.cuda.device_count())
print("base tensor", torch.ones(1, device="cuda").device)
PY
      ;;
    .venv_worldarena_vlm)
      "${py}" - <<'PY' || printf '%s\n' ".venv_worldarena_vlm imports" >> "${FAILED_IMPORTS}"
import torch
import cv2
import decord
import moviepy
import open_clip
import qwen_vl_utils
import transformers

print("vlm ok", torch.__version__, getattr(torch.version, "musa", None), torch.cuda.is_available(), torch.cuda.device_count())
print("vlm tensor", torch.ones(1, device="cuda").device)
PY
      ;;
    .venv_worldarena_jepa)
      "${py}" - <<'PY' || printf '%s\n' ".venv_worldarena_jepa imports" >> "${FAILED_IMPORTS}"
import torch
import cv2
import decord
import timm
import vjepa

try:
    import videojedi
except Exception:
    videojedi = None

print("jepa ok", torch.__version__, getattr(torch.version, "musa", None), torch.cuda.is_available(), torch.cuda.device_count(), videojedi is not None)
print("jepa tensor", torch.ones(1, device="cuda").device)
PY
      ;;
    .venv_worldarena_embodied)
      PYTHONPATH="${ROOT}/embodied_task:${PYTHONPATH:-}" "${py}" - <<'PY' || printf '%s\n' ".venv_worldarena_embodied imports" >> "${FAILED_IMPORTS}"
import torch
import accelerate
import deepspeed
import diffusers
import transformers
import wan

print("embodied ok", torch.__version__, getattr(torch.version, "musa", None), torch.cuda.is_available(), torch.cuda.device_count())
print("embodied tensor", torch.ones(1, device="cuda").device)
PY
      ;;
  esac
}

main() {
  echo "[worldarena-env] start $(date)"
  echo "[worldarena-env] root ${ROOT}"
  echo "[worldarena-env] env root ${ENV_ROOT}"
  echo "[worldarena-env] musa base ${MUSA_BASE}"

  verify_musa_base
  write_requirements

  create_env ".venv_worldarena"
  create_env ".venv_worldarena_vlm"
  create_env ".venv_worldarena_jepa"
  create_env ".venv_worldarena_embodied"

  install_special_packages

  write_sitecustomize ".venv_worldarena"
  write_sitecustomize ".venv_worldarena_vlm"
  write_sitecustomize ".venv_worldarena_jepa"
  write_sitecustomize ".venv_worldarena_embodied"

  verify_env ".venv_worldarena"
  verify_env ".venv_worldarena_vlm"
  verify_env ".venv_worldarena_jepa"
  verify_env ".venv_worldarena_embodied"

  echo "[worldarena-env] skipped CUDA/NVIDIA-only requirements:"
  for file in "${REQ_DIR}"/.*.skipped.txt; do
    echo "== ${file}"
    sed -n '1,200p' "${file}"
  done

  if [ -s "${FAILED_INSTALLS}" ] || [ -s "${FAILED_IMPORTS}" ]; then
    echo "[worldarena-env] completed with issues"
    sed -n '1,200p' "${FAILED_INSTALLS}"
    sed -n '1,200p' "${FAILED_IMPORTS}"
    exit 2
  fi

  echo "[worldarena-env] completed successfully $(date)"
}

main "$@"
