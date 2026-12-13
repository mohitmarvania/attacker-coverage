# Environment for every shell and SLURM job in this project.
# Source it before anything else: it reads the site settings, loads any environment
# modules and keeps every cache, temporary file and tool config inside the project
# folder, so nothing is written under the home directory.
#
# Site settings come from the environment or from scripts/site_env.sh, which is not
# part of the repository (copy scripts/site_env.example.sh and fill it in):
#   ENV_MODULES         modules to load with `module load`, for example a Python 3.12
#                       module; leave empty if Python 3.12 is already on the PATH
#   MODEL_WEIGHTS_HOME  Hugging Face home that holds the model snapshots under hub/;
#                       configs/serving.yaml and configs/models.yaml refer to it

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_ROOT="$PROJECT_ROOT/.cache"
export PROJECT_ROOT CACHE_ROOT

if [ -f "$PROJECT_ROOT/scripts/site_env.sh" ]; then
    source "$PROJECT_ROOT/scripts/site_env.sh"
fi
if [ -n "${ENV_MODULES:-}" ]; then
    module load $ENV_MODULES
fi
if [ -n "${MODEL_WEIGHTS_HOME:-}" ]; then
    export MODEL_WEIGHTS_HOME
fi

export TMPDIR="$PROJECT_ROOT/.tmp"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export XDG_CONFIG_HOME="$CACHE_ROOT/config"
export XDG_DATA_HOME="$CACHE_ROOT/share"

export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export PIP_REQUIRE_VIRTUALENV=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONNOUSERSITE=1

# Offline by default: models are downloaded only after approval, never as a
# side effect of loading one.
export HF_HOME="$CACHE_ROOT/huggingface"
export HF_HUB_OFFLINE=1

export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
export VLLM_CONFIG_ROOT="$CACHE_ROOT/vllm_config"
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export TRITON_HOME="$CACHE_ROOT/triton_home"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export TORCH_HOME="$CACHE_ROOT/torch"
export CUDA_CACHE_PATH="$CACHE_ROOT/nv"
export FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
export TILELANG_CACHE_DIR="$CACHE_ROOT/tilelang"
export QUACK_HOME="$CACHE_ROOT/quack"

mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$PIP_CACHE_DIR" \
    "$HF_HOME" "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT" "$TRITON_HOME" "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$FLASHINFER_WORKSPACE_BASE" \
    "$TILELANG_CACHE_DIR" "$QUACK_HOME"

if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
