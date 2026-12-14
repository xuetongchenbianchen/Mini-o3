#!/usr/bin/env bash
# Usage: source scripts/activate_env.sh
_minio3_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MINIO3_CACHE_ROOT="$(realpath -m -- "$_minio3_root/.cache/minio3")"
export UV_CACHE_DIR="$MINIO3_CACHE_ROOT/uv"
export UV_PYTHON_INSTALL_DIR="$MINIO3_CACHE_ROOT/python"
export UV_PYTHON_BIN_DIR="$MINIO3_CACHE_ROOT/bin"
export PIP_CACHE_DIR="$MINIO3_CACHE_ROOT/pip"
export XDG_CACHE_HOME="$MINIO3_CACHE_ROOT/xdg"
export HF_HOME="$MINIO3_CACHE_ROOT/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$MINIO3_CACHE_ROOT/torch"
export TORCH_EXTENSIONS_DIR="$MINIO3_CACHE_ROOT/torch_extensions"
export TRITON_CACHE_DIR="$MINIO3_CACHE_ROOT/triton"
export VLLM_CACHE_ROOT="$MINIO3_CACHE_ROOT/vllm"
export CUDA_CACHE_PATH="$MINIO3_CACHE_ROOT/cuda"
export NUMBA_CACHE_DIR="$MINIO3_CACHE_ROOT/numba"
export TMPDIR="$MINIO3_CACHE_ROOT/tmp"
export WANDB_DIR="$MINIO3_CACHE_ROOT/wandb"
export WANDB_CACHE_DIR="$MINIO3_CACHE_ROOT/wandb/cache"
export WANDB_CONFIG_DIR="$MINIO3_CACHE_ROOT/wandb/config"
export WANDB_DATA_DIR="$MINIO3_CACHE_ROOT/wandb/data"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
# The repository pins FA 2.8.2 with xFormers 0.0.30. Its older version guard
# requires this upstream-supported opt-out; check_env.py checks the real kernel.
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,::1,169.254.169.254,mirrors.aliyun.com,registry.npmmirror.com,cdn.npmmirror.com"
export no_proxy="$NO_PROXY"
mkdir -p "$TMPDIR" "$HF_DATASETS_CACHE" "$WANDB_DIR" "$XDG_CACHE_HOME"
# A short symlink keeps Ray's Unix socket names below Linux's path limit.
_minio3_ray_directory="$(realpath -m -- "${MINIO3_RAY_RUN_DIR:-$MINIO3_CACHE_ROOT/ray}")"
_minio3_ray_link="/tmp/m3r-$(printf '%s' "$_minio3_ray_directory" | cksum | cut -d ' ' -f 1)"
mkdir -p "$_minio3_ray_directory"
if [[ ! -e "$_minio3_ray_link" && ! -L "$_minio3_ray_link" ]]; then
    ln -s "$_minio3_ray_directory" "$_minio3_ray_link" 2>/dev/null || true
fi
if [[ "$(readlink -f -- "$_minio3_ray_link")" == "$_minio3_ray_directory" ]]; then
    export RAY_TMPDIR="$_minio3_ray_link"
else
    echo "Ray temporary path is occupied: $_minio3_ray_link" >&2
    unset _minio3_root _minio3_ray_link _minio3_ray_directory
    return 1 2>/dev/null || exit 1
fi
unset _minio3_ray_link _minio3_ray_directory
if [[ ! -f "$MINIO3_CACHE_ROOT/env/bin/activate" ]]; then
    echo "Mini-o3 environment is missing; run bash scripts/setup_env.sh" >&2
    unset _minio3_root
    return 1 2>/dev/null || exit 1
fi
source "$MINIO3_CACHE_ROOT/env/bin/activate"
if [[ -r "$MINIO3_CACHE_ROOT/reward-api.env" ]]; then
    source "$MINIO3_CACHE_ROOT/reward-api.env"
fi
case ":$PATH:" in
    *":$MINIO3_CACHE_ROOT/tools/bin:"*) ;;
    *) export PATH="$MINIO3_CACHE_ROOT/tools/bin:$PATH" ;;
esac
if [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    case ":$PATH:" in
        *":$CUDA_HOME/bin:"*) ;;
        *) export PATH="$PATH:$CUDA_HOME/bin" ;;
    esac
fi
unset _minio3_root
