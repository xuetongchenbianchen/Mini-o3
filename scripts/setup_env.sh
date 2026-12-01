#!/usr/bin/env bash
# All Python installations, environments and download caches live in .cache.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
cache_root="$project_root/.cache/minio3"
export UV_CACHE_DIR="$cache_root/uv"
export UV_PYTHON_INSTALL_DIR="$cache_root/python"
export UV_PYTHON_BIN_DIR="$cache_root/bin"
export PIP_CACHE_DIR="$cache_root/pip"
export TMPDIR="$cache_root/tmp"
mkdir -p "$cache_root"/{tools,wheels,tmp,logs,python,bin}

# The current container has an unavailable proxy. Scope direct connections to
# this installer; leave the calling shell's network settings untouched.
if [[ "${MINIO3_DIRECT_NETWORK:-1}" == 1 ]]; then
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
fi
package_index="${MINIO3_PYPI_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
python_mirror="${MINIO3_PYTHON_MIRROR:-https://registry.npmmirror.com/-/binary/python-build-standalone}"
uv_bin="$cache_root/tools/bin/uv"
if [[ ! -x "$uv_bin" ]]; then
    python3 -m pip install --no-cache-dir --disable-pip-version-check \
        --index-url "$package_index" --target "$cache_root/tools" uv==0.9.18
fi
"$uv_bin" python install 3.11.13 --mirror "$python_mirror"
if [[ ! -x "$cache_root/env/bin/python" ]]; then
    "$uv_bin" venv --python 3.11.13 "$cache_root/env"
fi
source scripts/activate_env.sh
export UV_LINK_MODE=copy
"$uv_bin" pip install --python "$VIRTUAL_ENV/bin/python" \
    --index-url "$package_index" --find-links "$cache_root/wheels" \
    -r requirements-repro.txt

flash_wheel="$cache_root/wheels/flash_attn-2.8.2+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
if [[ ! -s "$flash_wheel" ]]; then
    curl -fL --retry 3 --connect-timeout 15 \
        'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.2/flash_attn-2.8.2+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl' \
        -o "$flash_wheel.part"
    mv "$flash_wheel.part" "$flash_wheel"
fi
"$uv_bin" pip install --python "$VIRTUAL_ENV/bin/python" --no-deps "$flash_wheel"
"$uv_bin" pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --no-build-isolation -e .
# Provide python -m pip as well as uv for normal interactive use.
"$uv_bin" pip install --python "$VIRTUAL_ENV/bin/python" --index-url "$package_index" pip==25.1.1
if [[ ! -f "$VIRTUAL_ENV/pip.conf" ]]; then
    printf '[global]\nindex-url = %s\ndisable-pip-version-check = true\n' "$package_index" > "$VIRTUAL_ENV/pip.conf"
fi
"$uv_bin" pip check --python "$VIRTUAL_ENV/bin/python"
"$uv_bin" pip freeze --python "$VIRTUAL_ENV/bin/python" > "$cache_root/requirements.lock.txt"
python scripts/check_env.py
echo "Activate with: source $project_root/scripts/activate_env.sh"
