#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Install optional dependencies outside the TensorRT-LLM checkout.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
sg="${H3_SGLANG_RUNTIME:-$HOME/.local/share/minimax-h3/sglang-runtime}"
rt="${H3_TRT_RUNTIME:-$HOME/.local/share/minimax-h3/trtllm-runtime}"
if [[ ! -f "$sg/models.json" && -z "${H3_MODEL_DIR:-}" ]]; then
    echo "Set H3_MODEL_DIR to the directory containing Ref2VA/ and the four safetensors files" >&2
    exit 2
fi
mkdir -p "$sg" "$rt"
sg="$(realpath "$sg")"
rt="$(realpath "$rt")"
[[ "$sg" != "$rt" ]] || { echo "Select separate runtime directories" >&2; exit 2; }
command -v nvcc >/dev/null
if [[ ! -x "$rt/bootstrap/bin/uv" ]]; then
    python3 -m pip install --target "$rt/bootstrap" uv==0.13.14
fi
export UV_CACHE_DIR="$rt/uv-cache" UV_PYTHON_INSTALL_DIR="$rt/python"
export UV_HTTP_TIMEOUT=300 UV_SYSTEM_CERTS=1
uv="$rt/bootstrap/bin/uv"
py="$rt/venv/bin/python"
if [[ ! -x "$py" ]]; then
    "$uv" python install 3.12.16
    "$uv" venv --python 3.12.16 "$rt/venv"
fi
if [[ ! -x "$rt/media/bin/ffmpeg" ]]; then
    conda create --prefix "$rt/media" -c conda-forge ffmpeg=9.1.0 -y
fi
if [[ ! -x "$rt/toolchain/bin/x86_64-conda-linux-gnu-c++" ]]; then
    conda create --prefix "$rt/toolchain" -c conda-forge gxx_linux-64=14.4.0 -y
fi
ensure_source() {
    local dir="$1" url="$2" tag="$3" rev="$4"
    [[ -d "$dir/.git" ]] || git clone --depth 1 --branch "$tag" "$url" "$dir"
    [[ "$(git -C "$dir" rev-parse HEAD)" == "$rev" ]] ||
        { echo "Unexpected revision in $dir" >&2; exit 2; }
}
ensure_source "$sg/source" https://github.com/sgl-project/sglang.git v0.5.23 \
    297e54fd105e974cdf401e5b4d20253a22c16f90
ensure_source "$sg/kitchen-source" https://github.com/Comfy-Org/comfy-kitchen.git v0.2.43 \
    a08f42362f390a959470e601d461adadadddb29e
"$py" sglang_h3/apply_patches.py --runtime "$sg"
if [[ -n "${H3_MODEL_DIR:-}" ]]; then
    "$py" sglang_h3/prepare_models.py --runtime "$sg" --model-dir "$H3_MODEL_DIR"
fi
version="$("$py" -c 'from trtllm_h3 import required_trtllm_version; print(required_trtllm_version())')"
wheel=tensorrt_llm-${version}-cp312-cp312-manylinux_2_28_x86_64.whl
digest=e98f005699dbee0a2d37a6ec253978b1c22b73726b1fd8d07ab62b89bbe76031
if [[ ! -e "$rt/$wheel" ]]; then
    curl --fail --location --retry 4 "https://pypi.nvidia.com/tensorrt-llm/$wheel" -o "$rt/$wheel.part"
    echo "$digest  $rt/$wheel.part" | sha256sum -c -
    mv "$rt/$wheel.part" "$rt/$wheel"
fi
echo "$digest  $rt/$wheel" | sha256sum -c -
"$uv" pip install --python "$py" --no-deps -r trtllm_h3/requirements.lock.txt "$rt/$wheel" \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
# Upgrading from sglang-kernel 0.4.10 can remove shared triton_kernels files
# shipped by the NVIDIA wheel. Dependency metadata alone cannot detect it.
if [[ ! -e "$rt/venv/lib/python3.12/site-packages/triton_kernels/swiglu.py" ]]; then
    "$uv" pip install --python "$py" --no-deps --reinstall-package tensorrt-llm "$rt/$wheel"
fi
if ! "$py" -c 'import importlib.metadata as m; m.version("sageattention")' 2>/dev/null ||
   [[ ! -e "$rt/sage-source/.source-revision" || "${REBUILD_SAGE:-0}" == 1 ]]; then
    H3_SGLANG_RUNTIME="$rt" bash sglang_h3/python.sh sglang_h3/build_sage.py --runtime "$rt"
fi
"$uv" pip check --python "$py"
bash trtllm_h3/python.sh -c '
import torch
from sageattention import sageattn
from trtllm_h3 import required_trtllm_version
from trtllm_h3.blocks import tensorrt_llm
assert tensorrt_llm.__version__ == required_trtllm_version() and torch.cuda.get_device_capability() == (8, 0)
print("H3 ready", torch.cuda.get_device_name(), torch.__version__, tensorrt_llm.__version__)'
