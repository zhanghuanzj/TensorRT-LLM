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

set -euo pipefail
LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME="${H3_SGLANG_RUNTIME:-${LAB}/.runtime}"
PYTHON="${RUNTIME}/venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing isolated environment: ${PYTHON}" >&2
    exit 1
fi
export PYTHONNOUSERSITE=1
export PATH="${RUNTIME}/media/bin:/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ -x "${RUNTIME}/toolchain/bin/x86_64-conda-linux-gnu-c++" ]]; then
    export CXX="${RUNTIME}/toolchain/bin/x86_64-conda-linux-gnu-c++"
    export CC="${RUNTIME}/toolchain/bin/x86_64-conda-linux-gnu-cc"
    export CUDAHOSTCXX="${CXX}"
    export NVCC_CCBIN="${CXX}"
fi
export SGLANG_CACHE_DIR="${RUNTIME}/cache"
export SGLANG_DIFFUSION_CACHE_ROOT="${RUNTIME}/cache/diffusion"
export TORCHINDUCTOR_CACHE_DIR="${RUNTIME}/cache/inductor"
export TRITON_CACHE_DIR="${RUNTIME}/cache/triton"
export PYTHONPATH="${LAB}/..${PYTHONPATH:+:${PYTHONPATH}}"
H3_SGLANG_LIBS="$("${PYTHON}" - <<'PY'
import sysconfig
from pathlib import Path
p=Path(sysconfig.get_paths()['purelib'])
paths=[p/'nvidia/cudnn/lib',p/'nvidia/cublas/lib',p/'nvidia/cuda_nvrtc/lib',p/'torch/lib']
paths.extend(sorted((p/'nvidia').glob('*/lib')))
print(':'.join(dict.fromkeys(str(path) for path in paths if path.is_dir())))
PY
)"
export LD_LIBRARY_PATH="${RUNTIME}/toolchain/lib:${H3_SGLANG_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${PYTHON}" -u "$@"
