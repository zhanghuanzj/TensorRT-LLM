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
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRT="${H3_TRT_RUNTIME:-$HOME/.local/share/minimax-h3/trtllm-runtime}"
SG="${H3_SGLANG_RUNTIME:-$HOME/.local/share/minimax-h3/sglang-runtime}"
export H3_TRT_RUNTIME="$TRT" H3_SG_SOURCE="$SG"
export PATH="$TRT/venv/bin:$PATH"
export PYTHONPATH="$ROOT:$SG/source/python"
export LD_LIBRARY_PATH="$TRT/venv/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export H3_SGLANG_RUNTIME="$TRT"
exec bash "$ROOT/sglang_h3/python.sh" "$@"
