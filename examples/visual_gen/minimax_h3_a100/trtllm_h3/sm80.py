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

"""Optional kernels for the pinned single-GPU H3 inference worker."""

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import torch

KERNELS = Path(__file__).resolve().parent / "kernels"
PROJECTIONS = {(5376, 21504), (7168, 5376), (5376, 28672), (14336, 5376)}
calls = Counter()
PTR = ctypes.c_void_p
INT = ctypes.c_int


def build(name, source, flags=()):
    """Compile locally, with atomic publication for concurrent cold starts."""
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "trtllm_h3"
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source + repr(flags).encode()).hexdigest()[:20]
    target = cache / f"{name}-{digest}.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            cu = Path(temp) / f"{name}.cu"
            cu.write_bytes(source)
            obj = cu.with_suffix(".so")
            subprocess.run(
                [
                    "nvcc",
                    "-std=c++20",
                    "-arch=sm_80",
                    "--use_fast_math",
                    "-O3",
                    "--shared",
                    "-Xcompiler=-fPIC",
                    *flags,
                    str(cu),
                    "-o",
                    str(obj),
                ],
                check=True,
            )
            obj.replace(target)
    return ctypes.CDLL(str(target))


@functools.cache
def _quant_kernel():
    fn = build("convrot", (KERNELS / "convrot_sm80.cu").read_bytes()).h3_quant
    fn.argtypes = [PTR, PTR, PTR, INT, INT, PTR]
    fn.restype = INT
    return fn


def quantize(x):
    if not (
        x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 8 == 0
        and x.size(1) in (5376, 7168, 14336)
        and 0 < x.size(0) < 2**31
        and torch.cuda.get_device_capability(x.device) == (8, 0)
    ):
        raise ValueError("Expected aligned contiguous SM80 BF16 H3 activation rows")
    with torch.cuda.device(x.device):
        q = torch.empty_like(x, dtype=torch.int8)
        scale = torch.empty((len(x), 1), device=x.device, dtype=torch.float32)
        err = _quant_kernel()(
            x.data_ptr(),
            q.data_ptr(),
            scale.data_ptr(),
            *x.shape,
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"H3 ConvRot CUDA error {err}")
    return q, scale


def dequant_mm(q, weight, xs, scale, out, *, tuned=False):
    """Select plain 128x256x64 on the measured H3 output projections only."""
    from comfy_kitchen.backends.cuda import _C
    from comfy_kitchen.backends.cuda import _wrap_for_dlpack as wrap

    stream = torch.cuda.current_stream().cuda_stream

    # A DLPack capsule can only be consumed once, including on fallback.
    def args():
        return wrap(q), wrap(weight), wrap(xs), wrap(scale)

    if tuned and len(weight) == 5376 and q.shape in ((26688, 7168), (26752, 7168), (26752, 14336)):
        if _C.cutlass_int8_dequant_config(*args(), wrap(out), 2, 0, stream):
            calls[f"cutlass0_{q.size(1)}"] += 1
            return True
    return _C.cutlass_int8_dequant(*args(), wrap(out.new_empty(0)), wrap(out), 2, stream)


def try_linear(x, weight, scale, bias, group_size, *, tuned=False):
    """Return None for unsupported layouts, including the small AdaLN projections."""
    if (
        group_size != 256
        or bias is not None
        or x.ndim != 2
        or x.shape[0] < 4096
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.data_ptr() % 8
        or not x.is_contiguous()
        or weight.ndim != 2
        or weight.dtype != torch.int8
        or weight.device != x.device
        or scale.device != x.device
        or not weight.is_contiguous()
        or not scale.is_contiguous()
        or scale.dtype != torch.float32
        or scale.shape != (weight.size(0), 1)
        or weight.size(1) != x.size(1)
        or (x.size(1), weight.size(0)) not in PROJECTIONS
        or torch.cuda.get_device_capability(x.device) != (8, 0)
    ):
        return None
    with torch.cuda.device(x.device):
        q, xs = quantize(x)
        out = x.new_empty((len(x), len(weight)))
        ok = dequant_mm(q, weight, xs, scale, out, tuned=tuned)
        if not ok:
            return None
    calls[f"convrot_{x.size(1)}_{weight.size(0)}"] += 1
    return out
