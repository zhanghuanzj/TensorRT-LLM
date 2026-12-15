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

"""FC1 [gate | up] -> SiLU * up -> ConvRot -> INT8 -> CUTLASS FC2 on SM80."""

import functools

import torch

from trtllm_h3.sm80 import INT, KERNELS, PTR, build, calls


@functools.cache
def _kernel(return_hidden=False):
    lib = build(
        "swiglu_int8", (KERNELS / "convrot_sm80.cu").read_bytes(), ("-DH3_SWI_FC2", "-Xptxas=-v")
    )
    fn = lib.h3_swi_dual if return_hidden else lib.h3_swi_quant
    fn.argtypes = [PTR] * (4 if return_hidden else 3) + [INT, PTR]
    fn.restype = INT
    return fn


def quantize_swiglu(x, *, return_hidden=False):
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or not x.is_contiguous()
        or not 0 < x.size(0) < 2**31
        or x.size(1) != 28672
        or x.data_ptr() % 8
        or torch.cuda.get_device_capability(x.device) != (8, 0)
    ):
        raise ValueError("Expected aligned contiguous SM80 BF16 [N, 28672]")
    with torch.cuda.device(x.device):
        q = x.new_empty((len(x), 14336), dtype=torch.int8)
        scale = x.new_empty((len(x), 1), dtype=torch.float32)
        args = [x.data_ptr(), q.data_ptr(), scale.data_ptr()]
        if return_hidden:
            hidden = x.new_empty(q.shape)
            args.append(hidden.data_ptr())
        result = _kernel(return_hidden)(*args, len(x), torch.cuda.current_stream().cuda_stream)
        if result:
            raise RuntimeError(f"Failed SwiGLU + ConvRot INT8 launch {result}")
    return (q, scale, hidden) if return_hidden else (q, scale)


def fc2(x, layer, *, tuned=False, return_hidden=False):
    from trtllm_h3.sm80 import dequant_mm

    w, scale = layer.weight, layer.weight_scale
    if (
        layer.bias is not None
        or layer.quant_method.group_size != 256
        or w.shape != (5376, 14336)
        or scale.shape != (5376, 1)
        or w.dtype != torch.int8
        or scale.dtype != torch.float32
        or not all(t.is_contiguous() and t.device == x.device for t in (w, scale))
    ):
        raise ValueError("Invalid serialized INT8 FC2 projection")
    q, act_scale, *residual = quantize_swiglu(x, return_hidden=return_hidden)
    with torch.cuda.device(x.device):
        out = x.new_empty((len(x), 5376))
        ok = dequant_mm(q, w, act_scale, scale, out, tuned=tuned)
    if not ok:
        raise RuntimeError("FC2 CUTLASS INT8 dispatch failed")
    calls["convrot_14336_5376"] += 1
    calls["swiglu_int8"] += 1
    return (out, residual[0]) if return_hidden else out
