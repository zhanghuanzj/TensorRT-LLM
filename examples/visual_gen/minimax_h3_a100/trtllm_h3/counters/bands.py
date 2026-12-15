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

"""SM80-only no-bias W8A8 epilogue with request-local Stream-K traversal."""

import functools
import hashlib
import os
import sys
from pathlib import Path

from sglang_h3.sm80 import INT, PTR, build


def checked(p, sha):
    src = p.read_bytes()
    if hashlib.sha256(src).hexdigest() != sha:
        raise ValueError(f"Unexpected kitchen source {p}")
    return src.decode()


@functools.cache
def load():
    source = Path(os.environ["H3_SG_SOURCE"]) / "kitchen-source/comfy_kitchen/backends/cuda/ops"
    inc = Path(sys.prefix) / "lib/python3.12/site-packages/flashinfer/data/cutlass/include"
    common = checked(
        source / "cutlass_gemm_common.cuh",
        "0638cb573c9608761bbc6d157a4d24e1c17a1a5a4bda17fde5c1f573e60af841",
    )
    src = checked(
        source / "cutlass_gemm_int8.cu",
        "c7077eddd751b008122f7637893da9cda3032de8d794e31e34542ad3b0428a02",
    )
    src = src[: src.index("// FusedInt8Gemm with the pre-norm")]
    common = common.replace(
        "namespace comfy_cutlass {",
        """namespace comfy_cutlass {
static thread_local int width = 8;""",
        1,
    ).replace(
        "band_tiles = stream_k_band_tiles(BandN, avail_sms, tile_size);", "band_tiles = width;"
    )
    src = src.replace('#include "cutlass_gemm_common.cuh"', common)
    src = src.replace("Sm80EVT<StoreD, EVT2>", "Sm80EVT<StoreD, EVT1>")
    a, b = (
        src.index("        typename EVTD::Arguments cb"),
        src.index("        return comfy_cutlass::launch_universal"),
    )
    src = (
        src[:a]
        + """        typename EVTD::Arguments cb{
            { { {}, {const_cast<float*>(xs), 0.f, {_1{}, _0{}, M}}, {} }, weight_scale_args, {} },
            {D, {output_stride, _1{}, M * output_stride}} };
"""
        + src[b:]
        + """
} // anonymous
extern "C" int h3_int8(const int8_t *a, const int8_t *b, const float *xs, const float *ws,
                       cutlass::bfloat16_t *out, int m, int n, int k, int width, cudaStream_t stream) {
    if (width < 1 || width > 128) return 1;
    comfy_cutlass::width = width;
    using Op = FusedInt8Gemm<cutlass::bfloat16_t,128,256,64,64,64,64,3,
                            cutlass::arch::Sm80,false,16,ThreadblockSwizzleBandedStreamK>;
    return !Op::run_strided(a,b,xs,ws,nullptr,out,m,n,k,n,stream);
}
#endif
"""
    )
    lib = build(
        "bands",
        src.encode(),
        (
            "-DCOMFY_HAVE_CUTLASS",
            "-I",
            str(inc),
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-Xptxas=-v",
        ),
    )
    fn = lib.h3_int8
    fn.argtypes = [PTR] * 5 + [INT] * 4 + [PTR]
    fn.restype = INT
    return fn


def project(x, w, scale, bias, group_size, *, width=None):
    """Return None for all layouts except the measured single-GPU H3 projections."""
    import torch
    from sglang_h3.sm80 import calls

    if (
        bias is not None
        or group_size != 256
        or x.ndim != 2
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.size(1) != 5376
        or len(x) not in (26688, 26752)
        or w.ndim != 2
        or w.dtype != torch.int8
        or w.size(1) != 5376
        or len(w) not in (21504, 28672)
        or scale is None
        or scale.shape != (len(w), 1)
        or scale.dtype != torch.float32
        or any(
            t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (x, w, scale)
        )
        or torch.cuda.get_device_capability(x.device) != (8, 0)
    ):
        return None
    from comfy_kitchen.backends.cuda import _C
    from comfy_kitchen.backends.cuda import _wrap_for_dlpack as wrap

    if width is None:
        width = 8 if len(w) == 21504 else 16
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream().cuda_stream
        q = torch.empty_like(x, dtype=torch.int8)
        xs = x.new_empty((len(x), 1), dtype=torch.float32)
        _C.quantize_int8_rowwise_convrot64(
            wrap(x), wrap(q), wrap(xs), 256, False, 0, 0, wrap(x.new_empty(0)), 0.0, stream
        )
        out = x.new_empty((len(x), len(w)))
        if load()(
            *(t.data_ptr() for t in (q, w, xs, scale, out)), len(x), len(w), 5376, width, stream
        ):
            raise RuntimeError("Banded H3 INT8 GEMM launch failed")
    calls[f"band_{len(w)}"] += 1
    return out
