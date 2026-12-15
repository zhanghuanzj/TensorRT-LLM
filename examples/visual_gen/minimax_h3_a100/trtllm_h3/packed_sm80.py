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

"""H3-only INT8 preparation. Preserve the SageAttention per-thread scale groups."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    X,
    Y,
    Mean,
    V,
    Value,
    Scales,
    n,
    count,
    sx: tl.constexpr,
    hx: tl.constexpr,
    sv: tl.constexpr,
    hv: tl.constexpr,
    KEY: tl.constexpr,
    HND: tl.constexpr,
):
    # Adjacent programs read adjacent heads of the original interleaved QKV.
    group = tl.program_id(1)
    head = tl.program_id(0)
    if KEY:
        r = tl.arange(0, 16)
        rows = group // 4 * 64 + group % 4 * 2 + r // 2 * 8 + r % 2
    else:
        rows = group // 8 * 32 + group % 8 + tl.arange(0, 4) * 8
    c = tl.arange(0, 128)
    valid = rows[:, None] < n
    x = tl.load(X + rows[:, None] * sx + head * hx + c[None, :], valid, 0.0).to(tl.float32)
    if KEY:
        m = tl.load(Mean + head * 128 + c).to(tl.float32)
        # Match the BF16 temporary and exclude invalid rows after centering.
        x = tl.where(valid, (x - m[None, :]).to(tl.bfloat16).to(tl.float32), 0.0)
    scale = tl.max(tl.abs(x)) / 127.0 + 1.0e-7
    z = x / scale
    z += 0.5 * tl.where(z >= 0, 1, -1)
    if HND:
        dst = (head * n + rows[:, None]) * 128 + c[None, :]
    else:
        dst = (rows[:, None] * 56 + head) * 128 + c[None, :]
    tl.store(Y + dst, z.to(tl.int8), valid)
    tl.store(Scales + head * count + group, scale)
    if KEY:
        value = tl.load(V + rows[:, None] * sv + head * hv + c[None, :], valid, 0.0)
        tl.store(Value + dst, value.to(tl.float32).to(tl.float16), valid)


def prepare(q, k, v, n, hnd=False, *, return_mean=False):
    qi = q.new_empty((1, n, 56, 128), dtype=torch.int8)
    kv_shape = (1, 56, n, 128) if hnd else qi.shape
    ki = q.new_empty(kv_shape, dtype=torch.int8)
    value = q.new_empty(kv_shape, dtype=torch.float16)
    nq, nk = triton.cdiv(n, 128) * 32, triton.cdiv(n, 64) * 4
    qs = q.new_empty((1, 56, nq), dtype=torch.float32)
    ks = q.new_empty((1, 56, nk), dtype=torch.float32)
    mean = k[:n].mean(0)
    _pack[(56, nq)](
        q, qi, None, None, None, qs, n, nq, *q.stride()[:2], 0, 0, False, False, num_warps=1
    )
    _pack[(56, nk)](
        k, ki, mean, v, value, ks, n, nk, *k.stride()[:2], *v.stride()[:2], True, hnd, num_warps=4
    )
    tensors = qi, qs, ki, ks, value
    return (tensors, mean) if return_mean else tensors


class PackedAttention:
    """Both modes write a live prefix of one padded tensor on the caller's stream."""

    def __init__(self, n, device):
        if not 128 < n <= 131072 or torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("Expected a single SM80 H3 sequence")
        self.n = n
        self.dense = torch.zeros(triton.cdiv(n, 128), dtype=torch.bool, device=device)
        self.unused = torch.empty(1, device=device, dtype=torch.int32)

    def __call__(self, q, k, v, plan):
        from trtllm_h3.sm80 import calls
        from trtllm_h3.sparse_sm80 import _attention_kernel

        if (
            q.ndim != 3
            or q.shape[1:] != (56, 128)
            or q.size(0) < self.n
            or any(
                x.shape != q.shape
                or x.device != self.dense.device
                or x.dtype != torch.bfloat16
                or x.stride(-1) != 1
                or x.stride(0) * self.n >= 2**31
                for x in (q, k, v)
            )
            or plan
            and (plan.n != self.n or plan.eligible.device != q.device)
        ):
            raise ValueError("Unsupported H3 packed attention layout")
        with torch.cuda.device(q.device):
            if plan is not None and hasattr(plan, "compensate"):
                out = plan.compensate(q, k, v)
                calls["compensated_sage"] += 1
                calls["sparse_sage"] += 1
                calls["packed_qkv"] += 1
                return out
            if plan is None:
                eligible, ids, keep = self.dense, self.unused, 0
            else:
                eligible, ids, keep = plan.eligible, plan.select(q, k), plan.keep
            qi, qs, ki, ks, value = prepare(q, k, v, self.n)
            out = q.new_empty(q.shape)
            tensors = qi, ki, value, out, qs, ks, ids, eligible
            err = _attention_kernel()(
                *(t.data_ptr() for t in tensors),
                self.n,
                keep,
                128**-0.5,
                torch.cuda.current_stream().cuda_stream,
            )
            if err:
                raise RuntimeError(f"Packed attention CUDA error {err}")
            out[self.n :].zero_()
        if plan is not None:
            calls["sparse_sage"] += 1
        calls["packed_qkv"] += 1
        return out
