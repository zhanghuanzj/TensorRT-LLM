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

"""Opt-in block sparse attention for the pinned FL2VA Turbo and Ref2VA models on A100."""

import ctypes
import functools
import hashlib
import sys
from pathlib import Path

import torch

from sglang_h3.build_sage import REVISION
from sglang_h3.sm80 import INT, KERNELS, PTR, build, calls


def attention_source():
    """Return the pinned SM80 sparse source for both inference and offline tuning."""
    root = Path(sys.prefix).resolve().parent / "sage-source"
    if (root / ".source-revision").read_text().strip() != REVISION:
        raise RuntimeError("Run build_sage.py for the pinned SageAttention source")
    src = root / "csrc/qattn"
    code = (src / "qk_int_sv_f16_cuda_sm80.cu").read_bytes()
    if (
        hashlib.sha256(code).hexdigest()
        != "23765f2b2160e44eda39bb24844370e6502694eb616a93ab700bc5c4dfaf73e7"
    ):
        raise RuntimeError("Unexpected SageAttention SM80 kernel")
    # Compile just one template instantiation. Avoid importing the Torch C++
    # API (only used in the general-purpose host dispatch, which we replace).
    code = code.decode().split("// tensor_layout 0 for")[0]
    code = code.replace('#include "attn_utils.cuh"', (src / "attn_utils.cuh").read_text())
    for header in ("../utils.cuh", "../dispatch_utils.h", "torch/extension.h"):
        code = code.replace(f'#include "{header}"', "").replace(f"#include <{header}>", "")
    code = code.replace(
        "float sm_scale)\n{",
        """float sm_scale, const int *ids,
                      const bool *eligible, int keep)
{""",
    )
    start = code.index("  const uint32_t num_iterations =")
    stop = code.index("  // load Q with predicate", start)
    # Block zero and the partial last K block keep the original masked loads.
    # Mixed/text/audio/condition queries always traverse the complete context.
    code = (
        code[:start]
        + """
  const uint32_t all_blocks = div_ceil(kv_len, CTA_K);
  const bool sparse = eligible[bx];
  const uint32_t num_iterations = sparse ? keep + 2 : all_blocks;
  ids += (head_id * gridDim.x + bx) * keep;
  auto K_origin = K_lane_base_ptr;
  auto V_origin = V_lane_base_ptr;
  const uint32_t last_offset = (all_blocks - 1) * CTA_K;
  const uint32_t skipped = (all_blocks - num_iterations) * CTA_K;

"""
        + code[stop:]
    )
    code = code.replace(
        "    // load K\n",
        """
    const uint32_t tile = sparse ? ids[iter - 1] + 1 : iter;
    K_lane_base_ptr = K_origin + tile * CTA_K * stride_seq_k;
    V_lane_base_ptr = V_origin + tile * CTA_K * stride_seq_v;
    // load K
""",
    )
    code = code.replace(" + iter * k_scale_advance_offset", " + tile * k_scale_advance_offset")
    code = code.replace(
        "    // load K with predicate\n",
        """
    K_lane_base_ptr = K_origin + last_offset * stride_seq_k;
    V_lane_base_ptr = V_origin + last_offset * stride_seq_v;
    K_load_idx_lane_base += skipped;
    V_load_idx_lane_base += skipped;
    K_idx_lane_base += skipped;
    // load K with predicate
""",
    )
    code = code.replace(
        "(num_iterations - 1) * k_scale_advance_offset", "(all_blocks - 1) * k_scale_advance_offset"
    )
    code += (KERNELS / "sparse_sm80.cu").read_text()
    return code, ("-I", str(src), "-DNDEBUG")


def bind_attention(lib):
    fn = lib.h3_sparse
    fn.argtypes = [PTR] * 8 + [INT, INT, ctypes.c_float, PTR]
    fn.restype = INT
    return fn


@functools.cache
def _attention_kernel():
    code, flags = attention_source()
    return bind_attention(build("sparse", code.encode(), flags))


class VideoBlocks:
    """One request's routing metadata, independent of layer and diffusion step."""

    def __init__(self, n, target_rows, device, fraction):
        self.n = n
        self.nq = (n + 127) // 128
        self.nk = (n + 63) // 64
        if not 0 < fraction <= 1 or self.nk < 4 or n > 131072:
            raise ValueError("Unsupported block budget or token count")
        video = torch.zeros(self.nq * 128, dtype=torch.bool)
        video[target_rows.cpu()] = True
        pure = video.view(-1, 128).all(1)
        self.eligible = pure.to(device)
        # Keep all conditioning keys and nearby video keys. The first and last
        # blocks are implicit in the CUDA kernel, so topk only sees the interior.
        mandatory = ~video.view(-1, 64).all(1)[1 : self.nk - 1]
        query = torch.arange(self.nq)[:, None] * 2
        key = torch.arange(1, self.nk - 1)[None, :]
        reserved = mandatory | ((key >= query - 2) & (key <= query + 3))
        self.keep = max(int(reserved.sum(1).max()), round(self.nk * fraction) - 2)
        self.reserved = reserved.to(device)
        self.stats = dict(
            tokens=n,
            query_blocks=self.nq,
            sparse_query_blocks=int(pure.sum()),
            key_blocks=self.nk,
            kept_keys_per_sparse_block=self.keep + 2,
            effective_tile_fraction=1
            - int(pure.sum()) * (self.nk - self.keep - 2) / (self.nk * self.nq),
        )

    def select(self, q, k):
        # Block means rank video keys independently for each query tile/head.
        # A partial final query tile is never eligible for pruning.
        q_full = q[: self.n // 128 * 128].view(-1, 128, 56, 128).mean(1)
        if self.n % 128:
            q_full = torch.cat((q_full, q_full.new_zeros(1, 56, 128)))
        k_inner = k[64 : (self.nk - 1) * 64].view(-1, 64, 56, 128).mean(1)
        scores = torch.bmm(q_full.transpose(0, 1), k_inner.permute(1, 2, 0))
        scores.masked_fill_(self.reserved, float("inf"))
        # Traverse in sequence order for cache locality and reproducible rounding.
        return scores.topk(self.keep, sorted=False).indices.int().sort().values.contiguous()

    def attend(self, q, k, v, scale):
        from sageattention.triton.quant_per_thread import per_thread_int8

        if any(
            t.ndim != 3
            or t.shape != q.shape
            or t.shape[1:] != (56, 128)
            or t.size(0) < self.n
            or t.dtype != torch.bfloat16
            or not t.is_cuda
            or t.device != self.eligible.device
            or t.stride(-1) != 1
            for t in (q, k, v)
        ) or torch.cuda.get_device_capability(q.device) != (8, 0):
            raise ValueError("Expected SM80 BF16 packed QKV with 56 heads of dimension 128")
        with torch.cuda.device(q.device):
            ids = self.select(q, k)
            query, key = q[: self.n].unsqueeze(0), k[: self.n].unsqueeze(0)
            qi, qs, ki, ks = per_thread_int8(
                query, key, key.mean(1, keepdim=True), tensor_layout="NHD"
            )
            value = v[: self.n].to(dtype=torch.float16, memory_format=torch.contiguous_format)
            out = q.new_empty(q.shape)
            tensors = qi, ki, value, out, qs, ks, ids, self.eligible
            err = _attention_kernel()(
                *(t.data_ptr() for t in tensors),
                self.n,
                self.keep,
                scale,
                torch.cuda.current_stream().cuda_stream,
            )
            if err:
                raise RuntimeError(f"H3 sparse attention CUDA error {err}")
            out[self.n :].zero_()
        calls["sparse_sage"] += 1
        return out
