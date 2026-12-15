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

"""Pool only omitted visual keys, then combine their mass with the kept SM80 softmax."""

import ctypes
import functools
import math

import torch
import triton
import triton.language as tl

from trtllm_h3.sm80 import INT, PTR, build
from trtllm_h3.sparse_sm80 import VideoBlocks, attention_source


@functools.cache
def sparse_lse():
    code, flags = attention_source()
    fn = build("sparse_lse", code.encode(), flags + ("-DH3_RETURN_LSE",)).h3_sparse
    fn.argtypes = [PTR] * 9 + [INT, INT, ctypes.c_float, PTR]
    fn.restype = INT
    return fn


@triton.jit
def _pool(
    K, V, Center, Keys, Values, sk: tl.constexpr, sv: tl.constexpr, count, GROUP: tl.constexpr
):
    head, idx = tl.program_id(0), tl.program_id(1)
    # Only complete interior key tiles can be omitted.
    rows = 64 + idx * GROUP + tl.arange(0, GROUP)
    c = tl.arange(0, 128)
    off = head * 128 + c
    kk = tl.load(K + rows[:, None] * sk + off[None, :]).to(tl.float32)
    vv = tl.load(V + rows[:, None] * sv + off[None, :]).to(tl.float32)
    center = tl.load(Center + off).to(tl.float32)
    dest = (head * count + idx) * 128 + c
    tl.store(Keys + dest, tl.sum(kk, 0) / GROUP - center)
    tl.store(Values + dest, tl.sum(vv, 0) / GROUP)


@triton.jit
def _merge(
    Q,
    Keys,
    Values,
    Omitted,
    Eligible,
    Lse,
    Out,
    n,
    count,
    bias,
    sq: tl.constexpr,
    GROUP: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    tile, h = tl.program_id(0), tl.program_id(1)
    block = tile // (128 // BQ)
    if not tl.load(Eligible + block):
        return
    # Every eligible block contains 128 live visual queries. All other rows
    # keep their exact attention, including the short tail and mixed blocks.
    rows = tile * BQ + tl.arange(0, BQ)
    c = tl.arange(0, 128)
    qi = tl.load(Q + rows[:, None] * sq + h * 128 + c[None, :])
    exact = tl.load(Lse + h * n + rows)
    upper = exact
    total = tl.full([BQ], 1.0, tl.float32)
    acc = tl.zeros([BQ, 128], tl.float32)
    nk = count // (64 // GROUP)
    mask_start = (h * tl.cdiv(n, 128) + block) * nk
    for j in range(0, tl.cdiv(count, BK)):
        idx = j * BK + tl.arange(0, BK)
        valid = idx < count
        missing = tl.load(Omitted + mask_start + idx // (64 // GROUP), valid, 0)
        offset = (h * count + idx[:, None]) * 128 + c[None, :]
        k = tl.load(Keys + offset, valid[:, None], 0.0)
        v = tl.load(Values + offset, valid[:, None], 0.0)
        score = tl.dot(qi, tl.trans(k)) * 0.12751743082459868 + bias
        score = tl.where(missing[None, :] != 0, score, -float("inf"))
        new = tl.maximum(upper, tl.max(score, 1))
        corr = tl.exp2(upper - new)
        prob = tl.exp2(score - new[:, None])
        total = total * corr + tl.sum(prob, 1)
        acc = tl.dot(prob.to(tl.bfloat16), v, acc * corr[:, None])
        upper = new
    offsets = (rows[:, None] * 56 + h) * 128 + c[None, :]
    old = tl.load(Out + offsets).to(tl.float32)
    tl.store(Out + offsets, (old * tl.exp2(exact - upper)[:, None] + acc) / total[:, None])


def run(q, k, v, n, packed, ids, eligible, center, group=64, correction=0.0, bq=64, bk=64):
    """Internal entry point with the same routing ids as the uncorrected kernel."""
    if (
        group not in (16, 32, 64)
        or bq not in (32, 64, 128)
        or bk not in (32, 64, 128)
        or any(x.shape != q.shape or x.stride()[1:] != (128, 1) for x in (q, k, v))
    ):
        raise ValueError("Unsupported pooled SM80 layout")
    qi, qs, ki, ks, value = packed
    inner = triton.cdiv(n, 64) - 2
    count = inner * (64 // group)
    out = q.new_empty(q.shape)
    lse = q.new_empty((56, n), dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    args = qi, ki, value, out, qs, ks, ids, eligible, lse
    err = sparse_lse()(*(t.data_ptr() for t in args), n, ids.size(-1), 128**-0.5, stream)
    if err:
        raise RuntimeError(f"SM80 LSE kernel failed: {err}")
    omitted = torch.ones((*ids.shape[:2], inner), dtype=torch.bool, device=q.device)
    omitted.scatter_(2, ids.long(), False)
    keys = q.new_empty((56, count, 128))
    values = torch.empty_like(keys)
    _pool[(56, count)](
        k, v, center, keys, values, k.stride(0), v.stride(0), count, group, num_warps=4
    )
    _merge[(triton.cdiv(n, bq), 56)](
        q,
        keys,
        values,
        omitted,
        eligible,
        lse,
        out,
        n,
        count,
        float(math.log2(group) + correction),
        q.stride(0),
        group,
        bq,
        bk,
        num_warps=4,
        num_stages=2,
    )
    out[n:].zero_()
    return out


def tile_order(target, n, padded, tile):
    """Keep positions already encoded by RoPE, group by nearby latent coordinates."""
    target = target.cpu()
    frames = 37
    if (
        len(target) != frames * 24 * 24
        or not torch.equal(target, torch.arange(n - len(target), n))
        or n > padded
        or tile not in (1, 2, 4, 8)
    ):
        raise ValueError("Expected the contiguous 37x24x24 target grid of 768px H3 Ref2VA")
    size = 8 if tile in (1, 2) else 4

    def rearrange(grid, depth):
        return (
            grid.view(-1, depth, 24 // size, size, 24 // size, size)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1)
        )

    limit = (frames // tile) * tile
    grid = target.view(frames, 24, 24)
    start = n - len(target)
    prefix = start // 128 * 128
    return torch.cat(
        (
            torch.arange(prefix),
            rearrange(grid[:limit], tile),
            rearrange(grid[limit:], 1),
            torch.arange(prefix, start),
            torch.arange(n, padded),
        )
    )


class VisualPlan(VideoBlocks):
    """Sparse only for 128-row visual tiles. Keep every mixed, audio and text key."""

    def __init__(self, n, visual, device, fraction, *, router=32, group=64, bias=2.0, order=None):
        self.order = self.inverse = None
        if order is not None:
            inv = order.argsort()
            visual = inv[visual.cpu()]
            self.order = order.to(device)
            self.inverse = inv.to(device)
        super().__init__(n, visual, device, fraction)
        self.router = router
        self.group = group
        self.bias = bias
        self.stats.update(router=router, group=group, bias=bias, visual_rows=len(visual))

    def compensate(self, q, k, v):
        from trtllm_h3.packed_sm80 import prepare

        if self.order is not None:
            q, k, v = (x.index_select(0, self.order) for x in (q, k, v))
        ids = self.select(q, k)
        packed, center = prepare(q, k, v, self.n, return_mean=True)
        out = run(q, k, v, self.n, packed, ids, self.eligible, center, self.group, self.bias)
        return out.index_select(0, self.inverse) if self.inverse is not None else out

    def select(self, q, k):
        if self.router == 0:
            return super().select(q, k)
        # Rank the strongest sub-tile interaction. Retain the existing SM80
        # attention granularity and mandatory conditioning mask.
        g = self.router
        if g not in (16, 32, 64):
            raise ValueError(g)
        q_full = q[: self.n // 128 * 128].view(-1, g, 56, 128).mean(1)
        if self.n % 128:
            q_full = torch.cat((q_full, q_full.new_zeros(128 // g, 56, 128)))
        k_inner = k[64 : (self.nk - 1) * 64].view(-1, g, 56, 128).mean(1)
        scores = torch.bmm(q_full.transpose(0, 1), k_inner.permute(1, 2, 0))
        scores = scores.view(56, self.nq, 128 // g, self.nk - 2, 64 // g).amax((2, 4))
        scores.masked_fill_(self.reserved, float("inf"))
        return scores.topk(self.keep, sorted=False).indices.int().sort().values.contiguous()
