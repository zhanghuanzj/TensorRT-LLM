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

"""TensorRT-LLM VisualGen V2 H3 trunk with an SM80 ConvRot checkpoint adapter.

The host handles ordered media, the two token-refiner layers, the two clocks
and AV codecs. All fifty joint video/audio blocks dispatch through V2.
"""

import json
import os
from collections import Counter

import torch
import triton
import triton.language as tl
from sglang_h3.sparse_sm80 import VideoBlocks
from torch import nn

import tensorrt_llm
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention import (
    MiniMaxH3Attention,
    QKVMode,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
    MiniMaxH3TransformerBlock,
    h3_gate_res_norm_mod,
    h3_norm_mod,
)
from trtllm_h3 import required_trtllm_version

_REQUEST = None


def packed_table(chunks):
    """Undo MiniMaxH3AdalnProj.split_output without allocating a new tensor."""
    head = chunks[0]
    rows, width = head.shape
    pitch = width * 6
    if len(chunks) != 6:
        raise ValueError("Expected a six-way AdaLN projection")
    base = head.data_ptr()
    item_bytes = width * head.element_size()
    if all(
        c.shape == head.shape
        and c.stride() == (pitch, 1)
        and c.device == head.device
        and c.dtype == head.dtype
        and c.data_ptr() == base + j * item_bytes
        and c.storage_offset() == head.storage_offset() + j * width
        for j, c in enumerate(chunks)
    ):
        return head.as_strided((rows, pitch), (pitch, 1))
    return torch.cat(chunks, dim=-1)


@triton.jit
def _gate(x, ff, table, ids, width: tl.constexpr, tile: tl.constexpr):
    # Eliminate the [tokens, hidden] gate gather and a full temporary product.
    row = tl.program_id(0)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    valid = col < width
    offset = row * width + col
    index = tl.load(ids + row).to(tl.int64)
    g = tl.load(table + (index * 6 + 5) * width + col, valid, other=0.0).to(tl.float32)
    a = tl.load(x + offset, valid, other=0.0).to(tl.float32)
    b = tl.load(ff + offset, valid, other=0.0).to(tl.float32)
    tl.store(x + offset, a + g * b, valid)


def residual_(x, ff, table, ids):
    n, width = x.shape[-2:]
    if (
        x.numel() != n * width
        or ff.numel() != x.numel()
        or ids.numel() != n
        or table.size(-1) != 6 * width
        or not all(t.is_contiguous() for t in (x, ff, table, ids))
        or x.dtype != torch.bfloat16
        or ff.dtype != x.dtype
        or not x.is_cuda
        or ids.dtype not in (torch.int32, torch.int64)
        or not all(t.device == x.device for t in (ff, table, ids))
    ):
        raise ValueError("Unsupported H3 residual layout")
    with torch.cuda.device(x.device):
        _gate[(n, triton.cdiv(width, 1024))](x, ff, table, ids, width, 1024)
    return x


class Request:
    def __init__(self, branch):
        self.keep = float(os.environ["H3_TRT_KEEP"])
        self.protect_first = int(os.environ["H3_TRT_FIRST"])
        self.protect_last = int(os.environ["H3_TRT_LAST"])
        self.steps = int(os.environ["H3_TRT_STEPS"])
        self.fused_fc2 = os.environ.get("H3_TRT_FC2") == "1"
        self.banded = os.environ.get("H3_TRT_BANDED") == "1"
        self.light = None
        self.parked = None
        self.counts = Counter()
        self.rope = None
        self.step = -1
        packed = branch.static_kwargs["packed_seq_params"]
        self.n = int(packed["max_seqlen_q"])
        if os.getenv("H3_CAPTURE_MODALITIES"):
            with open(os.environ["H3_CAPTURE_MODALITIES"], "xb") as f:
                torch.save(
                    dict(
                        n=self.n,
                        visual=branch.img_pos_dev.cpu(),
                        target=branch.img_target_seq_idx.cpu(),
                        audio=branch.audio_pos_dev.cpu(),
                    ),
                    f,
                )
        self.bounds = (0, self.n, int(branch.seq_len))
        if tuple(packed["cu_seqlens_q_host"]) != self.bounds or not 0 < self.n <= branch.seq_len:
            raise ValueError("Expected one packed H3 sequence with trailing padding")
        from trtllm_h3.schedule import budgets

        self.budgets = (
            json.loads(os.environ["H3_TRT_BUDGETS"])
            if "H3_TRT_BUDGETS" in os.environ
            else budgets(self.steps, self.keep, self.protect_first, self.protect_last)
        )
        device = branch.x_buffer.device
        rates = sorted(set(self.budgets) - {0.0})
        if os.getenv("H3_TRT_VISUAL_TILES") == "1":
            from trtllm_h3.compensated import VisualPlan, tile_order

            order = tile_order(branch.img_target_seq_idx, self.n, self.bounds[-1], 2)
            self.plans = {
                f: VisualPlan(self.n, branch.img_pos_dev, device, f, order=order) for f in rates
            }
        else:
            self.plans = {
                f: VideoBlocks(self.n, branch.img_target_seq_idx, device, f) for f in rates
            }
        self.plan = None
        self.packed = None
        self.fixed_gemm = False
        if os.environ.get("H3_TRT_PACKED") == "1":
            from trtllm_h3.packed_sm80 import PackedAttention

            self.fixed_gemm = os.getenv("H3_TRT_AUTO_GEMM") != "1"
            self.packed = PackedAttention(self.n, branch.x_buffer.device)

    def start_step(self, cache):
        self.step += 1
        if self.step >= self.steps:
            raise RuntimeError("Unexpected extra DiT evaluation")
        if self.rope is None:
            table, positions = cache
            # SGLang stores cos|sin halves. V2 needs two split-half tables.
            if table.ndim != 2 or table.shape[-1] != 96 or positions.numel() != self.bounds[-1]:
                raise ValueError(f"Bad rotary layout {table.shape}, {positions.shape}")
            cos, sin = table.index_select(0, positions.reshape(-1).long()).chunk(2, -1)
            self.rope = (torch.cat([cos, cos], -1), torch.cat([sin, sin], -1))
        self.plan = self.plans.get(self.budgets[self.step])
        self.sparse = self.plan is not None


def input_projection(rows, layer):
    """Use the tuned GEMM only on the measured H3 layouts."""
    if _REQUEST.banded:
        from trtllm_h3.counters.bands import project

        result = project(
            rows, layer.weight, layer.weight_scale, layer.bias, layer.quant_method.group_size
        )
        if result is not None:
            return layer._lightx(rows, result) if _REQUEST.light is not None else result
    y = layer(rows)[0]
    return layer._lightx(rows, y) if _REQUEST.light is not None else y


class ConvRotLinear(nn.Module):
    """Bind the already grouped-QKV-reordered checkpoint without a second copy."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        rows = x.reshape(-1, x.size(-1))
        if _REQUEST.light is not None or (_REQUEST.banded and x.size(-1) == 5376):
            if x.size(-1) == 7168:
                y = self.layer(rows)[0]
                return self.layer._lightx(rows, y).view(*x.shape[:-1], -1)
            return input_projection(rows, self.layer).view(*x.shape[:-1], -1)
        if _REQUEST.fixed_gemm and x.size(-1) == 7168:
            from sglang_h3.sm80 import try_linear

            y = try_linear(
                rows,
                self.layer.weight,
                self.layer.weight_scale,
                self.layer.bias,
                self.layer.quant_method.group_size,
                tuned=True,
            )
            if y is not None:
                return y.view(*x.shape[:-1], -1)
        return self.layer(rows)[0].view(*x.shape[:-1], -1)


class PackedSage(nn.Module):
    heads_first = False

    def forward(self, q, k, v, **kwargs):
        from sageattention import sageattn

        ctx = _REQUEST
        if q.shape != (1, ctx.bounds[-1], 56, 128) or q.shape != k.shape or k.shape != v.shape:
            raise ValueError(f"Unsupported QKV layout {q.shape}")
        if ctx.packed is not None:
            out = ctx.packed(q[0], k[0], v[0], ctx.plan)
            ctx.counts["sage_sparse" if ctx.sparse else "sage_full"] += 1
            ctx.counts["packed_qkv"] += 1
            return out.unsqueeze(0)
        if ctx.sparse:
            out = ctx.plan.attend(q[0], k[0], v[0], 128**-0.5)
            ctx.counts["sage_sparse"] += 1
            return out.unsqueeze(0)
        live = ctx.n
        out = sageattn(
            q[:, :live],
            k[:, :live],
            v[:, :live],
            tensor_layout="NHD",
            is_causal=False,
            sm_scale=128**-0.5,
            return_lse=False,
        )
        ctx.counts["sage_full"] += 1
        if live == q.size(1):
            return out
        return torch.nn.functional.pad(out, (0, 0, 0, 0, 0, q.size(1) - live))


class Attention(MiniMaxH3Attention):
    """V2 attention with native fused QK RMSNorm/RoPE and custom packed Sage."""

    def __init__(self, layer):
        # The upstream constructor would allocate an extra set of BF16 weights.
        nn.Module.__init__(self)
        self.use_async_ulysses = False
        self.qkv_mode = QKVMode.FUSE_QKV
        self.qk_norm = self.fuse_qk_norm_rope = True
        self.local_num_attention_heads = self.local_num_key_value_heads = layer.num_heads
        self.head_dim = layer.head_dim
        self.local_q_dim = self.local_kv_dim = layer.local_inner_dim
        self.qkv_proj = ConvRotLinear(layer.qkv_proj)
        self.to_out = nn.ModuleList([ConvRotLinear(layer.out_proj)])
        self.norm_q, self.norm_k = layer.q_norm, layer.k_norm
        for norm in (self.norm_q, self.norm_k):
            norm.allreduce = None
            norm.use_gemma = False
            norm.variance_epsilon = norm.eps
        self.attn = PackedSage()

    def _use_fused_qk_norm_rope(self, hidden_states, rotary_emb):
        if not super()._use_fused_qk_norm_rope(hidden_states, rotary_emb):
            raise RuntimeError("V2 fused QK normalization / RoPE rejected these inputs")
        _REQUEST.counts["v2_qk_rope"] += 1
        return True


class JointBlock(MiniMaxH3TransformerBlock):
    def __init__(self, layer, index):
        nn.Module.__init__(self)
        self.index = index
        self.attn = Attention(layer.attn)
        self.ff = layer.mlp
        self.norm1, self.norm2 = layer.norm1, layer.norm2
        self.adaln_proj = layer.adaln_proj
        self._fused_adaln = True

    def _forward_fused_adaln(
        self,
        hidden_states,
        temb,
        adaln_indices,
        rotary_emb,
        key_padding_mask,
        timestep,
        valid_seq_len,
        vsa_metadata,
        token_tags,
    ):
        # temb has already received SiLU in the host. Project exactly once.
        chunks = self.adaln_proj(temb)
        table = packed_table(chunks) if _REQUEST.fused_fc2 else torch.cat(chunks, dim=-1)
        h = h3_norm_mod(
            hidden_states, self.norm1.weight, table, adaln_indices, self.norm1.eps, 1, 0
        )
        a = self.attn(h, rotary_emb, valid_seq_len=valid_seq_len)
        x, h = h3_gate_res_norm_mod(
            hidden_states, a, self.norm2.weight, table, adaln_indices, self.norm2.eps, 2, 4, 3
        )
        if _REQUEST.fused_fc2:
            from trtllm_h3.swiglu import fc2

            up = input_projection(h.flatten(0, 1), self.ff.fc1)
            if _REQUEST.light is not None:
                ff, hidden = fc2(up, self.ff.fc2, tuned=_REQUEST.fixed_gemm, return_hidden=True)
                ff = self.ff.fc2._lightx(hidden, ff)
                del hidden
            else:
                ff = fc2(up, self.ff.fc2, tuned=_REQUEST.fixed_gemm)
            del up
        else:
            ff = self.ff(h.flatten(0, 1))
        out = residual_(x, ff, table, adaln_indices)
        _REQUEST.counts["v2_block"] += 1
        return out

    def run(
        self,
        x,
        *,
        adaln_input,
        combined_indices,
        rope_cache,
        cu_seqlens,
        cu_seqlens_host,
        max_seqlen,
        subblock_sparse_query_block_mask=None,
        ulysses_active=False,
        ring_active=False,
        adaln_params=None,
    ):
        ctx = _REQUEST
        if (
            tuple(cu_seqlens_host) != ctx.bounds
            or max_seqlen != ctx.n
            or ulysses_active
            or ring_active
            or adaln_params is not None
            or subblock_sparse_query_block_mask is not None
        ):
            raise ValueError("Unrecognized parallel, cache or sparse layout in H3")
        if self.index == 0:
            ctx.start_step(rope_cache)
        if ctx.counts["v2_block"] != ctx.step * 50 + self.index:
            raise RuntimeError("Unexpected block order")
        result = self(
            x.unsqueeze(0),
            adaln_input,
            combined_indices.contiguous(),
            ctx.rope,
            valid_seq_len=ctx.n,
        )
        return result[0]


def install(model, branch):
    global _REQUEST
    if (
        len(model.blocks) != 50
        or torch.cuda.get_device_capability() != (8, 0)
        or tensorrt_llm.__version__ != required_trtllm_version()
    ):
        raise RuntimeError("Only the pinned SM80 TensorRT-LLM H3 path is supported")
    _REQUEST = Request(branch)
    if os.getenv("H3_TRT_LIGHTX"):
        _REQUEST.light = model._lightx_counts
    if os.environ.get("H3_TRT_PARK") == "1":
        from trtllm_h3.compact import ParkedAdaLN

        if not hasattr(model, "_h3_parked"):
            model._h3_parked = ParkedAdaLN(model._h3_exact_adaln_cache)
        _REQUEST.parked = model._h3_parked
    if not getattr(model, "_v2_sm80_ready", False):
        if os.getenv("H3_CAPTURE_REPLAY"):
            from trtllm_h3.counters import capture

            capture.install(model, os.environ["H3_CAPTURE_REPLAY"])
        if os.getenv("H3_GEMM_PROBE"):
            from trtllm_h3 import projection_probe

            projection_probe.install(os.environ["H3_GEMM_PROBE"])
        if os.getenv("H3_TRT_PREVIEW_GRID") == "1":
            from trtllm_h3 import preview

            preview.install()
        if os.environ.get("H3_VAE_PROBE"):
            from trtllm_h3 import vae_probe

            vae_probe.install(
                os.environ["H3_VAE_PROBE"], spatial=os.getenv("H3_VAE_SPATIAL") == "1"
            )
        trace = os.environ.get("H3_NSIGHT_NVTX") == "1"
        if trace:
            from trtllm_h3.nsight import ranges

            ranges.install()
        for index, block in enumerate(model.blocks):
            joint = JointBlock(block, index)
            if trace:
                ranges.bind(joint)
            block.forward = joint.run
        model._v2_sm80_ready = True


def audit(steps):
    ctx = _REQUEST
    hits = ctx.counts
    sparse = 50 * sum(bool(f) for f in ctx.budgets)
    if (
        steps != ctx.steps
        or hits["v2_block"] != hits["v2_qk_rope"]
        or hits["v2_block"] != 50 * steps
        or hits["packed_qkv"] != 50 * steps * (ctx.packed is not None)
        or hits["sage_sparse"] != sparse
        or hits["sage_full"] != 50 * steps - sparse
    ):
        raise RuntimeError(f"Incomplete TensorRT-LLM H3 dispatch: {hits}")
    parked = ctx.parked.park(steps) if ctx.parked else None
    if ctx.light is not None:
        if any(ctx.light[k] != 50 * steps for k in ("qkv", "out", "fc1", "fc2")):
            raise RuntimeError(f"Incomplete LightX2V execution: {ctx.light}")
        hits.update({"light_" + k: v for k, v in ctx.light.items()})
    return dict(
        version=tensorrt_llm.__version__,
        counts=dict(hits),
        bounds=ctx.bounds,
        parked_adaln=parked,
        fused_fc2=ctx.fused_fc2,
        plan=ctx.plans[ctx.keep].stats if ctx.keep in ctx.plans else None,
        budgets=ctx.budgets,
        plans={str(f): p.stats for f, p in ctx.plans.items()},
        first=ctx.protect_first,
        last=ctx.protect_last,
        keep=ctx.keep,
    )
