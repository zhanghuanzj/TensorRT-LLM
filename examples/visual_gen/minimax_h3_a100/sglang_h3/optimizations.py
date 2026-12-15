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

"""Exact, bounded caching for serialized INT8 AdaLN in one resident worker.

Unlike SGLang's BF16-only AdaLN plan cache, this calls the loaded INT8
projection unchanged, then memoizes its outputs. No dequantization, timestep
interpolation, layer skipping or weight release is involved.
"""

import os
from collections import Counter, OrderedDict
from types import MethodType

_attention_counters = None
_split_counters = Counter()


class ExactAdaLNCache:
    def __init__(self, model, max_bytes):
        self.entries = OrderedDict()
        self.max_bytes = max_bytes
        self.bytes = 0
        self.hits = self.misses = self.projections = 0
        self.current_input = self.current = None
        self.originals = []
        self.hook = model.register_forward_pre_hook(self.begin_forward)
        for name, module in model.named_modules():
            if type(module).__name__ != "MiniMaxH3AdalnProj":
                continue
            original = module.forward
            self.originals.append((module, original))

            def forward(module, value, _name=name, _original=original):
                return self.project(_name, value, _original)

            module.forward = MethodType(forward, module)
        if len(self.originals) != 51:
            self.close()
            raise RuntimeError("Exact AdaLN cache requires the pinned 50-block H3 model")

    def begin_forward(self, module, args):
        self.current_input = self.current = None

    def project(self, name, value, original):
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError("Exact AdaLN cache is inference-only")
        if value is not self.current_input:
            key = (
                str(value.device),
                str(value.dtype),
                tuple(value.shape),
                value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes(),
            )
            self.current_input = value
            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)
                self.current = self.entries[key]
            else:
                self.misses += 1
                self.current = {"values": {}, "bytes": 0}
                self.entries[key] = self.current
        entry = self.current
        if name not in entry["values"]:
            result = original(value)
            self.projections += 1
            # Chunk views share one contiguous projection output; total numel
            # counts its storage once, without caching unrelated model buffers.
            size = sum(item.numel() * item.element_size() for item in result)
            if size > self.max_bytes:
                raise RuntimeError("AdaLN cache budget smaller than one projection")
            entry["values"][name] = result
            entry["bytes"] += size
            self.bytes += size
            while self.bytes > self.max_bytes and len(self.entries) > 1:
                _, removed = self.entries.popitem(last=False)
                self.bytes -= removed["bytes"]
            if self.bytes > self.max_bytes:
                raise RuntimeError("AdaLN cache budget smaller than one timestep")
        return entry["values"][name]

    def stats(self):
        return {
            "entries": len(self.entries),
            "bytes": self.bytes,
            "hits": self.hits,
            "misses": self.misses,
            "original_projection_calls": self.projections,
            "budget_bytes": self.max_bytes,
        }

    def close(self):
        self.hook.remove()
        for module, original in self.originals:
            module.forward = original
        self.entries.clear()
        self.current_input = self.current = None
        self.bytes = 0


def install_optimizations(model, branch=None):
    global _attention_counters
    if os.environ.get("H3_SGLANG_COMPILE", "0") != "1":
        _attention_counters = install_attention_audit(model)
    fraction = float(os.environ.get("H3_SGLANG_SPARSE_KEEP", "0"))
    if fraction:
        from sglang_h3.sparse_sm80 import VideoBlocks

        packed = branch.static_kwargs["packed_seq_params"]
        n = packed["max_seqlen_q"]
        if packed["cu_seqlens_q_host"] != (0, n, branch.seq_len):
            raise RuntimeError("Sparse H3 requires one packed sequence")
        plan = VideoBlocks(n, branch.img_target_seq_idx, branch.x_buffer.device, fraction)
        model._h3_attention_calls.plan_stats = plan.stats
        for block in model.blocks:
            impl = block.attn._attention_impl
            if type(impl).__name__ != "SageAttentionImpl":
                raise RuntimeError("Sparse H3 requires SageAttention")
            impl._h3_plan = plan
    if os.environ.get("H3_SGLANG_INT8_SPLIT", "0") == "1":
        install_int8_splitting()
    enabled = os.environ.get("H3_SGLANG_ADALN_CACHE", "0") == "1"
    if enabled and not hasattr(model, "_h3_exact_adaln_cache"):
        budget = int(os.environ.get("H3_SGLANG_ADALN_CACHE_MIB", "1536")) * 1024**2
        model._h3_exact_adaln_cache = ExactAdaLNCache(model, budget)
    if os.environ.get("H3_TRT_V2") == "1":
        from trtllm_h3.blocks import install

        install(model, branch)
    return getattr(model, "_h3_exact_adaln_cache", None)


def install_attention_audit(model):
    """Count the backend instances actually called, without timing GPU work."""
    if hasattr(model, "_h3_attention_calls"):
        return model._h3_attention_calls
    counters = Counter()
    # H3 resolves the deferred backend lazily; force the same resolution once
    # before wrapping its final implementation objects.
    model._resolve_attention_backend_once()
    for module in model.modules():
        if type(module).__name__ != "MiniMaxH3Attention":
            continue
        impl = module._attention_impl
        original = impl.forward_varlen
        name = type(impl).__name__

        def forward(*args, _original=original, _name=name, _impl=impl, **kwargs):
            plan = getattr(_impl, "_h3_plan", None)
            if plan is not None:
                if kwargs["max_seqlen"] != plan.n or kwargs["cu_seqlens_host"] != (
                    0,
                    plan.n,
                    len(args[0]),
                ):
                    raise RuntimeError("Unexpected sparse sequence bounds")
                counters["SparseSageSM80"] += 1
                return plan.attend(*args, scale=_impl.softmax_scale)
            counters[_name] += 1
            return _original(*args, **kwargs)

        impl.forward_varlen = forward
    model._h3_attention_calls = counters
    return counters


def sparse_plan_stats():
    return getattr(_attention_counters, "plan_stats", None)


def attention_stats():
    return dict(_attention_counters) if _attention_counters is not None else None


def install_int8_splitting():
    """A100-specific measured winners; leave FC1/FC2 and small M untouched."""
    import torch
    from sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_comfy_kitchen import (
        _OUT_DTYPE_CODE,
        ConvRotInt8ComfyKitchenLinearMethod,
    )

    cls = ConvRotInt8ComfyKitchenLinearMethod
    if getattr(cls, "_h3_split_installed", False):
        return
    if torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("Measured INT8 split preset is validated only on SM80")
    original = cls.apply

    def apply(method, layer, x, bias=None):
        shape = tuple(x.shape)
        n, k = layer.weight.shape
        m = x.numel() // shape[-1]
        if (k, n) not in ((5376, 21504), (7168, 5376)) or m < 16384:
            return original(method, layer, x, bias)
        rows = x.reshape(-1, shape[-1]).contiguous()
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        for start in range(0, m, 4096):
            out[start : start + 4096] = torch.ops.comfy_kitchen.int8_linear(
                rows[start : start + 4096],
                layer.weight,
                layer.weight_scale,
                bias,
                _OUT_DTYPE_CODE[x.dtype],
                True,
                method.group_size,
            )
        _split_counters[f"K{k}_N{n}"] += 1
        return out.reshape(*shape[:-1], n)

    cls.apply = apply
    cls._h3_split_installed = True


def int8_split_stats():
    return dict(_split_counters)
