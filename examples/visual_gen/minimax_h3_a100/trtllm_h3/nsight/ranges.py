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

"""Profiling-only NVTX hooks. No synchronization or event timers on the hot path."""

from functools import wraps

from torch.cuda import nvtx


def wrap(obj, name, label):
    fn = getattr(obj, name)

    @wraps(fn)
    def marked(*args, **kwargs):
        with nvtx.range(label if isinstance(label, str) else label(*args, **kwargs)):
            return fn(*args, **kwargs)

    setattr(obj, name, marked)


def install():
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3
    from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
    from sglang_h3 import sm80
    from sglang_h3.optimizations import ExactAdaLNCache

    from trtllm_h3 import blocks, swiglu

    if getattr(blocks, "_nvtx_on", False):
        return
    blocks._nvtx_on = True

    # Installed partway through the unmeasured warm-up. The next request has
    # full stage markers, including the encoders that run before denoising.
    wrap(PipelineStage, "__call__", lambda stage, *a, **kw: "stage/" + type(stage).__name__)

    def layer_label(layer, *a, **kwargs):
        ctx = blocks._REQUEST
        step = ctx.step + (layer.index == 0)
        mode = "sparse" if ctx.budgets[step] else "full"
        return f"block/{mode}/{step + 1:02d}/{layer.index:02d}"

    wrap(blocks.JointBlock, "run", layer_label)
    wrap(blocks.Attention, "_project_qkv", "op/qk_rope")
    wrap(
        blocks.PackedSage,
        "forward",
        lambda *a, **kw: "op/sparse_attn" if blocks._REQUEST.sparse else "op/full_attn",
    )
    wrap(blocks.VideoBlocks, "select", "op/routing")
    from trtllm_h3 import compensated, light

    wrap(compensated.VisualPlan, "select", "op/routing")
    wrap(light.LowRank, "__call__", lambda adapter, *a, **kw: "op/light_" + adapter.key)
    wrap(blocks, "h3_norm_mod", "op/norm")
    wrap(blocks, "h3_gate_res_norm_mod", "op/gate_norm")
    wrap(blocks, "residual_", "op/residual")
    wrap(
        blocks,
        "input_projection",
        lambda rows, layer: "op/qkv" if layer.weight.shape[0] == 21504 else "op/fc1",
    )
    wrap(h3, "_silu_mul", "op/swiglu")
    wrap(swiglu, "fc2", "op/fc2")
    wrap(swiglu, "quantize_swiglu", "op/swiglu_quant")
    wrap(sm80, "quantize", "op/convrot_quant")
    project = ExactAdaLNCache.project

    @wraps(project)
    def trace_key(cache, name, value, original):
        if value is cache.current_input:
            return project(cache, name, value, original)
        with nvtx.range("cache/adaln_key"):
            return project(cache, name, value, original)

    ExactAdaLNCache.project = trace_key


def bind(block):
    for mod, label in [
        (block.attn.qkv_proj, "qkv"),
        (block.attn.to_out[0], "out"),
        (block.ff.fc1, "fc1"),
        (block.ff.fc2, "fc2"),
        (block.adaln_proj, "adaln"),
    ]:
        wrap(mod, "forward", "op/" + label)
    return block
