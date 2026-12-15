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

"""Diagnostic-only single-request activation capture for isolated SM80 replay."""

from pathlib import Path

import torch


def install(model, directory):
    from trtllm_h3 import blocks
    from trtllm_h3.packed_sm80 import PackedAttention

    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def save(name, tensors):
        with (root / (name + ".pt")).open("xb") as f:
            torch.save(
                {
                    k: v.detach().cpu().contiguous() if torch.is_tensor(v) else v
                    for k, v in tensors.items()
                },
                f,
            )
        print("CAPTURED", name, flush=True)

    def linear(tag):
        def before(mod, args):
            if blocks._REQUEST.step == 9:
                save(
                    tag,
                    dict(
                        x=args[0].reshape(-1, args[0].size(-1)),
                        w=mod.weight,
                        scale=mod.weight_scale,
                    ),
                )

        return before

    model.blocks[25].attn.qkv_proj.register_forward_pre_hook(linear("qkv"))
    model.blocks[25].mlp.fc1.register_forward_pre_hook(linear("fc1"))
    original = PackedAttention.__call__

    def capture(self, q, k, v, plan):
        ctx = blocks._REQUEST
        step, layer = ctx.step + 1, ctx.counts["v2_block"] % 50
        if (step, layer) in {(1, 25), (10, 5), (10, 25), (10, 45), (20, 25)}:
            save(
                f"attn_{step:02d}_{layer:02d}",
                dict(
                    q=q,
                    k=k,
                    v=v,
                    n=self.n,
                    strides=[x.stride() for x in (q, k, v)],
                    ids=plan.select(q, k) if plan else self.unused,
                    eligible=plan.eligible if plan else self.dense,
                    keep=plan.keep if plan else 0,
                ),
            )
        return original(self, q, k, v, plan)

    PackedAttention.__call__ = capture
