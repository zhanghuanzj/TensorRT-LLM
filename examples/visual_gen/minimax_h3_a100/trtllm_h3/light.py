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

"""LightX2V residuals on the unmodified H3 Ref2VA checkpoint, after INT8 projection."""

import json
import os
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

from trtllm_h3.distill import BASE, REV, SCALE, digest, parameters


def get_adapter(steps):
    base = json.loads((Path(os.environ["H3_SG_SOURCE"]) / "models.json").read_text())["files"][
        "ref2va"
    ]
    name, sha, _ = parameters(Path("."), steps)
    path = Path(os.environ["H3_TRT_RUNTIME"]) / "ref2va-lightx" / name
    if base["sha256"] != BASE or not base["verified_full_sha256"] or digest(path) != sha:
        raise RuntimeError("Unexpected base checkpoint or adapter")
    return dict(
        base=BASE,
        adapter=sha,
        revision=REV,
        steps=steps,
        scale=SCALE,
        projections=208,
        mode="bf16_residual",
        file=name,
    )


class LowRank:
    """Run the down projections together. Write the scaled residual into the base output."""

    def __init__(self, a, b, counter, key):
        self.a = torch.cat(a) if len(a) > 1 else a[0]
        self.b = b
        self.counter, self.key = counter, key

    def __call__(self, x, out):
        x = x.reshape(-1, x.shape[-1])
        if (
            x.dtype != self.a.dtype
            or not out.is_contiguous()
            or x.size(0) != out.numel() // out.size(-1)
        ):
            raise ValueError(f"Unexpected H3 LoRA input {x.shape}, {x.dtype}, {out.shape}")
        z = torch.mm(x, self.a.T)
        y = out.view(len(x), -1)
        if len(self.b) == 1:
            y.addmm_(z, self.b[0].T, alpha=SCALE)
        else:
            # Q, K and V have independent rank-128 factors, not a dense rank-384 B.
            for i, weight in enumerate(self.b):
                y[:, i * 7168 : (i + 1) * 7168].addmm_(
                    z[:, i * 128 : (i + 1) * 128], weight.T, alpha=SCALE
                )
        self.counter[self.key] += 1
        return out


def refine(module, args, result):
    out, bias = result
    return module._lightx(args[0], out), bias


def install(model, steps, device):
    if hasattr(model, "_lightx_counts"):
        if steps != model._lightx_steps:
            raise RuntimeError("A new worker is required to change the adapter")
        model._lightx_counts.clear()
        return
    name, _, _ = parameters(Path("."), steps)
    path = Path(os.environ["H3_TRT_RUNTIME"]) / "ref2va-lightx" / name
    counts = Counter()
    with safe_open(path, framework="pt", device="cpu") as adapter:
        if float(adapter.metadata()["alpha"]) != 8 or len(adapter.keys()) != 624:
            raise ValueError("Unexpected adapter layout")
        num = 0
        for blocks, origin, refiner in [
            (model.token_refiner.blocks, "token_refiner.refiner_blocks", True),
            (model.blocks, "transformer_blocks", False),
        ]:
            for i, block in enumerate(blocks):
                spec = [
                    (block.attn.qkv_proj, ["attn.to_q", "attn.to_k", "attn.to_v"], "qkv"),
                    (block.attn.out_proj, ["attn.to_out.0"], "out"),
                    (block.mlp.fc1, ["ff.net.0.proj"], "fc1"),
                    (block.mlp.fc2, ["ff.net.2"], "fc2"),
                ]
                for layer, parts, key in spec:
                    a, b = [], []
                    for part in parts:
                        pre = f"{origin}.{i}.{part}.lora_"
                        left = adapter.get_tensor(pre + "A.default.weight")
                        right = adapter.get_tensor(pre + "B.default.weight")
                        if key == "fc1":
                            right = torch.cat(right.chunk(2)[::-1])
                        if (
                            left.dtype != torch.bfloat16
                            or right.dtype != torch.bfloat16
                            or left.shape != (128, layer.weight.size(1))
                            or right.shape != (layer.weight.size(0) // len(parts), 128)
                        ):
                            raise ValueError(pre)
                        a.append(left.to(device, non_blocking=True))
                        b.append(right.to(device, non_blocking=True))
                    layer._lightx = LowRank(a, b, counts, ("refiner_" if refiner else "") + key)
                    if refiner:
                        layer.register_forward_hook(refine)
                    num += 1
    if num != 208:
        raise RuntimeError("Missing LightX2V projections")
    model._lightx_counts = counts
    model._lightx_steps = steps
