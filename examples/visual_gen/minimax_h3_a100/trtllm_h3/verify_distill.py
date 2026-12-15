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

"""Check held-out activation rows on every merged projection, in the original basis."""

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from trtllm_h3.distill import get_weights, parameters
from trtllm_h3.utils import atomic_json


@torch.inference_mode()
def check(steps):
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight

    file, info = get_weights(steps)
    name, _, _ = parameters(file.parent, steps)
    base = Path(
        json.loads((Path(os.environ["H3_SG_SOURCE"]) / "models.json").read_text())["files"][
            "ref2va"
        ]["path"]
    )
    rows = []
    torch.manual_seed(312)
    with (
        safe_open(base, framework="pt") as old,
        safe_open(file, framework="pt") as new,
        safe_open(file.parent / name, framework="pt") as adapter,
    ):
        if set(old.keys()) != set(new.keys()):
            raise RuntimeError("Layout changed")
        for refiner in (True, False):
            for i in range(2 if refiner else 50):
                src = (
                    ("token_refiner.refiner_blocks." if refiner else "transformer_blocks.")
                    + str(i)
                    + "."
                )
                dst = ("token_refiner.blocks." if refiner else "blocks.") + str(i) + "."
                for dest, sources in [
                    ("attn.qkv_proj", ["attn.to_q", "attn.to_k", "attn.to_v"]),
                    ("attn.out_proj", ["attn.to_out.0"]),
                    ("mlp.fc1", ["ff.net.0.proj"]),
                    ("mlp.fc2", ["ff.net.2"]),
                ]:
                    path = dst + dest
                    n, k = old.get_tensor(path + ".weight").shape
                    x = torch.randn(8, k)
                    rotated = x if refiner else rotate_int8_convrot_weight(x, 256)
                    # Cover all heads and both SwiGLU halves, without full dequantization.
                    idx = torch.arange(0, n, 32)

                    def project(weights):
                        w = weights.get_tensor(path + ".weight")[idx].float()
                        if not refiner:
                            w.mul_(weights.get_tensor(path + ".weight_scale")[idx])
                        return rotated @ w.T

                    def change(source):
                        a = adapter.get_tensor(src + source + ".lora_A.default.weight").float()
                        b = adapter.get_tensor(src + source + ".lora_B.default.weight")[
                            ::32
                        ].float()
                        return (x @ a.T) @ b.T / 16

                    parts = [change(key) for key in sources]
                    if len(parts) == 3:
                        delta = torch.stack([p.view(8, 56, 4) for p in parts], 2).flatten(1)
                    elif dest == "mlp.fc1":
                        value, gate = parts[0].chunk(2, 1)
                        delta = torch.cat([gate, value], 1)
                    else:
                        delta = parts[0]
                    before, after = project(old), project(new)
                    residual = (after - before - delta).norm()
                    row = dict(
                        name=path,
                        relative_l2=float(residual / (before + delta).norm()),
                        relative_to_delta=float(residual / delta.norm()),
                    )
                    if not 0 <= row["relative_l2"] < 0.08:
                        raise RuntimeError(row)
                    rows.append(row)
    assert len(rows) == 208
    return dict(merge=info, projections=rows, max_relative_l2=max(t["relative_l2"] for t in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps", type=int, choices=[4, 8])
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = check(a.steps)
    atomic_json(a.output, result)
    print(a.steps, result["max_relative_l2"])
