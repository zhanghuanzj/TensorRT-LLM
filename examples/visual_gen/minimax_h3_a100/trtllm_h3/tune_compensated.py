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

"""Measure H3 attention on real QKV. Grid and ablation include packing and selection."""

import argparse
import statistics
from pathlib import Path

import torch
from sglang_h3.sparse_sm80 import VideoBlocks, _attention_kernel

from trtllm_h3.compensated import run
from trtllm_h3.packed_sm80 import prepare
from trtllm_h3.utils import atomic_json


def bench(variants, n, repeats):
    result = {}
    for key, func in variants.items():
        y = func()
        if not result:
            reference = y[:n].float()
            denom = reference.square().sum()
        diff = (y[:n].float() - reference).square().sum()
        err = float((diff / denom).sqrt())
        if not 0 <= err < 10 or y[n:].count_nonzero().item():
            raise ValueError(f"{key} precision or padding failure")
        result[key] = dict(relative_l2=err, ms=[])
        print(key, round(err, 5), flush=True)
    del reference, y
    keys = list(variants)
    for i in range(repeats):
        shift = i % len(keys)
        for key in keys[shift:] + keys[:shift]:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            variants[key]()
            b.record()
            b.synchronize()
            result[key]["ms"].append(a.elapsed_time(b))
    for k, v in result.items():
        v["median_ms"] = statistics.median(v["ms"])
    print({k: round(v["median_ms"], 3) for k, v in result.items()}, flush=True)
    return result


@torch.inference_mode()
def compare(path, repeats, mode, meta):
    data = torch.load(path, map_location="cuda", weights_only=True)
    q, k, v = [data[t] for t in ("q", "k", "v")]
    n = data["n"]

    # Preserve the strides of the original views, including interleaved V.
    def layout(t, strides):
        return torch.empty_strided(t.shape, strides, dtype=t.dtype, device=t.device).copy_(t)

    q, k, v = [layout(t, s) for t, s in zip((q, k, v), data["strides"], strict=True)]
    packed = prepare(q, k, v, n)
    center = k[:n].mean(0)
    qi, qs, ki, ks, value = packed
    empty = torch.empty(1, dtype=torch.int32, device=q.device)
    dense = torch.zeros((n + 127) // 128, dtype=torch.bool, device=q.device)

    def vanilla(ids, eligible, keep):
        out = q.new_empty(q.shape)
        args = qi, ki, value, out, qs, ks, ids, eligible
        status = _attention_kernel()(
            *(x.data_ptr() for x in args),
            n,
            keep,
            128**-0.5,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(status)
        out[n:].zero_()
        return out

    variants = {"full": lambda: vanilla(empty, dense, 0)}

    def add(name, ids, eligible, configs):
        variants[name] = lambda: vanilla(ids, eligible, ids.size(-1))
        for group, bias, bq, bk in configs:
            label = f"{name}_g{group}_b{bias}_{bq}x{bk}"
            variants[label] = lambda g=group, a=bias, r=bq, c=bk: run(
                q, k, v, n, packed, ids, eligible, center, g, a, r, c
            )

    if data["keep"]:
        add("orig40", data["ids"], data["eligible"], [])
    indices = torch.load(meta, weights_only=True)
    if indices["n"] != n:
        raise ValueError("Mismatched modality and QKV lengths")
    img = indices["visual"]
    target = indices["target"]

    def add_plan(label, rows, fraction, configs):
        plan = VideoBlocks(n, rows, q.device, fraction)
        ids = plan.select(q, k)
        add(label, ids, plan.eligible, configs)

    if mode in ("grid", "ablation"):
        from trtllm_h3.compensated import VisualPlan, tile_order
        from trtllm_h3.packed_sm80 import PackedAttention

        op = PackedAttention(n, q.device)

        def apply(plan):
            return lambda: op(q, k, v, plan)

        variants = {"full": apply(None), "orig40": apply(VideoBlocks(n, target, q.device, 0.4))}
        if mode == "ablation":
            from types import SimpleNamespace

            order = tile_order(target, n, len(q), 2)
            plan = VisualPlan(n, img, q.device, 0.25, order=order, router=32, bias=2.0)
            raw = SimpleNamespace(n=n, select=plan.select, eligible=plan.eligible, keep=plan.keep)

            def without_correction():
                args = [x.index_select(0, plan.order) for x in (q, k, v)]
                return op(*args, raw).index_select(0, plan.inverse)

            variants["drop"] = without_correction
            for bias in (0, 1, 2, 3):
                variants[f"comp{bias}"] = apply(
                    VisualPlan(n, img, q.device, 0.25, order=order, router=32, bias=float(bias))
                )
            return bench(variants, n, repeats)
        for t in (0, 1, 2, 4, 8):
            order = tile_order(target, n, len(q), t) if t else None
            for r in (0, 32, 16):
                plan = VisualPlan(n, img, q.device, 0.25, order=order, router=r, bias=2.0)
                variants[f"t{t}_r{r}"] = apply(plan)
        return bench(variants, n, repeats)
    if mode == "sweep":
        add_plan(
            "visual20", img, 0.20, [(g, b, 64, 64) for g in (64, 32, 16) for b in (0, 1, 2, 3)]
        )
    elif mode == "tiles":
        add_plan(
            "visual20",
            img,
            0.20,
            [
                (g, 1, r, c)
                for g in (64, 32)
                for r, c in ((64, 64), (64, 128), (128, 64), (32, 64), (128, 32))
            ],
        )
    else:
        opts = [(64, 0, 64, 64), (64, 1, 64, 64), (32, 1, 64, 64)]
        add_plan("target25", target, 0.25, opts[:2])
        for f in (0.15, 0.20, 0.25, 0.30):
            add_plan(f"visual{round(100 * f)}", img, f, opts)
    return bench(variants, n, repeats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument(
        "--mode", choices=("sweep", "tiles", "compare", "grid", "ablation"), default="compare"
    )
    p.add_argument("--layers", nargs="+", default=["10_25"])
    p.add_argument("--repeat", type=int, default=12)
    a = p.parse_args()
    out = {}
    for key in a.layers:
        print(key, flush=True)
        out[key] = compare(a.samples / f"attn_{key}.pt", a.repeat, a.mode, a.meta)
        atomic_json(a.output, out)
        torch.cuda.empty_cache()
