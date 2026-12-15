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

"""Time the dual-output FC2 kernel against a separate BF16 activation on A100."""

import argparse
from pathlib import Path
from statistics import median

import torch
from sglang.kernels.ops.activation.activation import silu_and_mul_with_activation_rounding

from trtllm_h3.swiglu import quantize_swiglu
from trtllm_h3.utils import atomic_json


@torch.inference_mode()
def measure(rows):
    torch.manual_seed(43)
    x = torch.randn(rows, 28672, device="cuda", dtype=torch.bfloat16)

    def separate():
        return *quantize_swiglu(x), silu_and_mul_with_activation_rounding(x)

    def fused():
        return quantize_swiglu(x, return_hidden=True)

    delta = [(a != b).count_nonzero().item() for a, b in zip(separate(), fused(), strict=True)]
    samples = {"separate": [], "fused": []}
    variants = list(zip(samples, [separate, fused]))
    for i in range(44):
        for name, op in variants[:: (-1) ** i]:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            op()
            b.record()
            b.synchronize()
            if i >= 4:
                samples[name].append(a.elapsed_time(b))
    return dict(
        rows=rows,
        mismatches=delta,
        samples_ms=samples,
        median_ms={k: median(v) for k, v in samples.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = [measure(n) for n in (26688, 26752)]
    atomic_json(args.output, results)
    for r in results:
        print(r["rows"], r["mismatches"], r["median_ms"])
