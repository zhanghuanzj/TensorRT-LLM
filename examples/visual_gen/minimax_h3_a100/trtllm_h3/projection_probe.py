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

"""Opt-in paired CUTLASS replay on real tensors. Exclude these runs from throughput."""

from collections import Counter
from statistics import median

import torch

from trtllm_h3.utils import atomic_json


def install(dest):
    from pathlib import Path

    from comfy_kitchen.backends.cuda import _C
    from comfy_kitchen.backends.cuda import _wrap_for_dlpack as wrap
    from sglang_h3 import sm80

    original = sm80.dequant_mm
    seen, results = Counter(), {}

    def paired(q, weight, xs, scale, out, *, tuned=False):
        if len(weight) == 5376 and len(q) in (26688, 26752) and q.size(1) in (7168, 14336):
            key = f"{len(q)}_{q.size(1)}"
            i = seen[key]
            seen[key] += 1
            # One in five blocks, including the beginning and end of each step.
            if i % 5 == 0:
                row = results.setdefault(key, dict(auto=[], plain=[], order=[], mismatches=0))
                other = torch.empty_like(out)

                def args():
                    return wrap(q), wrap(weight), wrap(xs), wrap(scale)

                stream = torch.cuda.current_stream().cuda_stream
                empty = out.new_empty(0)

                def auto():
                    return _C.cutlass_int8_dequant(*args(), wrap(empty), wrap(out), 2, stream)

                def plain():
                    return _C.cutlass_int8_dequant_config(*args(), wrap(other), 2, 0, stream)

                fns = [("auto", auto), ("plain", plain)]
                if i % 2:
                    fns.reverse()
                events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                for j, (_, fn) in enumerate(fns):
                    events[j].record()
                    if not fn():
                        raise RuntimeError("CUTLASS replay failed")
                events[-1].record()
                events[-1].synchronize()
                for j, (name, _) in enumerate(fns):
                    row[name].append(events[j].elapsed_time(events[j + 1]))
                    row[name + "_median_ms"] = median(row[name])
                row["order"].append(fns[0][0])
                row["mismatches"] += int((out != other).sum())
                if len(row["auto"]) % 10 == 0:
                    atomic_json(Path(dest), results)
        return original(q, weight, xs, scale, out, tuned=tuned)

    sm80.dequant_mm = paired
