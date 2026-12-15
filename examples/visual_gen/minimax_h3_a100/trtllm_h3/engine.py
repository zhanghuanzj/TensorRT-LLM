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

"""A100 Ref2VA request host. V2 runs the joint transformer in the GPU worker."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

from sglang_h3.engine import SGLangH3Engine

from trtllm_h3.schedule import budgets


@contextmanager
def engine(
    output,
    *,
    steps,
    keep=0.0,
    first=0,
    last=0,
    tile_batch=1,
    fused_fc2=False,
    park_adaln=False,
    ramp=(),
    packed=False,
    preview_grid=False,
    auto_gemm=False,
    banded=False,
    visual_tiles=False,
    distilled=False,
    video_shift=12.0,
):
    schedule = budgets(steps, keep, first, last, ramp)
    if visual_tiles and (not packed or not keep):
        raise ValueError("Compensated attention needs the packed sparse SM80 path")
    if tile_batch not in (1, 2, 4) or preview_grid and tile_batch != 2:
        raise ValueError("Invalid VAE tile batch")
    if "H3_SG_SOURCE" not in os.environ:
        raise RuntimeError("Use bash trtllm_h3/python.sh")
    adapter = None
    if distilled:
        from trtllm_h3.light import get_adapter

        adapter = get_adapter(steps)
    env = dict(
        H3_TRT_AUTO_GEMM=str(int(auto_gemm)),
        H3_TRT_BANDED=str(int(banded)),
        H3_TRT_LIGHTX=str(steps) if distilled else "",
        H3_TRT_VISUAL_TILES=str(int(visual_tiles)),
        H3_TRT_PREVIEW_GRID=str(int(preview_grid)),
        H3_TRT_V2="1",
        H3_TRT_KEEP=str(keep),
        H3_TRT_STEPS=str(steps),
        H3_TRT_BUDGETS=json.dumps(schedule),
        H3_TRT_PACKED=str(int(packed)),
        H3_TRT_FIRST=str(first),
        H3_TRT_LAST=str(last),
        H3_TRT_FC2=str(int(fused_fc2)),
        H3_TRT_PARK=str(int(park_adaln)),
    )
    original = {k: os.getenv(k) for k in env}
    os.environ.update(env)
    try:
        with SGLangH3Engine(
            Path(os.environ["H3_SG_SOURCE"]),
            output,
            variant="ref2va",
            attention="sage_attn",
            steps=steps,
            sampler="euler" if distilled else "res_multistep",
            video_shift=video_shift,
            quality="lossless" if tile_batch > 1 else "exact",
            adaln_cache=True,
            sm80=True,
            tile_batch=tile_batch,
        ) as host:
            host.adapter_info = adapter
            yield host
    finally:
        for k, v in original.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
