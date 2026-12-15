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

"""Optional second-order sampler matching the existing H3 res_multistep math."""

import json
import math
import os
import time
from pathlib import Path

import torch


def coefficients(sigmas):
    values = [float(s) for s in sigmas]
    result = []
    for i, (current, following) in enumerate(zip(values, values[1:])):
        if i == 0 or current == 0 or following == 0:
            result.append(None)
            continue
        h = math.log(current / following)
        c2 = math.log(current / values[i - 1]) / h
        if h <= 0 or c2 == 0 or not math.isfinite(c2):
            result.append(None)
            continue
        phi1 = math.expm1(-h) / (-h)
        phi2 = (phi1 - 1) / (-h)
        result.append((h * (phi1 - phi2 / c2), h * (phi2 / c2)))
    return result


class ResMultistepUpdate:
    def __init__(self, sigmas, device):
        self.sigmas = [float(s) for s in sigmas]
        self.coefficients = coefficients(self.sigmas)
        self.ratios = torch.tensor(
            [b / a if a else 0 for a, b in zip(self.sigmas, self.sigmas[1:])],
            dtype=torch.float32,
            device=device,
        )
        self.previous = None
        self.step = 0

    def __call__(
        self,
        state,
        velocity,
        *,
        sigma_t,
        sigma_curr,
        sigma_ratio,
        one_minus_sigma_ratio,
        denoised_scratch,
    ):
        # Keep the original operation order and fp32 rounding boundaries.
        denoised = state + sigma_t * velocity
        ratio = self.ratios[self.step]
        coeff = self.coefficients[self.step]
        if self.sigmas[self.step + 1] == 0:
            updated = denoised
        elif coeff is not None and self.previous is not None:
            updated = ratio * state + coeff[0] * denoised + coeff[1] * self.previous
        else:
            updated = ratio * state + (1 - ratio) * denoised
        self.previous = denoised
        state.copy_(updated)
        self.step += 1


def select_updates(default, video_sigmas, audio_sigmas, device):
    mode = os.environ.get("H3_SGLANG_SAMPLER", "euler")
    if mode == "euler":
        return default, default
    if mode == "res_multistep":
        return ResMultistepUpdate(video_sigmas, device), ResMultistepUpdate(audio_sigmas, device)
    raise ValueError(f"Unsupported H3_SGLANG_SAMPLER: {mode}")


def audit_denoising(video_sigmas, audio_sigmas, model_evaluations, *, exact_adaln_cache=None):
    mode = os.environ.get("H3_SGLANG_SAMPLER", "euler")
    record = {
        "sampler": mode,
        "actual_dit_calls": model_evaluations,
        "sigma_points": len(video_sigmas),
        "video_sigmas": list(video_sigmas),
        "audio_sigmas": list(audio_sigmas),
        "completed_at_unix": time.time(),
    }
    if exact_adaln_cache is not None:
        record["exact_adaln_cache"] = exact_adaln_cache.stats()
    from sglang_h3.optimizations import attention_stats, int8_split_stats

    record["attention_calls_cumulative"] = attention_stats()
    record["int8_split_calls_cumulative"] = int8_split_stats()
    if os.environ.get("H3_SGLANG_SM80") == "1":
        from sglang_h3.optimizations import sparse_plan_stats
        from sglang_h3.sm80 import calls

        record["sparse_plan"] = sparse_plan_stats()
        record["sm80_calls_cumulative"] = dict(calls)
        record["sparse_keep"] = float(os.environ.get("H3_SGLANG_SPARSE_KEEP", "0"))
    if os.environ.get("H3_TRT_V2") == "1":
        from trtllm_h3.blocks import audit

        record["trtllm"] = audit(model_evaluations)
    path = os.environ.get("H3_SGLANG_AUDIT")
    if path:
        with Path(path).open("a") as target:
            target.write(json.dumps(record) + "\n")
    print(
        f"H3_SGLANG_DENOISING_DONE sampler={mode} actual_dit_calls={model_evaluations}", flush=True
    )
