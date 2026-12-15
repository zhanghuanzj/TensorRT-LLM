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

"""Warm one resident worker, then submit a real Ref2VA request for profiling."""

import argparse
import os
import time
from pathlib import Path

from trtllm_h3.engine import engine
from trtllm_h3.run import PRESETS, jobs, sha
from trtllm_h3.utils import atomic_json, inspect_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PRESETS, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--warm-index", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    args.manifest = None
    cases = list(jobs(args))
    case, images = cases[args.index]
    warm, warm_images = cases[args.warm_index if args.warm_index is not None else args.index]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = PRESETS[args.profile]
    os.environ["H3_NSIGHT_NVTX"] = "1"
    trace = dict(
        profile=args.profile,
        config=config,
        case_id=case["case_id"],
        warm_case_id=warm["case_id"],
        seed=case["seed"],
        image_sha256=case["ordered_image_sha256"],
        prompt_sha256=case["prompt_sha256"],
        runs=[],
    )
    from torch.cuda import nvtx

    with engine(out, **config) as host:
        for index in range(args.repeats + 1):
            label = "warmup" if not index else f"measure{index}"
            job, refs = (case, images) if index else (warm, warm_images)
            with nvtx.range("request/" + label):
                start = time.perf_counter()
                result = host.generate(job["prompt"], refs, seed=job["seed"], name=label)
                wall = time.perf_counter() - start
            path = Path(result.output_file_path)
            import json

            stats = json.loads((out / "denoising.jsonl").read_text().splitlines()[-1])
            record = dict(
                label=label,
                wall_s=wall,
                media=inspect_video(path),
                sha256=sha(path),
                telemetry=stats,
            )
            trace["runs"].append(record)
            atomic_json(out / "capture.json", trace)
            print(label, round(wall, 3), stats["trtllm"]["counts"], flush=True)


if __name__ == "__main__":
    main()
