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

"""Run a persistent SM80 Ref2VA worker using a benchmark manifest or JSON request(s)."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from trtllm_h3.engine import engine
from trtllm_h3.utils import GPUMonitor, atomic_json, inspect_video

PRESETS = {
    "v2_light8": dict(
        steps=8,
        keep=0.25,
        first=2,
        last=1,
        fused_fc2=True,
        packed=True,
        auto_gemm=True,
        banded=True,
        park_adaln=True,
        tile_batch=2,
        visual_tiles=True,
        distilled=True,
        video_shift=6.0,
    ),
    "v2_lightfull8": dict(
        steps=8,
        fused_fc2=True,
        packed=True,
        auto_gemm=True,
        banded=True,
        park_adaln=True,
        tile_batch=2,
        distilled=True,
        video_shift=6.0,
    ),
    "v2_light4": dict(
        steps=4,
        keep=0.22,
        fused_fc2=True,
        packed=True,
        auto_gemm=True,
        banded=True,
        park_adaln=True,
        tile_batch=2,
        visual_tiles=True,
        distilled=True,
        video_shift=6.0,
    ),
    "v2_tile16": dict(
        steps=16,
        keep=0.25,
        first=2,
        last=1,
        fused_fc2=True,
        packed=True,
        auto_gemm=True,
        banded=True,
        park_adaln=True,
        tile_batch=2,
        visual_tiles=True,
    ),
    "v2_tile12": dict(
        steps=12,
        keep=0.22,
        first=2,
        last=1,
        fused_fc2=True,
        packed=True,
        auto_gemm=True,
        banded=True,
        park_adaln=True,
        tile_batch=2,
        visual_tiles=True,
    ),
    "v2_band20": dict(
        steps=20,
        keep=0.40,
        first=4,
        last=3,
        fused_fc2=True,
        packed=True,
        auto_gemm=True,
        banded=True,
    ),
    "v2_band16": dict(
        steps=16,
        keep=0.40,
        first=4,
        last=3,
        fused_fc2=True,
        packed=True,
        auto_gemm=True,
        banded=True,
        park_adaln=True,
        tile_batch=2,
    ),
    "v2_band4": dict(
        steps=4,
        keep=0.25,
        fused_fc2=True,
        packed=True,
        park_adaln=True,
        tile_batch=2,
        preview_grid=True,
        auto_gemm=True,
        banded=True,
    ),
    "v2_exact20": dict(
        steps=20, keep=0.40, first=4, last=3, fused_fc2=True, packed=True, auto_gemm=True
    ),
    "v2_peak4": dict(
        steps=4,
        keep=0.25,
        fused_fc2=True,
        packed=True,
        park_adaln=True,
        tile_batch=2,
        preview_grid=True,
        auto_gemm=True,
    ),
    "v2_guard14": dict(
        steps=14,
        keep=0.35,
        first=4,
        last=3,
        fused_fc2=True,
        packed=True,
        park_adaln=True,
        tile_batch=2,
    ),
    "v2_quick4": dict(
        steps=4, keep=0.40, fused_fc2=True, packed=True, park_adaln=True, tile_batch=2
    ),
    "v2_kernel20": dict(steps=20, keep=0.40, first=4, last=3, fused_fc2=True, packed=True),
    "v2_curve20": dict(
        steps=20,
        keep=0.25,
        first=3,
        last=2,
        ramp=[0.40, 0.33, 0.30],
        fused_fc2=True,
        packed=True,
        park_adaln=True,
        tile_batch=2,
    ),
    "v2_max4": dict(
        steps=4,
        keep=0.25,
        fused_fc2=True,
        packed=True,
        park_adaln=True,
        tile_batch=2,
        preview_grid=True,
    ),
    "v2_full20": dict(steps=20),
    "v2_hybrid20": dict(steps=20, keep=0.40, first=4, last=3),
    "v2_full12": dict(steps=12, fused_fc2=True, park_adaln=True, tile_batch=2),
    "v2_full8": dict(steps=8),
    "v2_hybrid8": dict(steps=8, keep=0.30, first=2, last=1),
    "v2_preview6": dict(steps=6, keep=0.25, first=1, last=1),
    "v2_sprint4": dict(
        steps=4, keep=0.25, first=1, last=1, fused_fc2=True, park_adaln=True, tile_batch=2
    ),
}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jobs(args):
    if args.manifest:
        data = read(args.manifest)
        for i in args.indices:
            c = data["cases"][i]
            if c["input_status"] != "READY" or c["variant"] != "ref2va" or c["source_index"] != i:
                raise ValueError(f"Unavailable Ref2VA case {i}")
            if hashlib.sha256(c["prompt"].encode()).hexdigest() != c["prompt_sha256"]:
                raise ValueError(f"Prompt changed for case {i}")
            yield c, [Path(r["path"]) for r in c["references"]]
    else:
        requests = read(args.request)
        if isinstance(requests, dict):
            requests = [requests]
        for i, r in enumerate(requests):
            if (
                not isinstance(r.get("images"), list)
                or not isinstance(r.get("prompt"), str)
                or not r["prompt"].strip()
            ):
                raise ValueError("Expected an ordered image list and nonempty prompt")
            images = [(args.request.parent / p).resolve(strict=True) for p in r["images"]]
            if not 1 <= len(images) <= 9 or r.get("duration_seconds", 5) != 5:
                raise ValueError("Expected 1–9 ordered reference images and 5 seconds")
            name = r.get("name", f"video_{i:04d}")
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
                raise ValueError(f"Invalid video name {name}")
            yield (
                dict(
                    case_id=name,
                    source_index=i,
                    prompt=r["prompt"],
                    seed=r["seed"],
                    ordered_image_sha256=[sha(p) for p in images],
                    prompt_sha256=hashlib.sha256(r["prompt"].encode()).hexdigest(),
                ),
                images,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path)
    src.add_argument("--request", type=Path)
    parser.add_argument("--indices", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--profile", choices=PRESETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = PRESETS[args.profile]
    out = args.output.resolve() / "runs" / args.profile
    videos = out / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    audit = videos / "denoising.jsonl"
    inputs = list(jobs(args))
    if not inputs or len({c["case_id"] for c, _ in inputs}) != len(inputs):
        raise ValueError("Expected one or more distinct request names")
    pending = []
    for case, imgs in inputs:
        name = case["case_id"]
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
            or type(case["seed"]) is not int
            or not 0 <= case["seed"] < 2**32
            or not 1 <= len(imgs) <= 9
        ):
            raise ValueError(f"Invalid name, seed or image count for {name}")
        if [sha(p) for p in imgs] != case["ordered_image_sha256"]:
            raise ValueError(f"Image changed for {name}")
        dest = videos / f"{name}.mp4"
        record = out / "records" / f"{name}.json"
        if record.exists():
            old = read(record)
            if (
                old.get("status") == "OK"
                and old["contract"] == config
                and sha(dest) == old["artifact"]["sha256"]
                and old["profile"] == args.profile
                and all(
                    case[k] == old[k]
                    for k in ("case_id", "seed", "prompt_sha256", "ordered_image_sha256")
                )
            ):
                print("REUSE", name)
                continue
            raise ValueError(f"Existing run differs: {record}")
        if dest.exists():
            raise FileExistsError(dest)
        pending.append((case, imgs, record, dest))
    if not pending:
        return
    start = time.monotonic()
    prev = {}
    example = Path(__file__).resolve().parents[1]
    phase = dict(
        profile=args.profile,
        started_at_unix=time.time(),
        config=config,
        implementation={
            str(p.relative_to(example)): sha(p)
            for p in sorted(
                [
                    *example.glob("trtllm_h3/**/*.py"),
                    *example.glob("sglang_h3/*.py"),
                    *example.glob("sglang_h3/kernels/*.cu"),
                ]
            )
        },
    )
    phase_path = out / "phases" / f"{time.time_ns()}.json"
    with GPUMonitor() as gpu, engine(videos, **config) as host:
        phase["setup_seconds"] = time.monotonic() - start
        if config.get("distilled"):
            phase["adapter"] = host.adapter_info
        phase["completed"] = []
        atomic_json(phase_path, phase)
        for case, imgs, record, dest in pending:
            name = case["case_id"]
            begin = time.monotonic()
            stamp = time.time()
            print("START", args.profile, name, flush=True)
            if [sha(p) for p in imgs] != case["ordered_image_sha256"]:
                raise ValueError("Image changed")
            offset = audit.stat().st_size if audit.exists() else 0
            result = host.generate(case["prompt"], imgs, seed=case["seed"], name=name)
            seconds = time.monotonic() - begin
            with audit.open("rb") as stream:
                stream.seek(offset)
                stats = json.loads(stream.read())
            calls = stats["sm80_calls_cumulative"]
            delta = {k: v - prev.get(k, 0) for k, v in calls.items()}
            prev = calls
            counts = stats["trtllm"]["counts"]
            band_hits = (
                50 * config["steps"]
                if (config.get("banded") and stats["trtllm"]["bounds"][-1] in (26688, 26752))
                else 0
            )
            sampler = "euler" if config.get("distilled") else "res_multistep"
            if (
                stats["actual_dit_calls"] != config["steps"]
                or stats["sampler"] != sampler
                or any(delta.get(k, 0) != band_hits for k in ("band_21504", "band_28672"))
                or stats["sigma_points"] != config["steps"] + 1
                or any(
                    delta.get(k) != 50 * config["steps"]
                    for k in ("convrot_7168_5376", "convrot_14336_5376")
                )
                or (
                    config.get("auto_gemm")
                    and any(v for k, v in delta.items() if k.startswith("cutlass0_"))
                )
                or delta.get("packed_qkv", 0) != 50 * config["steps"] * config.get("packed", False)
                or delta.get("swiglu_int8", 0)
                != 50 * config["steps"] * config.get("fused_fc2", False)
                or bool(stats["trtllm"].get("parked_adaln")) != config.get("park_adaln", False)
                or counts.get("sage_sparse", 0) != delta.get("sparse_sage", 0)
                or delta.get("compensated_sage", 0)
                != counts.get("sage_sparse", 0) * config.get("visual_tiles", False)
                or Path(result.output_file_path).resolve() != dest
            ):
                raise RuntimeError(f"Unexpected backend execution {delta} {counts}")
            media = inspect_video(dest)
            if tuple(media[k] for k in ("width", "height", "video_frames", "fps")) != (
                768,
                768,
                124,
                24,
            ):
                raise ValueError(media)
            data = {
                k: case[k]
                for k in (
                    "case_id",
                    "seed",
                    "prompt_sha256",
                    "ordered_image_sha256",
                    "source_index",
                )
            }
            if host.adapter_info:
                data["adapter"] = host.adapter_info
            data.update(
                profile=args.profile,
                status="OK",
                contract=config,
                variant="ref2va",
                actual_dit_calls=config["steps"],
                media=media,
                telemetry=stats,
                artifact=dict(path=str(dest), sha256=sha(dest), bytes=dest.stat().st_size),
                generation_e2e_seconds=seconds,
                kernel_calls=delta,
                started_at_unix=stamp,
                gpu_peak_mib=max(
                    (s["memory_mib"] for s in gpu.samples if s["t"] >= stamp), default=0
                ),
                elapsed_seconds=time.monotonic() - begin,
                completed_at_unix=time.time(),
            )
            atomic_json(record, data)
            phase["completed"].append(name)
            phase["finished_at_unix"] = time.time()
            atomic_json(phase_path, phase)
            print("DONE", args.profile, name, f"{data['elapsed_seconds']:.2f}s", counts, flush=True)
    atomic_json(phase_path.with_suffix(".gpu.json"), gpu.samples)


if __name__ == "__main__":
    main()
