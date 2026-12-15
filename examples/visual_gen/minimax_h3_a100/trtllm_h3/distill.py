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

"""Prepare verified Ref2VA distillation adapters. Optionally measure INT8 merge loss."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
import urllib.request
from pathlib import Path

BASE = "f7ed6f021b0840721669a0bbac773c4be473621f8e4895df93469312ec06be8a"
REV = "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e"
ADAPTERS = {
    4: ("v1.0", "e470d3043fb3b8b4f8f77be39e3498071d18f09fd8658150eeb5bc6bb9a32d43"),
    8: ("v1.1", "46c64fc94509489f18dd1f545172e30c8df7d4cc50a30e96744409b4288c937d"),
}
SCALE = 8 / 128


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rotate_left(a):
    # Only rotate rank-128 rows. B @ (A @ H) == (B @ A) @ H.
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight

    return rotate_int8_convrot_weight(a, 256)


def group_qkv(parts):
    import torch

    q, k, v = parts
    if not q.shape == k.shape == v.shape or q.size(0) != 56 * 128:
        raise ValueError("Expected 56 H3 attention heads")
    return torch.stack([p.view(56, 128, -1) for p in parts], dim=1).flatten(0, 2)


def parameters(directory, steps):
    version, sha = ADAPTERS[steps]
    name = f"minimax_h3_ref2v_turbo_{steps}step_{version}_768p_bf16.safetensors"
    target = directory / f"ref2va-{steps}-{version}-int8_convrot.safetensors"
    return name, sha, target


def get_weights(steps):
    directory = Path(os.environ["H3_TRT_RUNTIME"]) / "ref2va-lightx"
    _, sha, path = parameters(directory, steps)
    info = json.loads(path.with_suffix(".json").read_text())
    if (
        info["base"] != BASE
        or info["adapter"] != sha
        or info["revision"] != REV
        or info["steps"] != steps
        or info["bytes"] != path.stat().st_size
        or info["mtime_ns"] != path.stat().st_mtime_ns
        or info["projections"] != 208
    ):
        raise RuntimeError("Unexpected distilled checkpoint. Recheck with distill.py.")
    return path, info


def merge(path, adapter, steps, expected):
    import torch
    from safetensors import safe_open

    with path.open("rb") as f:
        offset = 8 + struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(offset - 8))
    raw = torch.from_file(str(path), shared=True, size=path.stat().st_size, dtype=torch.uint8)

    def tensor(k):
        d = header[k]
        start, end = d["data_offsets"]
        dtype = {"I8": torch.int8, "BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}[
            d["dtype"]
        ]
        return raw[offset + start : offset + end].view(dtype).view(d["shape"])

    used = set()
    count = 0
    errors = []
    with safe_open(adapter, framework="pt", device="cpu") as lora:
        if float(lora.metadata()["alpha"]) != 8 or len(lora.keys()) != 624:
            raise ValueError("Unexpected LightX2V metadata")

        def matrix(name, quant):
            def read(key):
                if key in used:
                    raise ValueError(key)
                used.add(key)
                return lora.get_tensor(key).float()

            a = read(name + ".lora_A.default.weight")
            b = read(name + ".lora_B.default.weight")
            if a.shape[0] != 128 or b.shape[1] != 128:
                raise ValueError("Expected LoRA rank 128")
            return b @ (rotate_left(a) if quant else a)

        def update(name, delta):
            nonlocal count
            w = tensor(name + ".weight")
            if w.shape != delta.shape or not torch.isfinite(delta.abs().amax()):
                raise ValueError(f"Bad LoRA projection {name}")
            if w.dtype == torch.int8:
                quant = json.loads(bytes(tensor(name + ".comfy_quant")).decode())
                if not quant["convrot"] or quant["convrot_groupsize"] != 256:
                    raise ValueError(quant)
                scales = tensor(name + ".weight_scale")
                if scales.shape != (len(w), 1):
                    raise ValueError("Expected per-output scales")
                # Compute each new row in FP32, then round exactly once to INT8.
                for i in range(0, len(w), 2048):
                    block = w[i : i + 2048]
                    s = scales[i : i + 2048]
                    value = block.float().mul_(s).add_(delta[i : i + 2048], alpha=SCALE)
                    s.copy_(value.abs().amax(1, keepdim=True).clamp_min_(1e-10).div_(127))
                    block.copy_(value.div(s).round_().clamp_(-127, 127))
                    if i == 0:
                        errors.append(float((block.float() * s - value).norm() / value.norm()))
            elif w.dtype == torch.bfloat16:
                w.copy_(w.float().add_(delta, alpha=SCALE))
            else:
                raise ValueError(w.dtype)
            count += 1

        for quant, num, origin, dest in [
            (False, 2, "token_refiner.refiner_blocks", "token_refiner.blocks"),
            (True, 50, "transformer_blocks", "blocks"),
        ]:
            for index in range(num):
                source = f"{origin}.{index}."
                target = f"{dest}.{index}."
                update(
                    target + "attn.qkv_proj",
                    group_qkv([matrix(source + "attn.to_" + k, quant) for k in "qkv"]),
                )
                update(target + "attn.out_proj", matrix(source + "attn.to_out.0", quant))
                # Diffusers stores [value, gate]. Comfy Kitchen stores [gate, value].
                update(
                    target + "mlp.fc1",
                    torch.cat(matrix(source + "ff.net.0.proj", quant).chunk(2)[::-1]),
                )
                update(target + "mlp.fc2", matrix(source + "ff.net.2", quant))
                if index % 5 == 0:
                    print(steps, dest, index, "/", num, flush=True)
        if used != set(lora.keys()) or count != 208 or not 0 < max(errors) < 0.1:
            raise RuntimeError("Incomplete adapter conversion")
    return dict(
        base=BASE,
        steps=steps,
        adapter=expected,
        revision=REV,
        projections=count,
        lora_tensors=len(used),
        scale=SCALE,
        max_first_chunk_relative_l2=max(errors),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ablate-merge",
        action="store_true",
        help="Also build a separate 34 GB experimental checkpoint per step count.",
    )
    p.add_argument("--steps", nargs="+", type=int, choices=ADAPTERS, default=[8, 4])
    a = p.parse_args()
    directory = Path(os.environ["H3_TRT_RUNTIME"]) / "ref2va-lightx"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = json.loads((Path(os.environ["H3_SG_SOURCE"]) / "models.json").read_text())
    base = Path(manifest["files"]["ref2va"]["path"])
    if digest(base) != BASE or manifest["checkpoint_qkv_layout"] != "grouped":
        raise ValueError("Unrecognized checkpoint")
    for n in a.steps:
        name, sha, target = parameters(directory, n)
        if a.ablate_merge and target.exists():
            path, info = get_weights(n)
            if digest(path) != info["sha256"]:
                raise ValueError(path)
            continue
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            adapter = directory / name
            if not adapter.exists():
                url = f"https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/{REV}/{name}"
                part = Path(tmp) / name
                with urllib.request.urlopen(url, timeout=240) as r, part.open("xb") as out:
                    shutil.copyfileobj(r, out, 8 * 1024**2)
                if digest(part) != sha:
                    raise ValueError("Bad download")
                part.replace(adapter)
            if digest(adapter) != sha:
                raise ValueError("Adapter digest changed")
            if not a.ablate_merge:
                print(adapter, sha, flush=True)
                continue
            file = Path(tmp) / target.name
            shutil.copyfile(base, file)
            info = merge(file, adapter, n, sha)
            info.update(
                bytes=file.stat().st_size, mtime_ns=file.stat().st_mtime_ns, sha256=digest(file)
            )
            meta = file.with_suffix(".json")
            meta.write_text(json.dumps(info, indent=2) + "\n")
            file.replace(target)
            meta.replace(target.with_suffix(".json"))
            print(target, info, flush=True)


if __name__ == "__main__":
    main()
