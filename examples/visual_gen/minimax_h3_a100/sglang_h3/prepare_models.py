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

"""Create a local SGLang layout referencing the existing, pinned INT8 files."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

CONTRACT = {
    "model_repo": "Gluttony10/MiniMax-H3-INT8-CONVROT",
    "model_revision": "98759402b412b7d0ba9b636dbc6f14ddf1913957",
    "qkv_layout": "grouped",
    "files": {
        "ref2va": {
            "bytes": 33982530325,
            "header_sha256": "5625d6a32cfc7eb15fbd9c2b1507cd978f58b0c0480f9efc5efa42b0a39b6c10",
            "sha256": "f7ed6f021b0840721669a0bbac773c4be473621f8e4895df93469312ec06be8a",
        },
        "text_encoder": {
            "bytes": 27141373256,
            "header_sha256": "ae34e35fc7d58967489287019dbdb0ddb06dd7fcf53500752c7c57cbe16c20fe",
            "sha256": "e9d0a5cc9df09c99882bf0fffd82a71d16e9247338cc3990f7d332a969c53203",
        },
        "video_vae": {
            "bytes": 5207806120,
            "header_sha256": "e62d6a3c82c082da2134bd5b664acd4e0f08b37009a77c369aaede3ff76a6f11",
            "sha256": "aa4a9ffb89cced1fa9f2a8e0dbd72853f8c01e2f08be9c4a0915fc9d1ecabbfa",
        },
        "audio_vae": {
            "bytes": 605429308,
            "header_sha256": "c1a7c0a5c9f1905ba1f1659df4180f94ccf8ba614a07f526edb31bef2b37f3e2",
            "sha256": "37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2",
        },
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path(__file__).parent / ".runtime")
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    contract = CONTRACT
    source = args.model_dir.resolve()
    if not (source / "Ref2VA/model_index.json").is_file():
        parser.error("Expected Ref2VA/model_index.json under --model-dir")
    destination = args.runtime.resolve() / "models/MiniMax-H3"
    destination.mkdir(parents=True, exist_ok=True)
    for partition in ("Ref2VA",):
        configs = source / partition
        if not configs.is_dir():
            continue
        target = destination / partition
        if target.is_symlink():
            if target.resolve() != configs:
                raise RuntimeError(f"Existing layout points elsewhere: {target}")
        elif target.exists():
            raise RuntimeError(f"Existing directory protected: {target}")
        else:
            target.symlink_to(configs, target_is_directory=True)
    # Root-level discovery; the selected partition supplies its own model_index.
    root_index = destination / "model_index.json"
    expected = (source / "Ref2VA/model_index.json").read_bytes()
    if root_index.exists() and root_index.read_bytes() != expected:
        raise RuntimeError(f"Existing model metadata protected: {root_index}")
    root_index.write_bytes(expected)
    files = {}
    names = {
        "ref2va": "MiniMax-H3-Ref2VA-int8_convrot.safetensors",
        "text_encoder": "qwen3-vl-32b-int8_convrot.safetensors",
        "video_vae": "MiniMax-H3-video_vae.safetensors",
        "audio_vae": "MiniMax-H3-audio_vae.safetensors",
    }
    for component, name in names.items():
        path = source / name
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length < min(path.stat().st_size, 100_000_000):
                raise RuntimeError(f"Invalid safetensors header length: {path}")
            header_bytes = stream.read(length)
        header = json.loads(header_bytes)
        payload_end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        if payload_end + 8 + length != path.stat().st_size:
            raise RuntimeError(f"Invalid tensor payload length: {path}")
        files[component] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "header_sha256": hashlib.sha256(header_bytes).hexdigest(),
            "metadata": header.get("__metadata__", {}),
            "sample_keys": list(header)[:6],
        }
        expected = contract["files"][component]
        for key in ("bytes", "header_sha256"):
            if files[component][key] != expected[key]:
                raise RuntimeError(f"Untested checkpoint contract ({key}): {path}")
        files[component]["expected_sha256"] = expected["sha256"]
        files[component]["verified_full_sha256"] = False
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected["sha256"]:
                raise RuntimeError(f"Full weight SHA256 mismatch: {path}")
            files[component].update(sha256=actual, verified_full_sha256=True)
    result = {
        "model_path": str(destination),
        "files": files,
        "checkpoint_qkv_layout": contract["qkv_layout"],
        "source_deployment": {k: contract[k] for k in ("model_repo", "model_revision")},
    }
    output = args.runtime.resolve() / "models.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(output)
    for name, data in files.items():
        print(name, f"{data['bytes'] / 1024**3:.2f} GiB", data["sample_keys"][:3])


if __name__ == "__main__":
    main()
