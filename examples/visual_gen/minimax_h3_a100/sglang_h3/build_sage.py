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

"""Build an optional pinned SM80 SageAttention in the isolated SGLang venv."""

import argparse
import io
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REVISION = "eed55afe8c3213a2e32a7d6aec150fd79d6e49f5"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, default=Path(__file__).parent / ".runtime")
    args = p.parse_args()
    runtime = args.runtime.resolve()
    source = runtime / "sage-source"
    if source.exists():
        if (source / ".source-revision").read_text().strip() != REVISION:
            raise RuntimeError("Existing Sage source revision protected")
    else:
        url = f"https://api.github.com/repos/THU-ML/SageAttention/tarball/{REVISION}"
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        source.mkdir()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                parts = Path(member.name).parts[1:]
                if parts:
                    member.name = str(Path(*parts))
                    archive.extract(member, source, filter="data")
        (source / ".source-revision").write_text(REVISION + "\n")
    env = os.environ | {
        "TORCH_CUDA_ARCH_LIST": "8.0",
        "MAX_JOBS": "4",
        "NVCC_THREADS": "2",
        "CXX_APPEND_FLAGS": "-std=c++20",
        "NVCC_APPEND_FLAGS": "-std=c++20",
        "UV_CACHE_DIR": str(runtime / "uv-cache"),
    }
    subprocess.run(
        [
            str(runtime / "bootstrap/bin/uv"),
            "pip",
            "install",
            "--python",
            sys.executable,
            "--no-deps",
            "--no-build-isolation",
            str(source),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
