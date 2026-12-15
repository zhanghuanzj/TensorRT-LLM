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

"""Install the H3 sampler, audit and optional SM80 dispatch in the pinned clone."""

import argparse
import difflib
import subprocess
from pathlib import Path


def patch_linear(source, base):
    relative = Path(
        "python/sglang/multimodal_gen/runtime/layers/quantization/convrot_int8_comfy_kitchen.py"
    )
    path = source / relative
    original = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=source, text=True)
    anchor = "        def run(rows: torch.Tensor) -> torch.Tensor:"
    if original.count(anchor) != 1:
        raise RuntimeError("Upstream ConvRot patch anchor mismatch")
    modified = original.replace(
        anchor,
        """        # Only the two wide-input H3 projections win on A100.
        if (x.shape[1] in (7168, 14336) and layer.weight.shape[0] == 5376
                and os.environ.get("H3_SGLANG_SM80") == "1"):
            from sglang_h3.sm80 import try_linear

            fast = try_linear(x, layer.weight, layer.weight_scale, bias, self.group_size)
            if fast is not None:
                return fast.reshape(*orig_shape[:-1], fast.shape[-1])

"""
        + anchor,
    )
    if path.read_text() not in (original, modified):
        raise RuntimeError(f"Protecting unrelated source changes: {path}")
    path.write_text(modified)
    (base / "patches/convrot_sm80.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                modified.splitlines(True),
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
            )
        )
    )


def patch_refiner(source, base):
    relative = Path(
        "python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/stages/denoising.py"
    )
    path = source / relative
    original = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=source, text=True)
    anchor = "            _precompute_refined_prompt_embeds(\n"
    if original.count(anchor) != 1:
        raise RuntimeError("Missing H3 refiner hook")
    modified = original.replace(
        anchor,
        """            from os import getenv
            if getenv("H3_TRT_LIGHTX") and getenv("H3_TRT_V2") == "1":
                from trtllm_h3.light import install as install_lightx
                install_lightx(model, int(getenv("H3_TRT_LIGHTX")), device)
"""
        + anchor,
    )
    if path.read_text() not in (original, modified):
        raise RuntimeError(f"Protecting unrelated changes: {path}")
    path.write_text(modified)
    (base / "patches/refiner_lightx.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                modified.splitlines(True),
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
            )
        )
    )


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=base / ".runtime")
    args = parser.parse_args()
    base = args.runtime.resolve()
    source = base / "source"
    expected = "297e54fd105e974cdf401e5b4d20253a22c16f90"
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if actual != expected:
        raise RuntimeError(f"Unexpected SGLang source revision: {actual}")
    relative = Path(
        "python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py"
    )
    path = source / relative
    original = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=source, text=True)
    modified = original
    edits = [
        (
            "    for step in range(num_steps):\n",
            "    # h3-sglang-lab sampler/audit adapter; Euler remains the upstream default.\n"
            "    from sglang_h3.sampling import select_updates, audit_denoising\n"
            "    from sglang_h3.optimizations import install_optimizations\n"
            "    exact_adaln_cache = install_optimizations(model)\n"
            "    update_video, update_audio = select_updates(\n"
            "        _minimax_h3_update_target_rows_, sigmas_video, sigmas_audio, device)\n"
            "    actual_dit_calls = 0\n"
            "    for step in range(num_steps):\n",
        ),
        (
            "                # The model outputs are inference tensors.",
            "                actual_dit_calls += 1\n                # The model outputs are inference tensors.",
        ),
        (
            "                    _minimax_h3_update_target_rows_(\n                        video_target,",
            "                    update_video(\n                        video_target,",
        ),
        (
            "                _minimax_h3_update_target_rows_(\n                    audio_target,",
            "                update_audio(\n                    audio_target,",
        ),
        (
            "    return video_rows, audio_rows\n",
            "    audit_denoising(sigmas_video, sigmas_audio, actual_dit_calls,\n"
            "                    exact_adaln_cache=exact_adaln_cache)\n"
            "    return video_rows, audio_rows\n",
        ),
    ]
    for old, new in edits:
        if modified.count(old) != 1:
            raise RuntimeError(f"Upstream patch anchor mismatch: {old[:70]}")
        modified = modified.replace(old, new, 1)
    current = path.read_text()
    legacy = modified.replace("    from sglang_h3.optimizations import install_optimizations\n", "")
    legacy = legacy.replace("    exact_adaln_cache = install_optimizations(model)\n", "")
    legacy = legacy.replace(
        "    audit_denoising(sigmas_video, sigmas_audio, actual_dit_calls,\n"
        "                    exact_adaln_cache=exact_adaln_cache)\n",
        "    audit_denoising(sigmas_video, sigmas_audio, actual_dit_calls)\n",
    )
    previous = modified
    modified = previous.replace(
        "install_optimizations(model)", "install_optimizations(model, positive)"
    )
    if current not in (original, previous, modified, legacy):
        raise RuntimeError(f"Protecting unrelated source changes: {path}")
    (base / "patches").mkdir(exist_ok=True)
    patch_linear(source, base)
    patch_refiner(source, base)
    path.write_text(modified)
    patch = base / "patches/res_multistep.patch"
    patch.write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                modified.splitlines(True),
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
            )
        )
    )
    print(patch)


if __name__ == "__main__":
    main()
