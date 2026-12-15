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

"""Persistent native SGLang Diffusion worker for the pinned H3 checkpoints."""

import json
import os
from pathlib import Path


def sm80_options(
    sm80,
    sparse_keep,
    *,
    turbo,
    attention,
    int8_split,
    compile=False,
    graphs=False,
    variant="ref2va",
):
    if sm80 and (int8_split or compile or graphs):
        raise ValueError("SM80 kernels require eager execution without --int8-split")
    supported = (variant == "fl2va" and turbo) or (variant == "ref2va" and not turbo)
    if sparse_keep and not (
        sm80 and supported and attention == "sage_attn" and 0 < sparse_keep <= 1
    ):
        raise ValueError(
            "--sparse-keep requires --sm80, FL2VA Turbo or Ref2VA, sage_attn and a fraction in (0, 1]"
        )
    return {"H3_SGLANG_SM80": "1" if sm80 else "0", "H3_SGLANG_SPARSE_KEEP": str(sparse_keep)}


def verify_sm80(record, sparse_keep):
    calls = record.get("sm80_calls_cumulative", {})
    expected = ["convrot_7168_5376", "convrot_14336_5376"]
    if sparse_keep:
        expected.append("sparse_sage")
    if record.get("sparse_keep") != sparse_keep or not all(calls.get(k) for k in expected):
        raise RuntimeError(
            f"Missing requested SM80 kernels: {calls}. Check GPU and run apply_patches.py"
        )


def generator_options(
    runtime,
    output,
    *,
    variant="ref2va",
    attention="torch_sdpa",
    tile_batch=1,
    compile=False,
    graphs=False,
    turbo=False,
):
    from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import MiniMaxH3PipelineConfig

    runtime = Path(runtime).resolve()
    output = Path(output).resolve()
    model = json.loads((runtime / "models.json").read_text())
    if variant != "ref2va" or turbo:
        raise ValueError(f"Unsupported H3 variant: {variant}")
    if variant not in model["files"]:
        raise ValueError(f"Missing prepared {variant} weights")
    if model.get("checkpoint_qkv_layout") != "grouped":
        raise ValueError(
            "Run prepare_models.py to validate the pinned grouped-QKV checkpoint contract"
        )
    pipeline = MiniMaxH3PipelineConfig()
    pipeline.dit_config.arch_config.checkpoint_qkv_layout = model["checkpoint_qkv_layout"]
    pipeline.vae_config.decoder_tile_batch = tile_batch
    pipeline.vae_config.window_batch = 1
    weights = model["files"]
    options = dict(
        model_path=model["model_path"],
        model_variant=variant,
        pipeline_config=pipeline,
        num_gpus=1,
        tp_size=1,
        sp_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        use_fsdp_inference=False,
        performance_mode="speed",
        dit_cpu_offload=False,
        text_encoder_cpu_offload=False,
        vae_cpu_offload=False,
        image_encoder_cpu_offload=False,
        layerwise_offload_components=[],
        enable_torch_compile=compile,
        enable_breakable_cuda_graph=graphs,
        warmup_mode="off",
        minimax_h3_adaln_online=False,
        attention_backend=attention,
        component_attention_backends={"text_encoder": "torch_sdpa", "transformer": attention},
        output_path=str(output),
        component_weights_paths={
            "transformer": weights[variant]["path"],
            "text_encoder": weights["text_encoder"]["path"],
            "video_vae": weights["video_vae"]["path"],
            "audio_vae": weights["audio_vae"]["path"],
        },
    )
    return options


class SGLangH3Engine:
    """Own one worker; reuse it across jobs. Construct under a main guard."""

    def __init__(
        self,
        runtime,
        output,
        *,
        variant="ref2va",
        attention="torch_sdpa",
        quality="exact",
        tile_batch=1,
        sampler="res_multistep",
        steps=20,
        adaln_cache=True,
        int8_split=False,
        turbo=False,
        reference_resize_mode="match",
        sm80=False,
        sparse_keep=0.0,
        video_shift=12.0,
    ):
        from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator

        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.variant = variant
        self.quality = quality
        self.sampler = sampler
        self.steps = steps
        if reference_resize_mode not in ("match", "max", "diffusers"):
            raise ValueError("Unknown reference image resizing policy")
        self.reference_resize_mode = reference_resize_mode
        self.video_shift = float(video_shift)
        if not 0 < self.video_shift < float("inf"):
            raise ValueError("Expected a finite positive flow shift")
        if turbo and (sampler != "euler" or steps not in (4, 6, 8)):
            raise ValueError("Turbo requires Euler and 4, 6 or 8 steps")
        os.environ.update(
            sm80_options(
                sm80,
                sparse_keep,
                turbo=turbo,
                attention=attention,
                int8_split=int8_split,
                variant=variant,
            )
        )
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
            H3_SGLANG_SAMPLER=sampler,
            H3_SGLANG_ADALN_CACHE="1" if adaln_cache else "0",
            H3_SGLANG_COMPILE="0",
            H3_SGLANG_INT8_SPLIT="1" if int8_split else "0",
            H3_SGLANG_AUDIT=str(self.output / "denoising.jsonl"),
        )
        options = generator_options(
            runtime,
            self.output,
            variant=variant,
            attention=attention,
            tile_batch=tile_batch,
            turbo=turbo,
        )
        self.generator = DiffGenerator.from_pretrained(**options)

    def generate(self, prompt, images, *, seed=10000, name="video", duration=5):
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not images or (self.variant == "fl2va" and len(images) != 1):
            raise ValueError("FL2VA requires one image; Ref2VA requires one or more images")
        if Path(name).name != name:
            raise ValueError("name must be a filename stem")
        if (self.output / f"{name}.mp4").exists():
            raise FileExistsError(name)
        conditions = []
        for image in images:
            path = Path(image).expanduser().resolve(strict=True)
            condition = {
                "type": "image",
                "uri": str(path),
                "role": "keyframe" if self.variant == "fl2va" else "reference",
            }
            if self.variant == "fl2va":
                condition["frame_index"] = 0
            conditions.append(condition)
        sampling = {
            "prompt": prompt,
            "seed": seed,
            "task": self.variant,
            "conditions": conditions,
            "target": {"short_edge": 768, "aspect_ratio": "1:1", "duration_seconds": duration},
            "num_inference_steps": self.steps,
            "flow_shift": self.video_shift,
            "audio_flow_shift": 3.0,
            "quality": self.quality,
            "output_path": str(self.output),
            "output_file_name": name,
            "save_output": True,
        }
        if self.variant == "ref2va":
            sampling["reference_resize_mode"] = self.reference_resize_mode
        result = self.generator.generate(sampling_params_kwargs=sampling)
        if isinstance(result, list):
            if len(result) != 1:
                raise RuntimeError("Expected one generated video")
            result = result[0]
        if result is None or not result.output_file_path:
            raise RuntimeError("SGLang returned no MP4")
        return result

    def close(self):
        if self.generator is not None:
            self.generator.shutdown()
            self.generator = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
