<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-->

# MiniMax-H3 Ref2VA on one A100

This opt-in example runs the 50 joint audio/video blocks using the TensorRT-LLM
VisualGen Modeling V2 MiniMax-H3 implementation. It loads grouped-QKV ConvRot
INT8 checkpoints in a single SGLang Diffusion worker. SGLang supplies the
conditioning encoders, two token-refiner blocks, audio and video schedules,
and decoders. The [V2 adapter](trtllm_h3/blocks.py) provides the fused QK
normalization and RoPE, AdaLN, gated residuals and an SM80 SageAttention path.
It does not change the standard VisualGen API, serving configs or defaults.

The example targets Linux x86-64, a single A100 80 GB (SM80), CUDA toolkit
13 with nvcc, a compatible NVIDIA driver, Git, curl, Python with pip, and
Conda for GCC and FFmpeg. Use the published wheel matching this checkout.
Run the commands below **from the example directory** so that an unbuilt
source package at the repository root cannot shadow the installed wheel.

## Prepare the runtime

Review the [MiniMax-H3 model notes](../models/minimax_h3.py) and the checkpoint
license and obtain the required approvals before downloading or using weights.
Supply a local copy of the [INT8 ConvRot checkpoint](https://huggingface.co/Gluttony10/MiniMax-H3-INT8-CONVROT/tree/98759402b412b7d0ba9b636dbc6f14ddf1913957)
with this layout. The model files are not included.

```text
MiniMax-H3/
    Ref2VA/                # partition configs, tokenizer and model_index.json
    MiniMax-H3-Ref2VA-int8_convrot.safetensors
    qwen3-vl-32b-int8_convrot.safetensors
    MiniMax-H3-video_vae.safetensors
    MiniMax-H3-audio_vae.safetensors
```

```bash
cd examples/visual_gen/minimax_h3_a100
export H3_MODEL_DIR=/absolute/path/to/MiniMax-H3
export H3_SGLANG_RUNTIME="$HOME/.local/share/minimax-h3/sglang-runtime"
export H3_TRT_RUNTIME="$HOME/.local/share/minimax-h3/trtllm-runtime"
bash trtllm_h3/setup.sh
```

Use separate writable runtime directories. The setup script pins and patches
an isolated SGLang v0.5.23 checkout, verifies checkpoint and wheel hashes,
installs a Python 3.12 environment, builds SageAttention and obtains the
Comfy Kitchen headers used by the projection kernels. A preconfigured
SGLang runtime with a validated `models.json` can be reused by leaving
`H3_MODEL_DIR` unset. The setup script protects unrelated SGLang source edits.
The A100 kernels compile on first use. Keep each process on a single GPU.

## Generate a video

Save a local request as `job.json`. Image paths are relative to that file.
Supply one to nine ordered reference images. An array of jobs reuses the
resident worker. Use distinct names and a fresh output directory for timing.

```json
{
  "name": "ceramic_mug",
  "images": ["front.jpg", "side.jpg", "handle.jpg", "top.jpg"],
  "prompt": "A blue ceramic mug on an oak desk. The camera slowly circles the mug. Soft room tone.",
  "duration_seconds": 5,
  "seed": 42
}
```

```bash
bash trtllm_h3/python.sh -m trtllm_h3.run \
    --request job.json --profile v2_tile12 --output output/demo
```

Look under `output/demo/runs/v2_tile12/` for the MP4 with AAC audio, per-job
JSON records and worker setup timings. This path targets 768 × 768, 124 frames
at 24 fps. The runner checks both streams and kernel dispatch counts.

| Profile | Steps | Full attention steps, one-based | Sparse block budget | Sampler |
|---|---:|---|---:|---|
| `v2_full20` | 20 | All | — | res_multistep |
| `v2_band16` | 16 | 1–4, 14–16 | 40% | res_multistep |
| `v2_tile16` | 16 | 1–2, 16 | 25% | res_multistep |
| `v2_tile12` | 12 | 1–2, 12 | 22% | res_multistep |
| `v2_lightfull8` | 8 | All | — | Euler |
| `v2_light8` | 8 | 1–2, 8 | 25% | Euler |
| `v2_light4` | 4 | None | 22% | Euler |

For `v2_light*`, first install the optional [LightX2V Ref2VA adapters](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e)
with `bash trtllm_h3/python.sh -m trtllm_h3.distill`. The [low-rank branch](trtllm_h3/light.py)
keeps BF16 residuals separate from the INT8 weights. The CUDA
[SwiGLU and ConvRot kernel](sglang_h3/kernels/convrot_sm80.cu) also returns
unrotated BF16 activations for the FC2 residual. The distilled profiles use
video/audio shifts of 6 and 3. Other profiles use 12 and 3.

The [tiled attention implementation](trtllm_h3/compensated.py) groups the
37 × 24 × 24 target grid into 2 × 8 × 8 tiles after RoPE. It ranks visual
blocks per head using 32-row subgroups. Text, audio, mixed blocks and local
neighbors are protected. Omitted keys and values contribute via block means
combined with the retained softmax using log-sum-exp. The budget applies to
eligible blocks only. The sparse approximation, schedules and adapters can
all change product detail, captions, motion and audio. Check output over
multiple frames and seeds before choosing a profile.

## Validate and profile

```bash
bash trtllm_h3/python.sh -m unittest discover -s trtllm_h3/tests -v
bash trtllm_h3/python.sh -m trtllm_h3.tune_swiglu output/swiglu.json
```

With Nsight Systems and the Nsight Compute occupancy model installed, use a
separate run for profiling. The capture script warms the worker before the
measured request. The analyzer uses CUDA launch correlations and NVTX ranges.
Its occupancy calculation is theoretical.

```bash
mkdir -p output
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --wait=all \
    --output output/trace bash trtllm_h3/python.sh -m trtllm_h3.nsight.capture \
    --request job.json --profile v2_tile12 --output output/trace
nsys export --type sqlite --output output/trace.sqlite output/trace.nsys-rep
bash trtllm_h3/python.sh -m trtllm_h3.nsight.analyze output/trace.sqlite \
    --out output/operations
```
