<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-->

# MiniMax-H3 VisualGen V2 kernels for A100

[blocks.py](trtllm_h3/blocks.py) adapts 50 loaded INT8 ConvRot blocks to
TensorRT-LLM's **MiniMaxH3TransformerBlock** and **MiniMaxH3Attention**.
It reuses V2 fused QK normalization, RoPE and AdaLN. The adapter runs one
request at a time on a single SM80 device. The caller owns checkpoint loading,
conditioning, sampling and decoding.

## Test the kernels without a checkpoint

Use a TensorRT-LLM installation matching [the checkout](../../constraints.txt),
CUDA with nvcc, PyTorch and Triton. The tests use SageAttention for reference
outputs, Comfy Kitchen 0.2.43 for INT8 GEMMs and the CUTLASS headers in
flashinfer-python 0.7.3. Install these packages and point the compiler at
the matching [SageAttention](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5)
and [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen/tree/a08f42362f390a959470e601d461adadadddb29e)
source checkouts. Source hashes are checked before compilation.

```bash
cd examples/visual_gen/minimax_h3_a100
export SAGEATTENTION_SOURCE=/path/to/SageAttention
export COMFY_KITCHEN_SOURCE=/path/to/comfy-kitchen
python -m unittest discover -s trtllm_h3/tests -v
```

The [V2 dispatch test](trtllm_h3/tests/test_gpu.py) runs the upstream
attention layout conversion on synthetic interleaved QKV tensors.
[PackedAttention](trtllm_h3/packed_sm80.py) expects BF16 tensors shaped
`[padded_tokens, 56, 128]`. It returns zeros for rows beyond the live prefix.

## Bind the block adapter

Call `install` before each denoising loop and `audit` after the final step.
The following schedule runs full attention on steps 1, 2 and 12.

```python
from trtllm_h3.blocks import audit, install

install(model, branch, steps=12, keep=0.22, first=2, last=1, visual_tiles=True, banded=True)
# Run the caller's twelve denoising steps here.
stats = audit(12)
```

- `model.blocks` must expose the grouped QKV and output projections, QK
  norms, FC1/FC2, AdaLN projection and block norms used by
  [JointBlock](trtllm_h3/blocks.py). FC2 uses bias-free group-256 INT8
  weights and FP32 row scales. A local rank-128 BF16 adapter can be bound
  once with [light.install](trtllm_h3/light.py) before the first request.
- `branch.static_kwargs["packed_seq_params"]` supplies `max_seqlen_q` and
  `cu_seqlens_q_host=(0, live_tokens, branch.seq_len)`. The branch also
  supplies `x_buffer` on the target GPU, `img_pos_dev` for all visual rows
  and `img_target_seq_idx` for the contiguous target grid at the end.
- [Tiled attention](trtllm_h3/compensated.py) groups the 37 × 24 × 24
  target grid into 2 × 8 × 8 tiles after RoPE. The sparse approximation
  preserves conditioning and nearby keys, then uses block means to estimate
  omitted contributions. Set `keep=0` and omit `first` and `last` for dense
  attention. Optional `park_adaln=True` requires a complete 51-projection
  cache on `model._h3_exact_adaln_cache`.
