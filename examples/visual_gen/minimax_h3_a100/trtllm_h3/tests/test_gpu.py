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

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0),
    "Requires isolated A100 TensorRT-LLM environment",
)
class TestKernels(unittest.TestCase):
    @torch.inference_mode()
    def test_park_cache_miss(self):
        from trtllm_h3.compact import ParkedAdaLN

        class Dummy(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(
                    torch.ones(4096, device="cuda", dtype=torch.int8), requires_grad=False
                )

            def forward(self, arg):
                return self.weight + arg

        cache = SimpleNamespace(
            entries={i: dict(values=dict.fromkeys(range(51))) for i in (1, 2)},
            originals=[(SimpleNamespace(linear=Dummy()), None) for _ in range(51)],
        )
        parked = ParkedAdaLN(cache)
        with self.assertRaises(RuntimeError):
            parked.park(3)
        result = parked.park(2)
        self.assertGreater(result["allocated_bytes_freed"], 0)
        self.assertFalse(parked.layers[0].weight.is_cuda)
        actual = parked.layers[0](torch.ones(1, device="cuda", dtype=torch.int8))
        self.assertTrue(bool((actual == 2).all()))
        self.assertTrue(parked.layers[0].weight.is_cuda)
        self.assertEqual(parked.park(2)["restored_projections"], 1)

    @torch.inference_mode()
    def test_visualgen_v2_attention(self):
        from trtllm_h3 import blocks
        from trtllm_h3.packed_sm80 import PackedAttention

        # Run the actual V2 layout conversion and backend call without model weights.
        n, padded = 1031, 1088
        q, k, v = torch.randn(1, padded, 3, 7168, device="cuda", dtype=torch.bfloat16).unbind(2)
        kernel = PackedAttention(n, q.device)
        ctx = SimpleNamespace(
            bounds=(0, n, padded), packed=kernel, plan=None, sparse=False, counts=Counter()
        )
        layer = SimpleNamespace(
            local_num_attention_heads=56, head_dim=128, attn=blocks.PackedSage()
        )
        with patch.object(blocks, "_REQUEST", ctx):
            actual = blocks.MiniMaxH3Attention._attn_impl(layer, q, k, v, valid_seq_len=n)
        expected = kernel(*(x.view(padded, 56, 128) for x in (q, k, v)), plan=None)
        self.assertTrue(torch.equal(actual, expected.reshape(1, padded, 7168)))
        self.assertEqual(ctx.counts, Counter(sage_full=1, packed_qkv=1))
        self.assertFalse(actual[:, n:].count_nonzero().item())

    @torch.inference_mode()
    def test_dispatch(self):
        from trtllm_h3 import blocks

        ctx = SimpleNamespace(
            steps=6,
            protect_first=1,
            protect_last=1,
            plans={0.25: SimpleNamespace(stats={})},
            budgets=[0.0, 0.25, 0.25, 0.25, 0.25, 0.0],
            bounds=(0, 126, 128),
            keep=0.25,
            parked=None,
            light=None,
            counts=Counter(
                packed_qkv=300, v2_block=300, v2_qk_rope=300, sage_full=100, sage_sparse=200
            ),
        )
        with patch.object(blocks, "_REQUEST", ctx):
            self.assertEqual(blocks.audit(6)["keep"], 0.25)
            ctx.counts["sage_sparse"] -= 1
            with self.assertRaises(RuntimeError):
                blocks.audit(6)

    @torch.inference_mode()
    def test_residual_and_table(self):
        from trtllm_h3.blocks import packed_table, residual_

        torch.manual_seed(545)
        for width in (256, 5376):
            x = torch.randn(1, 269, width, device="cuda", dtype=torch.bfloat16)
            table = torch.randn(9, width * 6, device="cuda", dtype=torch.bfloat16)
            ff = torch.randn_like(x[0])
            ids = torch.arange(269, device="cuda", dtype=torch.int32) % 9
            chunks = table.chunk(6, -1)
            self.assertEqual(packed_table(chunks).data_ptr(), table.data_ptr())
            self.assertTrue(torch.equal(packed_table([c.clone() for c in chunks]), table))
            expected = (x.float() + ff.float() * chunks[-1][ids].float()).bfloat16()
            actual = residual_(x, ff, table, ids)
            self.assertTrue(torch.equal(expected, actual))
            with self.assertRaises(ValueError):
                residual_(x, ff, table, ids[:10])

    @torch.inference_mode()
    def test_swiglu(self):
        from trtllm_h3.sm80 import quantize
        from trtllm_h3.swiglu import quantize_swiglu

        torch.manual_seed(23)
        x = torch.randn(127, 28672, device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        gate, up = x.chunk(2, dim=-1)
        hidden = torch.nn.functional.silu(gate.float()).bfloat16() * up
        before = quantize(hidden)
        dual = quantize_swiglu(x, return_hidden=True)
        for a, b in zip((*before, hidden), dual, strict=True):
            self.assertTrue(torch.equal(a, b))
        after = quantize_swiglu(x)
        for a, b in zip(before, after):
            self.assertTrue(torch.equal(a, b))
        with self.assertRaises(ValueError):
            quantize_swiglu(x[:, 1:])


if __name__ == "__main__":
    unittest.main()
