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

import torch
from trtllm_h3.schedule import budgets


def baseline(q, k, v, n):
    from sageattention.triton.quant_per_thread import per_thread_int8

    a, b = q[None, :n], k[None, :n]
    return *per_thread_int8(a, b, b.mean(1, keepdim=True), tensor_layout="NHD"), v[None, :n].to(
        torch.float16, memory_format=torch.contiguous_format
    )


class TestSchedule(unittest.TestCase):
    def test_protect_and_ramp(self):
        self.assertEqual(budgets(8, 0.26, 2, 1, [0.4, 0.33]), [0, 0, 0.4, 0.33, 0.26, 0.33, 0.4, 0])
        self.assertEqual(budgets(4, 0.25), [0.25] * 4)
        self.assertEqual(budgets(5), [0] * 5)
        for args in [
            (6, 0.25, 1, 2, [0.4, 0.3]),
            (4, 0.3, 0, 0, [0.2]),
            (5, 0, 0, 0, [1]),
            (5, 0.2, 0, 0, [float("nan")]),
            (5, 0.2, 1.5, 1),
        ]:
            with self.assertRaises(ValueError):
                budgets(*args)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0), "Requires A100"
)
class TestPacked(unittest.TestCase):
    @torch.inference_mode()
    def test_tail_and_interleaving(self):
        from sageattention import sageattn
        from trtllm_h3.packed_sm80 import PackedAttention, prepare
        from trtllm_h3.sparse_sm80 import VideoBlocks

        torch.manual_seed(312)
        for n in (1024, 1025, 1071, 1087, 1150):
            rows = ((n + 63) // 64) * 64
            q, k, v = torch.randn(rows, 3, 56, 128, dtype=torch.bfloat16, device="cuda").unbind(1)
            k.add_(2)
            q[::8].zero_()
            for t in (q, k, v):
                t[n:].fill_(float("nan"))
            for a, b in zip(prepare(q, k, v, n), baseline(q, k, v, n), strict=True):
                self.assertTrue(torch.equal(a, b))
            op = PackedAttention(n, q.device)
            full = sageattn(q[None, :n], k[None, :n], v[None, :n], tensor_layout="NHD")[0]
            actual = op(q, k, v, None)
            self.assertTrue(torch.equal(actual[:n], full))
            self.assertFalse(actual[n:].count_nonzero().item())
            plan = VideoBlocks(n, torch.arange(128, 1024), q.device, 0.55)
            self.assertTrue(torch.equal(op(q, k, v, plan), plan.attend(q, k, v, 128**-0.5)))
            with self.assertRaises(ValueError):
                op(q[:20], k, v, plan)
