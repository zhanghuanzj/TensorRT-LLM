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
from sglang_h3.sparse_sm80 import VideoBlocks
from trtllm_h3.compensated import VisualPlan, tile_order
from trtllm_h3.packed_sm80 import PackedAttention


class TestVisualLayout(unittest.TestCase):
    def test_inverse_and_alignment(self):
        for n in (26663, 26686, 26742):
            target = torch.arange(n - 37 * 576, n)
            padded = (n + 63) // 64 * 64
            for depth in (1, 2, 4, 8):
                order = tile_order(target, n, padded, depth)
                self.assertTrue(torch.equal(order.sort().values, torch.arange(padded)))
                self.assertTrue(torch.equal(order[n:], torch.arange(n, padded)))
                if depth == 2:
                    start = (n - len(target)) // 128 * 128
                    rows = order[start : start + 128].view(2, 8, 8)
                    self.assertTrue(torch.equal(rows[1], rows[0] + 576))
                    self.assertTrue(torch.equal(rows[0, 1], rows[0, 0] + 24))
        with self.assertRaises(ValueError):
            tile_order(torch.arange(511), 511, 512, 2)

    def test_reservations(self):
        n = 26742
        target = torch.arange(5430, n)
        visual = torch.cat((torch.arange(2700, 5016), target))
        order = tile_order(target, n, 26752, 2)
        plan = VisualPlan(n, visual, "cpu", 0.22, order=order)
        mask = torch.zeros(len(order), dtype=torch.bool)
        mask[visual] = True
        pure = mask[order].view(-1, 128).all(1)
        self.assertTrue(torch.equal(plan.eligible, pure))
        required = ~mask[order].view(-1, 64).all(1)[1 : plan.nk - 1]
        self.assertTrue(plan.reserved[:, required].all())
        self.assertGreater(plan.keep, int(plan.reserved.sum(1).max()))


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0), "Requires A100"
)
class TestVisualAttention(unittest.TestCase):
    @torch.inference_mode()
    def test_lse_mask_and_tail(self):
        torch.manual_seed(36)
        n = 1031
        rows = torch.arange(128, 1024)
        q, k, v = torch.randn(1088, 3, 56, 128, device="cuda", dtype=torch.bfloat16).unbind(1)
        for t in (q, k, v):
            t[n:].fill_(float("nan"))
        op = PackedAttention(n, q.device)
        full = op(q, k, v, None)
        plan = VisualPlan(n, rows, q.device, 1.0)
        all_kept = op(q, k, v, plan)
        self.assertTrue(torch.equal(all_kept, full))
        partial = VisualPlan(n, rows, q.device, 0.62)
        out = op(q, k, v, partial)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out[:128], full[:128]))
        self.assertTrue(torch.equal(out[1024:], full[1024:]))
        self.assertEqual(out[n:].count_nonzero().item(), 0)
        ids = partial.select(q, k)
        mask = torch.zeros((56, partial.nq, partial.nk - 2), device="cuda", dtype=torch.bool)
        mask.scatter_(2, ids.long(), True)
        self.assertTrue(mask[:, partial.reserved].all())
        # With uniform logits, unscaled mean-value compensation must recover
        # the full weighted sum on every live row, including the partial tail.
        k[:n].zero_()
        reference = op(q, k, v, None)
        raw = op(q, k, v, VideoBlocks(n, rows, q.device, 0.62))
        for group in (16, 32, 64):
            plan = VisualPlan(n, rows, q.device, 0.62, router=0, group=group, bias=0.0)
            got = op(q, k, v, plan)
            self.assertLess(
                (got.float() - reference).norm(), (raw.float() - reference).norm() * 0.02
            )
