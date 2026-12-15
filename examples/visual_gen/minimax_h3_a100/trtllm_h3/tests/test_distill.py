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

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from trtllm_h3.distill import get_weights, group_qkv, parameters, rotate_left


class TestMerge(unittest.TestCase):
    def test_runtime_residual(self):
        from collections import Counter

        from trtllm_h3.light import LowRank

        for parts in (1, 3):
            a = [torch.randn(128, 64) * 0.1 for _ in range(parts)]
            b = [torch.randn(7168, 128) * 0.1 for _ in range(parts)]
            x = torch.randn(7, 64)
            base = torch.randn(7, parts * 7168)
            expected = (
                base
                + torch.cat([x @ left.T @ right.T for left, right in zip(a, b, strict=True)], dim=1)
                / 16
            )
            counts = Counter()
            self.assertIs(LowRank(a, b, counts, "qkv")(x, base), base)
            torch.testing.assert_close(expected, base)
            self.assertEqual(counts["qkv"], 1)

    def test_grouped_checkpoint(self):
        tensors = [torch.randn(56 * 128, 2) for _ in range(3)]
        packed = group_qkv(tensors)
        for part, expected in enumerate(tensors):
            self.assertTrue(
                torch.equal(packed.view(56, 3, 128, 2)[:, part].reshape(-1, 2), expected)
            )
        with self.assertRaises(ValueError):
            group_qkv([x[:-1] for x in tensors])

    def test_basis_change(self):
        torch.manual_seed(37)
        a, b, x = torch.randn(32, 512), torch.randn(72, 32), torch.randn(8, 512)
        reference = x @ (b @ a).T
        candidate = rotate_left(x) @ (b @ rotate_left(a)).T
        torch.testing.assert_close(candidate, reference, rtol=1e-4, atol=1e-3)

    def test_missing_and_separate_weights(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"H3_TRT_RUNTIME": tmp}):
            paths = [parameters(Path(tmp), n)[2] for n in (4, 8)]
            self.assertNotEqual(*paths)
            self.assertRaises(FileNotFoundError, get_weights, 8)
