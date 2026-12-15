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
