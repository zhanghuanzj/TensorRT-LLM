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
from trtllm_h3.counters.bands import project
from trtllm_h3.run import PRESETS


class TestBands(unittest.TestCase):
    def test_profiles(self):
        for steps, old in ((20, "v2_exact20"), (4, "v2_peak4")):
            self.assertEqual(PRESETS[f"v2_band{steps}"], dict(PRESETS[old], banded=True))

    def test_reject(self):
        tiny = torch.zeros(1, 1)
        self.assertIsNone(project(tiny, tiny, tiny, None, 256))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0), "Requires A100"
    )
    @torch.inference_mode()
    def test_projection(self):
        import comfy_kitchen  # noqa: F401 - register the reference INT8 operator
        from sglang_h3.sm80 import calls

        torch.manual_seed(1214)
        with torch.cuda.stream(torch.cuda.Stream()):
            rows = torch.randn((26752, 5376), dtype=torch.bfloat16, device="cuda")
            rows[:7].zero_()
            for n in (21504, 28672):
                w = torch.randint(-127, 128, (n, 5376), dtype=torch.int8, device="cuda")
                ws = torch.rand(n, 1, device="cuda") * 0.005
                for m in (26688, 26752):
                    x = rows[:m]
                    ref = torch.ops.comfy_kitchen.int8_linear(x, w, ws, None, 2, True, 256)
                    count = calls[f"band_{n}"]
                    self.assertTrue(torch.equal(project(x, w, ws, None, 256), ref))
                    self.assertEqual(calls[f"band_{n}"], count + 1)
                    self.assertIsNone(project(x, w, ws, ws, 256))
                    self.assertIsNone(project(x, w, ws, None, 128))
                    self.assertIsNone(project(x, w, ws.flatten(), None, 256))
                    self.assertIsNone(project(x[:-1], w, ws, None, 256))
                    self.assertIsNone(project(x, w, ws.bfloat16(), None, 256))
