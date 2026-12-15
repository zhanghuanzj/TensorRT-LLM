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

from trtllm_h3.nsight.analyze import merged, seconds, tag_launches


class TestNsight(unittest.TestCase):
    def test_overlapping_streams(self):
        intervals = [(20, 40), (5, 18), (4, 8), (15, 16), (18, 19), (90, 90)]
        self.assertEqual(merged(intervals), [(4, 19), (20, 40)])
        self.assertEqual(seconds(intervals), 35e-9)

    def test_asynchronous_enqueue(self):
        tid = 0xAABB00000A
        ranges = {
            tid: [
                (1, 20, "stage/d"),
                (2, 15, "block/full/01/00"),
                (3, 11, "op/qk_rope"),
                (4, 7, "op/qkv"),
                (9, 10, "cache/adaln_key"),
            ]
        }
        tags = tag_launches(ranges, {tid: [(19, 4), (6, 1), (9, 2), (15, 3), (20, 5)]})
        self.assertEqual(tags[0xAABB000000, 1]["op"], "qkv")
        self.assertEqual(tags[0xAABB000000, 2]["op"], "qk_rope")
        self.assertEqual(tags[0xAABB000000, 2]["cache"], "adaln_key")
        self.assertEqual(tags[0xAABB000000, 3], {"stage": "d"})
        self.assertNotIn((0xAABB000000, 5), tags)
