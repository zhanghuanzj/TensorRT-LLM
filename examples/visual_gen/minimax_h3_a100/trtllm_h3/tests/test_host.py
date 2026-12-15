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

import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from trtllm_h3.engine import engine
from trtllm_h3.run import PRESETS, jobs


class TestHost(unittest.TestCase):
    def test_requests(self):
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            cfg = temp / "jobs.json"
            (temp / "one").write_bytes(b"1")
            (temp / "two").write_bytes(b"2")
            row = dict(images=["two", "one"], prompt="商品", seed=23)
            args = SimpleNamespace(request=cfg, manifest=None)
            for obj in ([row], row):
                cfg.write_text(json.dumps(obj))
                [(job, paths)] = list(jobs(args))
                self.assertEqual(
                    job["ordered_image_sha256"],
                    [hashlib.sha256(i).hexdigest() for i in (b"2", b"1")],
                )
                self.assertEqual(paths, [temp / "two", temp / "one"])
            for invalid in (
                dict(images=[]),
                dict(name="../one"),
                dict(duration_seconds=10),
                dict(images="one"),
                dict(prompt=""),
            ):
                cfg.write_text(json.dumps(row | invalid))
                with self.assertRaises(ValueError):
                    list(jobs(args))

    def test_tampered_prompt(self):
        with TemporaryDirectory() as temp:
            cfg = Path(temp) / "manifest.json"
            cfg.write_text(
                json.dumps(
                    dict(
                        cases=[
                            dict(
                                input_status="READY",
                                variant="ref2va",
                                source_index=0,
                                prompt="changed",
                                prompt_sha256="0" * 64,
                            )
                        ]
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "Prompt changed"):
                list(jobs(SimpleNamespace(manifest=cfg, indices=[0])))

    def test_config(self):
        for params in [
            dict(steps=1),
            dict(steps=4, first=1),
            dict(steps=6, keep=1.2),
            dict(steps=4, keep=0.5, first=2, last=2),
            dict(steps=4, tile_batch=7),
        ]:
            with self.assertRaises(ValueError), engine(Path("."), **params):
                self.fail("invalid configuration accepted")
        with (
            patch.dict(os.environ, {"H3_SG_SOURCE": "/tmp", "H3_TRT_V2": "saved"}),
            patch("trtllm_h3.light.get_adapter", return_value={}),
            patch("trtllm_h3.engine.SGLangH3Engine") as mock,
        ):
            for config in PRESETS.values():
                with engine(Path("/tmp"), **config):
                    self.assertEqual(os.getenv("H3_TRT_V2"), "1")
                    self.assertEqual(int(os.getenv("H3_TRT_STEPS")), config["steps"])
                    self.assertTrue(mock.call_args.kwargs["sm80"])
                    self.assertEqual(
                        mock.call_args.kwargs["sampler"],
                        "euler" if config.get("distilled") else "res_multistep",
                    )
                self.assertEqual(os.getenv("H3_TRT_V2"), "saved")


if __name__ == "__main__":
    unittest.main()
