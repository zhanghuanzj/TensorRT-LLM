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

"""Replay one real latent in a diagnostic worker. Never time this worker as an E2E run."""

import gc
import json
import time
from pathlib import Path

import torch


def install(path, *, spatial=False):
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import AutoencoderKL

    original = AutoencoderKL.decode_base

    def probe(self, z, *args, **kwargs):
        if z.ndim != 5 or z.shape[2] < 2:
            return original(self, z, *args, **kwargs)
        AutoencoderKL.decode_base = original
        caps = (self.decoder_tile_batch, self.window_batch)
        if caps != (2, 1) or self._batch_caps() != caps:
            raise RuntimeError("Probe requires the fast tiled decoder")
        size = self.decoder_tile_size
        records = []
        ref = None
        skip = set()
        try:
            pairs = [(2, 1), (1, 1), (4, 1), (2, 2), (1, 2), (4, 2)]
            if spatial:
                pairs = [(2, 1, t) for t in (size, 240, 304, 416)]
            else:
                pairs = [(a, b, size) for a, b in pairs]
            for i, group in enumerate([pairs[:1], pairs, pairs[::-1], pairs[2:] + pairs[:2]]):
                for tile, window, extent in group:
                    if (tile, window, extent) in skip:
                        continue
                    self.decoder_tile_batch, self.window_batch = tile, window
                    self.decoder_tile_size = extent
                    starts, lengths, overlaps = self.split_tiles(z.size(-1) * self.vae_ratio, True)
                    row = dict(
                        size=extent,
                        starts=starts,
                        overlap=overlaps,
                        trial=i,
                        tiles=tile,
                        windows=window,
                        latent=list(z.shape),
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    try:
                        out = original(
                            self, z, *args, **{k: v for k, v in kwargs.items() if k != "on_frames"}
                        )
                        torch.cuda.synchronize()
                        row.update(
                            seconds=time.perf_counter() - start,
                            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                        )
                        if ref is None:
                            ref = out.clone()
                        diff = (out - ref).abs()
                        row.update(
                            mae=diff.mean(dtype=torch.float32).item(),
                            max=diff.max().item(),
                            equal=torch.equal(out, ref),
                        )
                        if spatial:
                            row["rel_l2"] = (diff.float().norm() / ref.float().norm()).item()
                            row["seam_mae"] = [
                                diff[..., j - 1 : j + 1].mean(dtype=torch.float32).item()
                                for j in starts[1:]
                            ]
                        del diff, out
                    except torch.cuda.OutOfMemoryError:
                        row.update(oom=True)
                        skip.add((tile, window, extent))
                    print("VAE_PROBE", row, flush=True)
                    records.append(row)
                    Path(path).write_text(json.dumps(records, indent=2))
        finally:
            self.decoder_tile_size = size
            self.decoder_tile_batch, self.window_batch = caps
        del ref
        return original(self, z, *args, **kwargs)

    AutoencoderKL.decode_base = probe
