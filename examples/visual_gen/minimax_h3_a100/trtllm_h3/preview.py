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

"""Preview-only 3x3 decoder grid for 768-pixel square H3 clips."""

from functools import wraps


def install():
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE

    original = MiniMaxH3VideoVAE.tiled_decode

    @wraps(original)
    def decode(self, z):
        if z.shape[-2:] != (48, 48) or self.vae_ratio != 16:
            return original(self, z)
        size = self.decoder_tile_size
        if size != 256 or self.decoder_tile_overlap_min != 64:
            raise RuntimeError("Unexpected MiniMax-H3 grid")
        # SGLang workers serialize requests. Never change reference encoding.
        self.decoder_tile_size = 304
        try:
            starts, _, overlaps = self.split_tiles(768, True)
            if starts != [0, 224, 464] or overlaps != [80, 64]:
                raise RuntimeError("Invalid preview tile coverage")
            if not getattr(self, "_h3_preview_logged", False):
                print("H3 preview decoder 304px tiles, stride 224/240px", flush=True)
                self._h3_preview_logged = True
            return original(self, z)
        finally:
            self.decoder_tile_size = size

    MiniMaxH3VideoVAE.tiled_decode = decode
