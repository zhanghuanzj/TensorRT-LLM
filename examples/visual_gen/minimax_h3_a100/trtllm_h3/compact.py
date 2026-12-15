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

"""Release the large serialized AdaLN weights between cache misses."""

import torch
from torch import nn


class ParkedAdaLN:
    """Only used for an immutable single-GPU checkpoint in inference mode."""

    def __init__(self, cache):
        self.cache = cache
        self.layers = [module.linear for module, _ in cache.originals]
        self.restores = 0
        self.parks = 0
        self.released = 0
        if len(self.layers) != 51 or any(m.weight.dtype != torch.int8 for m in self.layers):
            raise ValueError("Expected 51 serialized INT8 AdaLN projections")
        for module in self.layers:
            module.register_forward_pre_hook(self.ensure_resident)

    def ensure_resident(self, layer, args):
        # Only reached on a real cache miss. A different schedule or condition
        # embedding must execute the exact original INT8 projection.
        if layer.weight.device != args[0].device:
            if layer.weight.is_cuda or not args[0].is_cuda:
                raise RuntimeError("Unexpected device migration")
            layer.weight = nn.Parameter(layer.weight.to(args[0].device), requires_grad=False)
            self.restores += 1

    def park(self, steps):
        entries = self.cache.entries.values()
        if len(entries) < steps or any(len(e["values"]) != 51 for e in entries):
            raise RuntimeError("AdaLN entries incomplete")
        if any(m.weight.is_cuda for m in self.layers):
            before = torch.cuda.memory_allocated()
            for m in self.layers:
                if m.weight.is_cuda:
                    m.weight = nn.Parameter(m.weight.detach().cpu(), requires_grad=False)
            self.released = before - torch.cuda.memory_allocated()
            self.parks += 1
            torch.cuda.empty_cache()
        return dict(
            parks=self.parks,
            restored_projections=self.restores,
            allocated_bytes_freed=self.released,
            allocated_after=torch.cuda.memory_allocated(),
        )
