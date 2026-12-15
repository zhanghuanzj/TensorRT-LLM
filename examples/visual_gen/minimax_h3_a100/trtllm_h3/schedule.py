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

"""Build per-step budgets. Zero means that all query blocks traverse every key."""


def budgets(steps, keep=0.0, first=0, last=0, ramp=()):
    if (
        not all(type(i) is int for i in (steps, first, last))
        or not 2 <= steps <= 50
        or first < 0
        or last < 0
        or not 0 <= keep <= 1
        or first + last >= steps
        or not keep
        and (first or last or ramp)
        or not isinstance(ramp, (list, tuple))
        or any(not keep <= r <= 1 for r in ramp)
        or 2 * len(ramp) > steps - first - last
    ):
        raise ValueError("Invalid H3 sparse schedule")
    core = steps - first - last - 2 * len(ramp)
    return [0.0] * first + list(ramp) + [keep] * core + list(reversed(ramp)) + [0.0] * last
