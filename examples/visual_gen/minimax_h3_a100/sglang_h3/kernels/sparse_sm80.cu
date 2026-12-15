// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Indexed K/V traversal is added to the pinned SageAttention source by sparse_sm80.py.
extern "C" int h3_sparse(int8_t* q, int8_t* k, half* v, nv_bfloat16* out, float* qs, float* ks, int const* ids,
    bool const* eligible,
#ifdef H3_RETURN_LSE
    float* lse,
#endif
    int n, int keep, float scale, cudaStream_t stream)
{
#ifdef H3_RETURN_LSE
    constexpr bool kReturnLse = true;
#else
    constexpr bool kReturnLse = false;
    float* lse = nullptr;
#endif
    constexpr int kWidth = 56 * 128;
    int const batch = n * kWidth;
    auto kernel = qk_int_sv_f16_attn_kernel<128, 64, 32, 64, 128, DataType::kInt8, QuantGranularity::kPerThread,
        QuantGranularity::kPerThread, float, false, nv_bfloat16, ComputeUnit::kTensorCore, MaskMode::kNone, kReturnLse,
        false>;
    kernel<<<dim3((n + 127) / 128, 56), dim3(32, 4), 40960, stream>>>(q, k, v, out, lse, qs, ks, nullptr, n, n, 1,
        batch, kWidth, 128, batch, kWidth, 128, batch, kWidth, 128, batch, kWidth, 128, scale, ids, eligible, keep);
    return cudaGetLastError();
}
