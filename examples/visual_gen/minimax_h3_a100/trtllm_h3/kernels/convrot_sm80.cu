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

// One CTA per packed H3 token. Each half warp holds a complete 256-wide
// ConvRot group in registers. Only the final row maximum needs shared memory.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

using bf = __nv_bfloat16;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ void butterfly(float& a, float& b, float& c, float& d)
{
    float const plus = a + b, minus = a - b;
    float const x = ((plus + c) - d) * .5f;
    float const y = ((plus - c) + d) * .5f;
    float const z = ((minus + c) + d) * .5f;
    float const w = (((b - a) + c) + d) * .5f;
    a = x;
    b = y;
    c = z;
    d = w;
}

template <int S>
__device__ __forceinline__ float exchange(float v)
{
    // Gather in the same addition order as the serialized checkpoint's FHT.
    int base = threadIdx.x & (31 ^ (3 * S));
    float a = __shfl_sync(FULL, v, base);
    float b = __shfl_sync(FULL, v, base + S);
    float c = __shfl_sync(FULL, v, base + 2 * S);
    float d = __shfl_sync(FULL, v, base + 3 * S);
    int digit = (threadIdx.x / S) & 3;
    float ab = digit < 2 ? a + b : (digit == 2 ? a - b : b - a);
    return ((ab + (digit == 1 ? -c : c)) + (digit == 0 ? -d : d)) * .5f;
}

__device__ __forceinline__ float warp_max(float v)
{
#pragma unroll
    for (int i = 16; i; i /= 2)
        v = fmaxf(v, __shfl_xor_sync(FULL, v, i));
    return v;
}

template <int K, bool SwiGLU = false, bool SaveHidden = false>
__global__ void rotate_quantize(
    bf const* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ scales, bf* __restrict__ hidden = nullptr)
{
    constexpr int warps = (K + 511) / 512;
    __shared__ float partial[warps];
    int tid = threadIdx.x;
    int group = tid / 16;
    int col = group * 256 + (tid % 16) * 4;
    size_t start = size_t(blockIdx.x) * K + col;
    float v[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        uint2 packed = {0, 0};
        const size_t index = start + 64 * i + (SwiGLU ? size_t(blockIdx.x) * K : 0);
        if (col < K)
            packed = *reinterpret_cast<uint2 const*>(x + index);
        uint2 up = {0, 0};
        if constexpr (SwiGLU)
        {
            if (col < K)
                up = *reinterpret_cast<uint2 const*>(x + index + K);
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            float a = __bfloat162float(reinterpret_cast<bf*>(&packed)[j]);
            if constexpr (SwiGLU)
            {
                // Same two BF16 rounding boundaries as the host's activation.
                const bf gate = __float2bfloat16_rn(a / (1.f + expf(-a)));
                float const b = __bfloat162float(reinterpret_cast<bf*>(&up)[j]);
                const bf val = __float2bfloat16_rn(__bfloat162float(gate) * b);
                if constexpr (SaveHidden)
                    reinterpret_cast<bf*>(&packed)[j] = val;
                a = __bfloat162float(val);
            }
            v[i][j] = a;
        }
        if constexpr (SaveHidden)
        {
            // LoRA consumes the unrotated activation, before any INT8 loss.
            if (col < K)
                *reinterpret_cast<uint2*>(hidden + start + 64 * i) = packed;
        }
        butterfly(v[i][0], v[i][1], v[i][2], v[i][3]);
    }
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
    {
#pragma unroll
        for (int i = 0; i < 4; i++)
            v[i][j] = exchange<4>(exchange<1>(v[i][j]));
        butterfly(v[0][j], v[1][j], v[2][j], v[3][j]);
#pragma unroll
        for (int i = 0; i < 4; i++)
            peak = fmaxf(peak, fabsf(v[i][j]));
    }
    peak = warp_max(peak);
    if (tid % 32 == 0)
        partial[tid / 32] = peak;
    __syncthreads();
    int lane = tid % 32;
    float maxval = warp_max(lane < warps ? partial[lane] : 0.f);
    float scale = fmaxf(maxval * (1.f / 127.f), 1.e-30f);
    if (tid == 0)
        scales[blockIdx.x] = scale;
    if (col >= K)
        return;
    float divisor = __bfloat162float(__float2bfloat16_rn(scale));
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        char4 result;
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            float rounded = __bfloat162float(__float2bfloat16_rn(v[i][j]));
            float ratio = __bfloat162float(__float2bfloat16_rn(rounded / divisor));
            reinterpret_cast<int8_t*>(&result)[j] = max(-128, min(127, __float2int_rn(ratio)));
        }
        *reinterpret_cast<char4*>(q + start + 64 * i) = result;
    }
}

#if defined(H3_SWI_FC2)
extern "C" int h3_swi_dual(bf const* x, int8_t* q, float* scales, bf* hidden, int rows, cudaStream_t stream)
{
    rotate_quantize<14336, true, true><<<rows, 896, 0, stream>>>(x, q, scales, hidden);
    return cudaGetLastError();
}

extern "C" int h3_swi_quant(bf const* x, int8_t* q, float* scales, int rows, cudaStream_t stream)
{
    rotate_quantize<14336, true><<<rows, 896, 0, stream>>>(x, q, scales);
    return cudaGetLastError();
}
#else
extern "C" int h3_quant(bf const* x, int8_t* q, float* scales, int rows, int k, cudaStream_t stream)
{
    switch (k)
    {
    case 5376: rotate_quantize<5376><<<rows, 352, 0, stream>>>(x, q, scales); break;
    case 7168: rotate_quantize<7168><<<rows, 448, 0, stream>>>(x, q, scales); break;
    case 14336: rotate_quantize<14336><<<rows, 896, 0, stream>>>(x, q, scales); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
#endif
