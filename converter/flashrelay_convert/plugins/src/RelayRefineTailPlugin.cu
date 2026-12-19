#include "rd_plugin_common.h"
// Cycle-8 RelayRefine SM120 Vectorized 16-Byte (uint4) Tail & Reconstruction Plugin Suite:
//   1. RelayRefineTailIn_TRT        : body_up + side_up + full -> out(2,H,W,48) NHWC
//   2. RelayRefineTailOut_TRT       : raw_t + full + sp0 + sp1 -> t_act(1,H,W,32), in_conv_in(1,H,W,64) NHWC
//   3. RelayRefineTailOutSource_TRT : raw_t + full + sp0 + sp1 + G -> t_act(32), p_bar(16), src_b(128) NHWC
//   4. RelayRefinePackPhaseIn_TRT   : t_act + dv_pu + full + p_bar -> in_conv_in(64) = [t_act + scale*PS_2(dv_pu), full, p_bar]
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace relayrefine_tail {
__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}
__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n" :: "l"(ptr), "r"(v.x), "r"(v.y));
#else
    *reinterpret_cast<uint2*>(ptr) = v;
#endif
}
__device__ __forceinline__ uint4 ld_u4_cs(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<uint4 const*>(ptr));
#endif
}
__device__ __forceinline__ uint2 ld_u2_cs(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<uint2 const*>(ptr));
#endif
}

using namespace nvinfer1;

__device__ __forceinline__ float exact_gelu(float x) {
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f) return x;
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__global__ __launch_bounds__(128, 4)
void rr_tail_in_fp32_nhwc_kernel(
    float const* __restrict__ body_up, float const* __restrict__ side_up,
    __half const* __restrict__ full, float* __restrict__ out, int H, int W) {
    constexpr int NUM_WARPS = 4;
    __shared__ float sm0[NUM_WARPS][4][48];
    __shared__ float sm1[NUM_WARPS][4][48];

    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const H2 = H >> 1, W2 = W >> 1;
    int const tile = blockIdx.x * NUM_WARPS + warp;
    if (tile >= H2 * W2) return;
    int const iy = tile / W2, ix = tile - iy * W2;
    size_t const hw = static_cast<size_t>(H) * W;

    float4 const bu = __ldg(reinterpret_cast<float4 const*>(body_up + static_cast<size_t>(tile) * 128) + lane);
    sm0[warp][0][lane] = bu.x; sm0[warp][1][lane] = bu.y;
    sm0[warp][2][lane] = bu.z; sm0[warp][3][lane] = bu.w;

    float s00 = bu.x, s01 = bu.y, s10 = bu.z;
    if (iy > 0 && ix > 0) {
        float4 const q = __ldg(reinterpret_cast<float4 const*>(side_up + static_cast<size_t>((iy - 1) * W2 + (ix - 1)) * 128) + lane);
        s00 = q.w;
    }
    if (iy > 0) {
        float4 const q = __ldg(reinterpret_cast<float4 const*>(side_up + static_cast<size_t>((iy - 1) * W2 + ix) * 128) + lane);
        s01 = q.z;
    }
    if (ix > 0) {
        float4 const q = __ldg(reinterpret_cast<float4 const*>(side_up + static_cast<size_t>(iy * W2 + (ix - 1)) * 128) + lane);
        s10 = q.y;
    }
    float4 const q11 = __ldg(reinterpret_cast<float4 const*>(side_up + static_cast<size_t>(tile) * 128) + lane);
    sm1[warp][0][lane] = s00; sm1[warp][1][lane] = s01;
    sm1[warp][2][lane] = s10; sm1[warp][3][lane] = q11.x;

    int const y0 = iy << 1, x0 = ix << 1;
    if (lane < 8) {
        int const uv = lane >> 1, g = lane & 1;
        size_t const pix = static_cast<size_t>(y0 + (uv >> 1)) * W + (x0 + (uv & 1));
        uint4 const fv = __ldg(reinterpret_cast<uint4 const*>(full + pix * 16) + g);
        __half2 const* h2 = reinterpret_cast<__half2 const*>(&fv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 const f = __half22float2(h2[k]);
            int const c = 32 + g * 8 + k * 2;
            sm0[warp][uv][c + 0] = f.x; sm0[warp][uv][c + 1] = f.y;
            sm1[warp][uv][c + 0] = f.x; sm1[warp][uv][c + 1] = f.y;
        }
    }
    __syncwarp();
    #pragma unroll
    for (int idx = lane; idx < 48; idx += 32) {
        int const uv = idx / 12, g = idx - uv * 12;
        size_t const pix = static_cast<size_t>(y0 + (uv >> 1)) * W + (x0 + (uv & 1));
        *reinterpret_cast<float4*>(out + pix * 48 + g * 4) = *reinterpret_cast<float4 const*>(&sm0[warp][uv][g * 4]);
        *reinterpret_cast<float4*>(out + (hw + pix) * 48 + g * 4) = *reinterpret_cast<float4 const*>(&sm1[warp][uv][g * 4]);
    }
}

__global__ __launch_bounds__(256, 4)
void rr_tail_in_fp32_nchw_kernel(
    float const* __restrict__ body_up, float const* __restrict__ side_up,
    __half const* __restrict__ full, float* __restrict__ out, int H, int W) {
    int const pix = blockIdx.x * blockDim.x + threadIdx.x;
    int const hw = H * W;
    if (pix >= hw) return;
    int const y = pix / W, x = pix - y * W;
    int const iy = y >> 1, ix = x >> 1;
    int const dy = y & 1, dx = x & 1;
    int const uv = (dy << 1) | dx;
    int const H2 = H >> 1, W2 = W >> 1;
    size_t const h2w2 = static_cast<size_t>(H2) * W2;
    size_t const tile = static_cast<size_t>(iy) * W2 + ix;

    bool const has_s = (uv == 3) || (uv == 2 && ix > 0) || (uv == 1 && iy > 0) || (uv == 0 && iy > 0 && ix > 0);
    size_t const s_tile = has_s
        ? (static_cast<size_t>(iy - (1 - dy)) * W2 + (ix - (1 - dx)))
        : tile;
    int const s_uv = 3 - uv;

    size_t const hw_sz = static_cast<size_t>(hw);
    #pragma unroll 4
    for (int c = 0; c < 32; ++c) {
        float const bval = __ldg(body_up + static_cast<size_t>(c * 4 + uv) * h2w2 + tile);
        float const sval = has_s ? __ldg(side_up + static_cast<size_t>(c * 4 + s_uv) * h2w2 + s_tile) : bval;
        out[static_cast<size_t>(c) * hw_sz + pix] = bval;
        out[static_cast<size_t>(48 + c) * hw_sz + pix] = sval;
    }
    uint4 const f0 = __ldg(reinterpret_cast<uint4 const*>(full + static_cast<size_t>(pix) * 16) + 0);
    uint4 const f1 = __ldg(reinterpret_cast<uint4 const*>(full + static_cast<size_t>(pix) * 16) + 1);
    __half2 const* h0 = reinterpret_cast<__half2 const*>(&f0);
    __half2 const* h1 = reinterpret_cast<__half2 const*>(&f1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 const v0 = __half22float2(h0[k]);
        float2 const v1 = __half22float2(h1[k]);
        int const c0 = 32 + k * 2;
        int const c1 = 40 + k * 2;
        out[static_cast<size_t>(c0 + 0) * hw_sz + pix] = v0.x;
        out[static_cast<size_t>(c0 + 1) * hw_sz + pix] = v0.y;
        out[static_cast<size_t>(48 + c0 + 0) * hw_sz + pix] = v0.x;
        out[static_cast<size_t>(48 + c0 + 1) * hw_sz + pix] = v0.y;
        out[static_cast<size_t>(c1 + 0) * hw_sz + pix] = v1.x;
        out[static_cast<size_t>(c1 + 1) * hw_sz + pix] = v1.y;
        out[static_cast<size_t>(48 + c1 + 0) * hw_sz + pix] = v1.x;
        out[static_cast<size_t>(48 + c1 + 1) * hw_sz + pix] = v1.y;
    }
}

__global__ __launch_bounds__(256, 4)
void rr_tail_in_kernel(
    __half const* __restrict__ body_up, __half const* __restrict__ side_up,
    __half const* __restrict__ full, __half* __restrict__ out, int H, int W) {
    constexpr int NUM_WARPS = 8;
    __shared__ __half sm0[NUM_WARPS][4][48];
    __shared__ __half sm1[NUM_WARPS][4][48];

    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const H2 = H >> 1, W2 = W >> 1;
    int const tile = blockIdx.x * NUM_WARPS + warp;
    if (tile >= H2 * W2) return;
    int const iy = tile / W2, ix = tile - iy * W2, hw = H * W;

    uint2 const bu = __ldg(reinterpret_cast<uint2 const*>(body_up + tile * 128) + lane);
    __half const* bh = reinterpret_cast<__half const*>(&bu);
    sm0[warp][0][lane] = bh[0]; sm0[warp][1][lane] = bh[1];
    sm0[warp][2][lane] = bh[2]; sm0[warp][3][lane] = bh[3];

    __half s00 = bh[0], s01 = bh[1], s10 = bh[2];
    if (iy > 0 && ix > 0) {
        uint2 const q = __ldg(reinterpret_cast<uint2 const*>(side_up + ((iy - 1) * W2 + (ix - 1)) * 128) + lane);
        s00 = reinterpret_cast<__half const*>(&q)[3];
    }
    if (iy > 0) {
        uint2 const q = __ldg(reinterpret_cast<uint2 const*>(side_up + ((iy - 1) * W2 + ix) * 128) + lane);
        s01 = reinterpret_cast<__half const*>(&q)[2];
    }
    if (ix > 0) {
        uint2 const q = __ldg(reinterpret_cast<uint2 const*>(side_up + (iy * W2 + (ix - 1)) * 128) + lane);
        s10 = reinterpret_cast<__half const*>(&q)[1];
    }
    uint2 const q11 = __ldg(reinterpret_cast<uint2 const*>(side_up + tile * 128) + lane);
    sm1[warp][0][lane] = s00; sm1[warp][1][lane] = s01;
    sm1[warp][2][lane] = s10; sm1[warp][3][lane] = reinterpret_cast<__half const*>(&q11)[0];

    int const y0 = iy << 1, x0 = ix << 1;
    if (lane < 8) {
        int const uv = lane >> 1, g = lane & 1;
        int const pix = (y0 + (uv >> 1)) * W + (x0 + (uv & 1));
        uint4 const fv = __ldg(reinterpret_cast<uint4 const*>(full + pix * 16) + g);
        reinterpret_cast<uint4*>(&sm0[warp][uv][32])[g] = fv;
        reinterpret_cast<uint4*>(&sm1[warp][uv][32])[g] = fv;
    }
    __syncwarp();
    if (lane < 24) {
        int const uv = lane / 6, g = lane - uv * 6;
        int const pix = (y0 + (uv >> 1)) * W + (x0 + (uv & 1));
        st_u4_cs(reinterpret_cast<uint4*>(out + pix * 48) + g, reinterpret_cast<uint4 const*>(sm0[warp][uv])[g]);
        st_u4_cs(reinterpret_cast<uint4*>(out + (hw + pix) * 48) + g, reinterpret_cast<uint4 const*>(sm1[warp][uv])[g]);
    }
}

__global__ __launch_bounds__(256, 4)
void rr_tail_out_kernel(
    __half const* __restrict__ raw_t, __half const* __restrict__ full,
    __half const* __restrict__ sp0, __half const* __restrict__ sp1,
    __half* __restrict__ t_act, __half* __restrict__ in_conv_in, int H, int W) {
    constexpr int NUM_WARPS = 8;
    __shared__ __half sm_p[NUM_WARPS][4][16];

    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const H2 = H >> 1, W2 = W >> 1;
    int const tile = blockIdx.x * NUM_WARPS + warp;
    if (tile >= H2 * W2) return;
    int const iy = tile / W2, ix = tile - iy * W2, hw = H * W;

    if (lane < 16) {
        uint2 const p0q = __ldg(reinterpret_cast<uint2 const*>(sp0 + tile * 64) + lane);
        __half const* p0h = reinterpret_cast<__half const*>(&p0q);
        __half b0 = p0h[0], b1 = p0h[1], b2 = p0h[2];
        if (iy > 0 && ix > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + ((iy - 1) * W2 + (ix - 1)) * 64) + lane);
            b0 = __float2half_rn(0.5f * (__half2float(p0h[0]) + __half2float(reinterpret_cast<__half const*>(&q)[3])));
        }
        if (iy > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + ((iy - 1) * W2 + ix) * 64) + lane);
            b1 = __float2half_rn(0.5f * (__half2float(p0h[1]) + __half2float(reinterpret_cast<__half const*>(&q)[2])));
        }
        if (ix > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + (iy * W2 + (ix - 1)) * 64) + lane);
            b2 = __float2half_rn(0.5f * (__half2float(p0h[2]) + __half2float(reinterpret_cast<__half const*>(&q)[1])));
        }
        uint2 const q3 = __ldg(reinterpret_cast<uint2 const*>(sp1 + tile * 64) + lane);
        sm_p[warp][0][lane] = b0; sm_p[warp][1][lane] = b1; sm_p[warp][2][lane] = b2;
        sm_p[warp][3][lane] = __float2half_rn(0.5f * (__half2float(p0h[3]) + __half2float(reinterpret_cast<__half const*>(&q3)[0])));
    }
    __syncwarp();

    int const uv = lane >> 3, g = lane & 7;
    int const pix = ((iy << 1) + (uv >> 1)) * W + ((ix << 1) + (uv & 1));
    uint4 out_v;
    if (g < 4) {
        uint4 const r0 = __ldg(reinterpret_cast<uint4 const*>(raw_t + pix * 32) + g);
        uint4 const r1 = __ldg(reinterpret_cast<uint4 const*>(raw_t + (hw + pix) * 32) + g);
        __half2 const* h0 = reinterpret_cast<__half2 const*>(&r0);
        __half2 const* h1 = reinterpret_cast<__half2 const*>(&r1);
        __half2* ho = reinterpret_cast<__half2*>(&out_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 const a = __half22float2(h0[k]), b = __half22float2(h1[k]);
            ho[k] = __floats2half2_rn(0.5f * (exact_gelu(a.x) + exact_gelu(b.x)), 0.5f * (exact_gelu(a.y) + exact_gelu(b.y)));
        }
        st_u4_cs(reinterpret_cast<uint4*>(t_act + pix * 32) + g, out_v);
    } else if (g < 6) {
        out_v = __ldg(reinterpret_cast<uint4 const*>(full + pix * 16) + (g - 4));
    } else {
        out_v = reinterpret_cast<uint4 const*>(sm_p[warp][uv])[g - 6];
    }
    st_u4_cs(reinterpret_cast<uint4*>(in_conv_in + pix * 64) + g, out_v);
}

__device__ __forceinline__ float rr_tail_act(float x, float linear_blend) {
    float const gx = exact_gelu(x);
    return (linear_blend == 0.0f) ? gx : fmaf(1.0f - linear_blend, gx, linear_blend * x);
}

template <bool HAS_V3>
__global__ __launch_bounds__(256, 4)
void rr_tail_out_source_kernel(
    __half const* __restrict__ raw_t, __half const* __restrict__ full,
    __half const* __restrict__ sp0, __half const* __restrict__ sp1, __half const* __restrict__ G,
    float const* __restrict__ origin_bias,
    __half* __restrict__ t_act, __half* __restrict__ p_bar, __half* __restrict__ src_out, int H, int W,
    float tail_scale = 1.0f, float linear_blend = 0.0f) {
    constexpr int NUM_WARPS = 8;
    __shared__ __half sm_p[NUM_WARPS][4][16];
    __shared__ float sm_k[NUM_WARPS][4][32];
    __shared__ float sm_h[NUM_WARPS][128];

    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const H2 = H >> 1, W2 = W >> 1;
    int const tile = blockIdx.x * NUM_WARPS + warp;
    if (tile >= H2 * W2) return;
    int const iy = tile / W2, ix = tile - iy * W2, hw = H * W;

    if (lane < 16) {
        uint2 const p0q = __ldg(reinterpret_cast<uint2 const*>(sp0 + tile * 64) + lane);
        __half const* p0h = reinterpret_cast<__half const*>(&p0q);
        __half b0 = p0h[0], b1 = p0h[1], b2 = p0h[2];
        if (iy > 0 && ix > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + ((iy - 1) * W2 + (ix - 1)) * 64) + lane);
            b0 = __float2half_rn(0.5f * (__half2float(p0h[0]) + __half2float(reinterpret_cast<__half const*>(&q)[3])));
        }
        if (iy > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + ((iy - 1) * W2 + ix) * 64) + lane);
            b1 = __float2half_rn(0.5f * (__half2float(p0h[1]) + __half2float(reinterpret_cast<__half const*>(&q)[2])));
        }
        if (ix > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + (iy * W2 + (ix - 1)) * 64) + lane);
            b2 = __float2half_rn(0.5f * (__half2float(p0h[2]) + __half2float(reinterpret_cast<__half const*>(&q)[1])));
        }
        uint2 const q3 = __ldg(reinterpret_cast<uint2 const*>(sp1 + tile * 64) + lane);
        sm_p[warp][0][lane] = b0; sm_p[warp][1][lane] = b1; sm_p[warp][2][lane] = b2;
        sm_p[warp][3][lane] = __float2half_rn(0.5f * (__half2float(p0h[3]) + __half2float(reinterpret_cast<__half const*>(&q3)[0])));
    }
    __syncwarp();

    int const uv = lane >> 3, g = lane & 7;
    int const pix = ((iy << 1) + (uv >> 1)) * W + ((ix << 1) + (uv & 1));
    if (g < 4) {
        uint4 const r0 = __ldg(reinterpret_cast<uint4 const*>(raw_t + pix * 32) + g);
        uint4 const r1 = __ldg(reinterpret_cast<uint4 const*>(raw_t + (hw + pix) * 32) + g);
        __half2 const* h0 = reinterpret_cast<__half2 const*>(&r0);
        __half2 const* h1 = reinterpret_cast<__half2 const*>(&r1);
        uint4 out_v; __half2* ho = reinterpret_cast<__half2*>(&out_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 const a = __half22float2(h0[k]), b = __half22float2(h1[k]);
            __half2 hv;
            if constexpr (HAS_V3) {
                int const c0 = g * 8 + k * 2;
                float const b0x = origin_bias ? __ldg(origin_bias + c0) : 0.0f;
                float const b0y = origin_bias ? __ldg(origin_bias + c0 + 1) : 0.0f;
                float const b1x = origin_bias ? __ldg(origin_bias + 32 + c0) : 0.0f;
                float const b1y = origin_bias ? __ldg(origin_bias + 32 + c0 + 1) : 0.0f;
                hv = __floats2half2_rn(
                    0.5f * (rr_tail_act(fmaf(a.x, tail_scale, b0x), linear_blend) + rr_tail_act(fmaf(b.x, tail_scale, b1x), linear_blend)),
                    0.5f * (rr_tail_act(fmaf(a.y, tail_scale, b0y), linear_blend) + rr_tail_act(fmaf(b.y, tail_scale, b1y), linear_blend)));
            } else {
                hv = __floats2half2_rn(
                    0.5f * (exact_gelu(a.x * tail_scale) + exact_gelu(b.x * tail_scale)),
                    0.5f * (exact_gelu(a.y * tail_scale) + exact_gelu(b.y * tail_scale)));
            }
            ho[k] = hv;
            if (g < 2) {
                float2 const fv = __half22float2(hv);
                sm_k[warp][uv][g * 8 + k * 2 + 0] = fv.x;
                sm_k[warp][uv][g * 8 + k * 2 + 1] = fv.y;
            }
        }
        st_u4_cs(reinterpret_cast<uint4*>(t_act + pix * 32) + g, out_v);
    } else if (g == 4) {
        uint4 const fv = __ldg(reinterpret_cast<uint4 const*>(full + pix * 16));
        __half2 const* hf = reinterpret_cast<__half2 const*>(&fv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 const ff = __half22float2(hf[k]);
            sm_k[warp][uv][24 + k * 2 + 0] = ff.x;
            sm_k[warp][uv][24 + k * 2 + 1] = ff.y;
        }
    } else if (g >= 6) {
        uint4 const pv = reinterpret_cast<uint4 const*>(sm_p[warp][uv])[g - 6];
        st_u4_cs(reinterpret_cast<uint4*>(p_bar + pix * 16) + (g - 6), pv);
        if (g == 6) {
            __half2 const* hp = reinterpret_cast<__half2 const*>(&pv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 const fp = __half22float2(hp[k]);
                sm_k[warp][uv][16 + k * 2 + 0] = fp.x;
                sm_k[warp][uv][16 + k * 2 + 1] = fp.y;
            }
        }
    }
    __syncwarp();

    float const k00 = sm_k[warp][0][lane], k01 = sm_k[warp][1][lane], k10 = sm_k[warp][2][lane], k11 = sm_k[warp][3][lane];
    float const h0 = 0.5f * (k00 + k01 + k10 + k11), h1 = 0.5f * (k00 - k01 + k10 - k11);
    float const h2 = 0.5f * (k00 + k01 - k10 - k11), h3 = 0.5f * (k00 - k01 - k10 + k11);
    float hs = h0 + h1 + h2 + h3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hs += __shfl_xor_sync(0xffffffffu, hs, off);
    float const hmean = hs * (1.0f / 128.0f);
    float const d0 = h0 - hmean, d1 = h1 - hmean, d2 = h2 - hmean, d3 = h3 - hmean;
    float hsq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hsq += __shfl_xor_sync(0xffffffffu, hsq, off);
    float const hinv = rsqrtf(hsq * (1.0f / 128.0f) + 1e-5f);
    sm_h[warp][lane + 0] = d0 * hinv; sm_h[warp][lane + 32] = d1 * hinv;
    sm_h[warp][lane + 64] = d2 * hinv; sm_h[warp][lane + 96] = d3 * hinv;
    __syncwarp();

    uint2 const gq = __ldg(reinterpret_cast<uint2 const*>(G + tile * 128) + lane);
    float2 const ga = __half22float2(*reinterpret_cast<__half2 const*>(&gq.x));
    float2 const gb = __half22float2(*reinterpret_cast<__half2 const*>(&gq.y));
    float gs = ga.x + ga.y + gb.x + gb.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gs += __shfl_xor_sync(0xffffffffu, gs, off);
    float const gmean = gs * (1.0f / 128.0f);
    float const ev[4] = {ga.x - gmean, ga.y - gmean, gb.x - gmean, gb.y - gmean};
    float gsq = ev[0]*ev[0] + ev[1]*ev[1] + ev[2]*ev[2] + ev[3]*ev[3];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gsq += __shfl_xor_sync(0xffffffffu, gsq, off);
    float const ginv = rsqrtf(gsq * (1.0f / 128.0f) + 1e-5f);
    constexpr float C_G = 0.9354143466934853f, C_H = 0.3535533905932738f;
    float out4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int const c = lane * 4 + k, pidx = (73 * c + 19) & 127;
        float const psgn = (__popc(c & 85) & 1) ? -1.0f : 1.0f;
        out4[k] = C_G * (ev[k] * ginv) + C_H * (sm_h[warp][pidx] * psgn);
    }
    __half2 const lo = __floats2half2_rn(out4[0], out4[1]), hi = __floats2half2_rn(out4[2], out4[3]);
    st_u2_cs(reinterpret_cast<uint2*>(src_out + tile * 128) + lane, make_uint2(*reinterpret_cast<unsigned const*>(&lo), *reinterpret_cast<unsigned const*>(&hi)));
}

template <bool RAW_NHWC, bool HAS_V3>
__global__ __launch_bounds__(256, 4)
void rr_tail_out_source_fp32_kernel(
    float const* __restrict__ raw_t, __half const* __restrict__ full,
    __half const* __restrict__ sp0, __half const* __restrict__ sp1, __half const* __restrict__ G,
    float const* __restrict__ origin_bias,
    __half* __restrict__ t_act, __half* __restrict__ p_bar, __half* __restrict__ src_out, int H, int W,
    float tail_scale = 1.0f, float linear_blend = 0.0f) {
    constexpr int NUM_WARPS = 8;
    __shared__ __half sm_p[NUM_WARPS][4][16];
    __shared__ float sm_k[NUM_WARPS][4][32];
    __shared__ float sm_h[NUM_WARPS][128];

    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const H2 = H >> 1, W2 = W >> 1;
    int const tile = blockIdx.x * NUM_WARPS + warp;
    if (tile >= H2 * W2) return;
    int const iy = tile / W2, ix = tile - iy * W2, hw = H * W;
    size_t const hw_sz = static_cast<size_t>(hw);

    if (lane < 16) {
        uint2 const p0q = __ldg(reinterpret_cast<uint2 const*>(sp0 + tile * 64) + lane);
        __half const* p0h = reinterpret_cast<__half const*>(&p0q);
        __half b0 = p0h[0], b1 = p0h[1], b2 = p0h[2];
        if (iy > 0 && ix > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + ((iy - 1) * W2 + (ix - 1)) * 64) + lane);
            b0 = __float2half_rn(0.5f * (__half2float(p0h[0]) + __half2float(reinterpret_cast<__half const*>(&q)[3])));
        }
        if (iy > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + ((iy - 1) * W2 + ix) * 64) + lane);
            b1 = __float2half_rn(0.5f * (__half2float(p0h[1]) + __half2float(reinterpret_cast<__half const*>(&q)[2])));
        }
        if (ix > 0) {
            uint2 const q = __ldg(reinterpret_cast<uint2 const*>(sp1 + (iy * W2 + (ix - 1)) * 64) + lane);
            b2 = __float2half_rn(0.5f * (__half2float(p0h[2]) + __half2float(reinterpret_cast<__half const*>(&q)[1])));
        }
        uint2 const q3 = __ldg(reinterpret_cast<uint2 const*>(sp1 + tile * 64) + lane);
        sm_p[warp][0][lane] = b0; sm_p[warp][1][lane] = b1; sm_p[warp][2][lane] = b2;
        sm_p[warp][3][lane] = __float2half_rn(0.5f * (__half2float(p0h[3]) + __half2float(reinterpret_cast<__half const*>(&q3)[0])));
    }
    __syncwarp();

    int const uv = lane >> 3, g = lane & 7;
    int const pix = ((iy << 1) + (uv >> 1)) * W + ((ix << 1) + (uv & 1));
    if (g < 4) {
        uint4 out_v; __half2* ho = reinterpret_cast<__half2*>(&out_v);
        if constexpr (RAW_NHWC) {
            float4 const a0 = __ldg(reinterpret_cast<float4 const*>(raw_t + static_cast<size_t>(pix) * 32) + g * 2 + 0);
            float4 const a1 = __ldg(reinterpret_cast<float4 const*>(raw_t + static_cast<size_t>(pix) * 32) + g * 2 + 1);
            float4 const b0 = __ldg(reinterpret_cast<float4 const*>(raw_t + (hw_sz + static_cast<size_t>(pix)) * 32) + g * 2 + 0);
            float4 const b1 = __ldg(reinterpret_cast<float4 const*>(raw_t + (hw_sz + static_cast<size_t>(pix)) * 32) + g * 2 + 1);
            if constexpr (HAS_V3) {
                int const c = g * 8;
                float4 const ob0a = origin_bias ? __ldg(reinterpret_cast<float4 const*>(origin_bias + c)) : make_float4(0,0,0,0);
                float4 const ob0b = origin_bias ? __ldg(reinterpret_cast<float4 const*>(origin_bias + c + 4)) : make_float4(0,0,0,0);
                float4 const ob1a = origin_bias ? __ldg(reinterpret_cast<float4 const*>(origin_bias + 32 + c)) : make_float4(0,0,0,0);
                float4 const ob1b = origin_bias ? __ldg(reinterpret_cast<float4 const*>(origin_bias + 32 + c + 4)) : make_float4(0,0,0,0);
                ho[0] = __floats2half2_rn(0.5f * (rr_tail_act(fmaf(a0.x, tail_scale, ob0a.x), linear_blend) + rr_tail_act(fmaf(b0.x, tail_scale, ob1a.x), linear_blend)), 0.5f * (rr_tail_act(fmaf(a0.y, tail_scale, ob0a.y), linear_blend) + rr_tail_act(fmaf(b0.y, tail_scale, ob1a.y), linear_blend)));
                ho[1] = __floats2half2_rn(0.5f * (rr_tail_act(fmaf(a0.z, tail_scale, ob0a.z), linear_blend) + rr_tail_act(fmaf(b0.z, tail_scale, ob1a.z), linear_blend)), 0.5f * (rr_tail_act(fmaf(a0.w, tail_scale, ob0a.w), linear_blend) + rr_tail_act(fmaf(b0.w, tail_scale, ob1a.w), linear_blend)));
                ho[2] = __floats2half2_rn(0.5f * (rr_tail_act(fmaf(a1.x, tail_scale, ob0b.x), linear_blend) + rr_tail_act(fmaf(b1.x, tail_scale, ob1b.x), linear_blend)), 0.5f * (rr_tail_act(fmaf(a1.y, tail_scale, ob0b.y), linear_blend) + rr_tail_act(fmaf(b1.y, tail_scale, ob1b.y), linear_blend)));
                ho[3] = __floats2half2_rn(0.5f * (rr_tail_act(fmaf(a1.z, tail_scale, ob0b.z), linear_blend) + rr_tail_act(fmaf(b1.z, tail_scale, ob1b.z), linear_blend)), 0.5f * (rr_tail_act(fmaf(a1.w, tail_scale, ob0b.w), linear_blend) + rr_tail_act(fmaf(b1.w, tail_scale, ob1b.w), linear_blend)));
            } else {
                ho[0] = __floats2half2_rn(0.5f * (exact_gelu(a0.x * tail_scale) + exact_gelu(b0.x * tail_scale)), 0.5f * (exact_gelu(a0.y * tail_scale) + exact_gelu(b0.y * tail_scale)));
                ho[1] = __floats2half2_rn(0.5f * (exact_gelu(a0.z * tail_scale) + exact_gelu(b0.z * tail_scale)), 0.5f * (exact_gelu(a0.w * tail_scale) + exact_gelu(b0.w * tail_scale)));
                ho[2] = __floats2half2_rn(0.5f * (exact_gelu(a1.x * tail_scale) + exact_gelu(b1.x * tail_scale)), 0.5f * (exact_gelu(a1.y * tail_scale) + exact_gelu(b1.y * tail_scale)));
                ho[3] = __floats2half2_rn(0.5f * (exact_gelu(a1.z * tail_scale) + exact_gelu(b1.z * tail_scale)), 0.5f * (exact_gelu(a1.w * tail_scale) + exact_gelu(b1.w * tail_scale)));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int const c0 = g * 8 + k * 2;
                int const c1 = c0 + 1;
                float a0 = __ldg(raw_t + static_cast<size_t>(c0) * hw_sz + pix) * tail_scale;
                float b0 = __ldg(raw_t + static_cast<size_t>(32 + c0) * hw_sz + pix) * tail_scale;
                float a1 = __ldg(raw_t + static_cast<size_t>(c1) * hw_sz + pix) * tail_scale;
                float b1 = __ldg(raw_t + static_cast<size_t>(32 + c1) * hw_sz + pix) * tail_scale;
                if constexpr (HAS_V3) {
                    if (origin_bias) {
                        a0 += __ldg(origin_bias + c0);
                        b0 += __ldg(origin_bias + 32 + c0);
                        a1 += __ldg(origin_bias + c1);
                        b1 += __ldg(origin_bias + 32 + c1);
                    }
                    ho[k] = __floats2half2_rn(0.5f * (rr_tail_act(a0, linear_blend) + rr_tail_act(b0, linear_blend)), 0.5f * (rr_tail_act(a1, linear_blend) + rr_tail_act(b1, linear_blend)));
                } else {
                    ho[k] = __floats2half2_rn(0.5f * (exact_gelu(a0) + exact_gelu(b0)), 0.5f * (exact_gelu(a1) + exact_gelu(b1)));
                }
            }
        }
        if (g < 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 const fv = __half22float2(ho[k]);
                sm_k[warp][uv][g * 8 + k * 2 + 0] = fv.x;
                sm_k[warp][uv][g * 8 + k * 2 + 1] = fv.y;
            }
        }
        st_u4_cs(reinterpret_cast<uint4*>(t_act + pix * 32) + g, out_v);
    } else if (g == 4) {
        uint4 const fv = __ldg(reinterpret_cast<uint4 const*>(full + pix * 16));
        __half2 const* hf = reinterpret_cast<__half2 const*>(&fv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 const ff = __half22float2(hf[k]);
            sm_k[warp][uv][24 + k * 2 + 0] = ff.x;
            sm_k[warp][uv][24 + k * 2 + 1] = ff.y;
        }
    } else if (g >= 6) {
        uint4 const pv = reinterpret_cast<uint4 const*>(sm_p[warp][uv])[g - 6];
        st_u4_cs(reinterpret_cast<uint4*>(p_bar + pix * 16) + (g - 6), pv);
        if (g == 6) {
            __half2 const* hp = reinterpret_cast<__half2 const*>(&pv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 const fp = __half22float2(hp[k]);
                sm_k[warp][uv][16 + k * 2 + 0] = fp.x;
                sm_k[warp][uv][16 + k * 2 + 1] = fp.y;
            }
        }
    }
    __syncwarp();

    float const k00 = sm_k[warp][0][lane], k01 = sm_k[warp][1][lane], k10 = sm_k[warp][2][lane], k11 = sm_k[warp][3][lane];
    float const h0 = 0.5f * (k00 + k01 + k10 + k11), h1 = 0.5f * (k00 - k01 + k10 - k11);
    float const h2 = 0.5f * (k00 + k01 - k10 - k11), h3 = 0.5f * (k00 - k01 - k10 + k11);
    float hs = h0 + h1 + h2 + h3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hs += __shfl_xor_sync(0xffffffffu, hs, off);
    float const hmean = hs * (1.0f / 128.0f);
    float const d0 = h0 - hmean, d1 = h1 - hmean, d2 = h2 - hmean, d3 = h3 - hmean;
    float hsq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hsq += __shfl_xor_sync(0xffffffffu, hsq, off);
    float const hinv = rsqrtf(hsq * (1.0f / 128.0f) + 1e-5f);
    sm_h[warp][lane + 0] = d0 * hinv; sm_h[warp][lane + 32] = d1 * hinv;
    sm_h[warp][lane + 64] = d2 * hinv; sm_h[warp][lane + 96] = d3 * hinv;
    __syncwarp();

    uint2 const gq = __ldg(reinterpret_cast<uint2 const*>(G + tile * 128) + lane);
    float2 const ga = __half22float2(*reinterpret_cast<__half2 const*>(&gq.x));
    float2 const gb = __half22float2(*reinterpret_cast<__half2 const*>(&gq.y));
    float gs = ga.x + ga.y + gb.x + gb.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gs += __shfl_xor_sync(0xffffffffu, gs, off);
    float const gmean = gs * (1.0f / 128.0f);
    float const ev[4] = {ga.x - gmean, ga.y - gmean, gb.x - gmean, gb.y - gmean};
    float gsq = ev[0]*ev[0] + ev[1]*ev[1] + ev[2]*ev[2] + ev[3]*ev[3];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gsq += __shfl_xor_sync(0xffffffffu, gsq, off);
    float const ginv = rsqrtf(gsq * (1.0f / 128.0f) + 1e-5f);
    constexpr float C_G = 0.9354143466934853f, C_H = 0.3535533905932738f;
    float out4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int const c = lane * 4 + k, pidx = (73 * c + 19) & 127;
        float const psgn = (__popc(c & 85) & 1) ? -1.0f : 1.0f;
        out4[k] = C_G * (ev[k] * ginv) + C_H * (sm_h[warp][pidx] * psgn);
    }
    __half2 const lo = __floats2half2_rn(out4[0], out4[1]), hi = __floats2half2_rn(out4[2], out4[3]);
    st_u2_cs(reinterpret_cast<uint2*>(src_out + tile * 128) + lane, make_uint2(*reinterpret_cast<unsigned const*>(&lo), *reinterpret_cast<unsigned const*>(&hi)));
}

__global__ __launch_bounds__(256, 4)
void rr_pack_phase_in_kernel(
    __half const* __restrict__ t_act, __half const* __restrict__ dv_pu,
    __half const* __restrict__ full, __half const* __restrict__ p_bar,
    __half* __restrict__ in_conv_in, int H, int W, float scale) {
    constexpr int NUM_WARPS = 8;
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const H2 = H >> 1, W2 = W >> 1;
    int const tile = blockIdx.x * NUM_WARPS + warp;
    if (tile >= H2 * W2) return;
    int const iy = tile / W2, ix = tile - iy * W2;
    int const uv = lane >> 3, g = lane & 7;
    int const pix = ((iy << 1) + (uv >> 1)) * W + ((ix << 1) + (uv & 1));

    uint4 out_v;
    if (g < 4) {
        uint4 const tv = __ldg(reinterpret_cast<uint4 const*>(t_act + pix * 32) + g);
        uint4 const dv = __ldg(reinterpret_cast<uint4 const*>(dv_pu + tile * 128 + uv * 32) + g);
        __half2 const* ht = reinterpret_cast<__half2 const*>(&tv);
        __half2 const* hd = reinterpret_cast<__half2 const*>(&dv);
        __half2* ho = reinterpret_cast<__half2*>(&out_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 const a = __half22float2(ht[k]), b = __half22float2(hd[k]);
            ho[k] = __floats2half2_rn(fmaf(scale, b.x, a.x), fmaf(scale, b.y, a.y));
        }
    } else if (g < 6) {
        out_v = __ldg(reinterpret_cast<uint4 const*>(full + pix * 16) + (g - 4));
    } else {
        out_v = __ldg(reinterpret_cast<uint4 const*>(p_bar + pix * 16) + (g - 6));
    }
    st_u4_cs(reinterpret_cast<uint4*>(in_conv_in + pix * 64) + g, out_v);
}


__global__ __launch_bounds__(256, 4)
void rr_cat_diff_kernel(
    __half const* __restrict__ h1, __half const* __restrict__ h2,
    __half const* __restrict__ u, __half const* __restrict__ z0,
    __half const* __restrict__ du, __half* __restrict__ out, int N, int has_du) {
    int const idx = blockIdx.x * blockDim.x + threadIdx.x;
    int const total_u4 = N * 16; // 128 halves = 16 uint4 per token
    if (idx >= total_u4) return;
    int const tok = idx >> 4;
    int const g = idx & 15;
    int const out_stride = has_du ? 48 : 32; // uint4 stride (384 or 256 halves)
    uint4 const qz = __ldg(reinterpret_cast<uint4 const*>(z0) + idx);
    uint4 const q1 = __ldg(reinterpret_cast<uint4 const*>(h1) + idx);
    uint4 const q2 = __ldg(reinterpret_cast<uint4 const*>(h2) + idx);
    uint4 const qu = __ldg(reinterpret_cast<uint4 const*>(u) + idx);
    __half2 const* hz = reinterpret_cast<__half2 const*>(&qz);
    __half2 const* h1p = reinterpret_cast<__half2 const*>(&q1);
    __half2 const* h2p = reinterpret_cast<__half2 const*>(&q2);
    __half2 const* hup = reinterpret_cast<__half2 const*>(&qu);
    uint4 o0, o1;
    __half2* p0 = reinterpret_cast<__half2*>(&o0);
    __half2* p1 = reinterpret_cast<__half2*>(&o1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 const fz = __half22float2(hz[k]);
        float2 const f1 = __half22float2(h1p[k]);
        float2 const f2 = __half22float2(h2p[k]);
        float2 const fu = __half22float2(hup[k]);
        p0[k] = __floats2half2_rn(f1.x - fz.x, f1.y - fz.y);
        p1[k] = __floats2half2_rn(0.5f * (f2.x + fu.x) - fz.x, 0.5f * (f2.y + fu.y) - fz.y);
    }
    uint4* dst = reinterpret_cast<uint4*>(out) + tok * out_stride;
    dst[g] = o0;
    dst[16 + g] = o1;
    if (has_du) {
        dst[32 + g] = __ldg(reinterpret_cast<uint4 const*>(du) + idx);
    }
}

#define CAP_IFACE \
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override { \
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this); \
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this); \
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this); \
        return nullptr; }

class RRTailInPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t hwc8_{0}; PluginField f_[1]; PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1}; }
public:
    explicit RRTailInPlugin(int32_t h = 0) : hwc8_(h) { init_f(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) RRTailInPlugin(hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "RelayRefineTailIn_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* inTypes, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 3) return 1;
        out[0] = (inTypes && inTypes[0] == DataType::kFLOAT) ? DataType::kFLOAT : DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 3 || no != 1 || ns != 0) return 1;
        out[0].nbDims = 4; out[0].d[0] = b.constant(2);
        if (hwc8_) { out[0].d[1] = b.constant(48); out[0].d[2] = in[2].d[2]; out[0].d[3] = in[2].d[3]; }
        else       { out[0].d[1] = in[2].d[1]; out[0].d[2] = in[2].d[2]; out[0].d[3] = b.constant(48); }
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 3 || no != 1 || p < 0 || p >= 4) return false;
        auto const fp32_fmt = hwc8_ ? (rd_use_hwc_format() ? TensorFormat::kHWC : TensorFormat::kLINEAR) : TensorFormat::kLINEAR;
        if (p == 0) {
            if (io[0].desc.type == DataType::kHALF && rd_match_nhwc_fmt(0, io, 0, hwc8_ != 0)) return true;
            if (io[0].desc.type == DataType::kFLOAT && io[0].desc.format == fp32_fmt) return true;
            return false;
        }
        if (p == 2) {
            if (io[2].desc.type != DataType::kHALF) return false;
            return rd_match_nhwc_fmt(2, io, 2, hwc8_ != 0);
        }
        return io[p].desc.type == io[0].desc.type && io[p].desc.format == io[0].desc.format;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        int const cd = hwc8_ ? 1 : 3;
        return (ni == 3 && no == 1 && in[0].desc.dims.d[cd] == 128 && in[1].desc.dims.d[cd] == 128 && in[2].desc.dims.d[cd] == 16) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int H = in[2].dims.d[hwc8_ ? 2 : 1], W = in[2].dims.d[hwc8_ ? 3 : 2], tiles = (H >> 1) * (W >> 1);
        if (in[0].type == DataType::kFLOAT) {
            if (!hwc8_ || in[0].format == TensorFormat::kHWC) {
                rr_tail_in_fp32_nhwc_kernel<<<(tiles + 3) / 4, 128, 0, stream>>>(
                    static_cast<float const*>(inputs[0]), static_cast<float const*>(inputs[1]),
                    static_cast<__half const*>(inputs[2]), static_cast<float*>(outputs[0]), H, W);
            } else {
                int hw = H * W;
                rr_tail_in_fp32_nchw_kernel<<<(hw + 255) / 256, 256, 0, stream>>>(
                    static_cast<float const*>(inputs[0]), static_cast<float const*>(inputs[1]),
                    static_cast<__half const*>(inputs[2]), static_cast<float*>(outputs[0]), H, W);
            }
        } else {
            rr_tail_in_kernel<<<(tiles + 7) / 8, 256, 0, stream>>>(
                static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                static_cast<__half const*>(inputs[2]), static_cast<__half*>(outputs[0]), H, W);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class RRTailOutPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) RRTailOutPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "RelayRefineTailOut_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 2 || ni != 4) return 1; out[0] = out[1] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 4 || no != 2 || ns != 0) return 1;
        out[0].nbDims = 4; out[0].d[0] = b.constant(1); out[0].d[1] = in[1].d[1]; out[0].d[2] = in[1].d[2]; out[0].d[3] = b.constant(32);
        out[1].nbDims = 4; out[1].d[0] = b.constant(1); out[1].d[1] = in[1].d[1]; out[1].d[2] = in[1].d[2]; out[1].d[3] = b.constant(64);
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        return io && ni == 4 && no == 2 && p >= 0 && p < 6 && io[p].desc.format == TensorFormat::kLINEAR && io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 4 && no == 2 && in[0].desc.dims.d[3] == 32 && in[1].desc.dims.d[3] == 16 && in[2].desc.dims.d[3] == 64 && in[3].desc.dims.d[3] == 64) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int H = in[1].dims.d[1], W = in[1].dims.d[2], tiles = (H >> 1) * (W >> 1);
        rr_tail_out_kernel<<<(tiles + 7) / 8, 256, 0, stream>>>(
            static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
            static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
            static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), H, W);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class RRTailOutSourcePlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t hwc8_{0};
    float tail_scale_{1.0f};
    float tail_linear_blend_{0.0f};
    int32_t has_bias_{0};
    PluginField f_[4];
    PluginFieldCollection fc_{4, f_};
    void init_f() noexcept {
        f_[0] = {"hwc8",              &hwc8_,              PluginFieldType::kINT32,   1};
        f_[1] = {"tail_scale",        &tail_scale_,        PluginFieldType::kFLOAT32, 1};
        f_[2] = {"tail_linear_blend", &tail_linear_blend_, PluginFieldType::kFLOAT32, 1};
        f_[3] = {"has_bias",          &has_bias_,          PluginFieldType::kINT32,   1};
    }
    int nb_in() const noexcept { return has_bias_ ? 6 : 5; }
public:
    explicit RRTailOutSourcePlugin(int32_t h = 0, float ts = 1.0f, float tlb = 0.0f, int32_t hb = 0)
        : hwc8_(h), tail_scale_(ts), tail_linear_blend_(tlb), has_bias_(hb) { init_f(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) RRTailOutSourcePlugin(hwc8_, tail_scale_, tail_linear_blend_, has_bias_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "RelayRefineTailOutSource_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 3; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 3 || ni != nb_in()) return 1; out[0] = out[1] = out[2] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != nb_in() || no != 3 || ns != 0) return 1;
        if (hwc8_) {
            out[0].nbDims = 4; out[0].d[0] = b.constant(1); out[0].d[1] = b.constant(32); out[0].d[2] = in[1].d[2]; out[0].d[3] = in[1].d[3];
            out[1].nbDims = 4; out[1].d[0] = b.constant(1); out[1].d[1] = b.constant(16); out[1].d[2] = in[1].d[2]; out[1].d[3] = in[1].d[3];
        } else {
            out[0].nbDims = 4; out[0].d[0] = b.constant(1); out[0].d[1] = in[1].d[1]; out[0].d[2] = in[1].d[2]; out[0].d[3] = b.constant(32);
            out[1].nbDims = 4; out[1].d[0] = b.constant(1); out[1].d[1] = in[1].d[1]; out[1].d[2] = in[1].d[2]; out[1].d[3] = b.constant(16);
        }
        out[2] = in[4];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        int const req_ni = nb_in();
        if (!io || ni != req_ni || no != 3 || p < 0 || p >= req_ni + 3) return false;
        auto const fp32_fmt = hwc8_ ? (rd_use_hwc_format() ? TensorFormat::kHWC : TensorFormat::kLINEAR) : TensorFormat::kLINEAR;
        if (p == 0) {
            if (io[0].desc.type == DataType::kHALF && rd_match_nhwc_fmt(0, io, 0, hwc8_ != 0)) return true;
            if (io[0].desc.type == DataType::kFLOAT && io[0].desc.format == fp32_fmt) return true;
            return false;
        }
        if (has_bias_ && p == 5) {
            return io[5].desc.type == DataType::kFLOAT && io[5].desc.format == TensorFormat::kLINEAR;
        }
        if (io[p].desc.type != DataType::kHALF) return false;
        return rd_match_nhwc_fmt(p, io, 1, hwc8_ != 0);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        int const cd = hwc8_ ? 1 : 3;
        if (!in || ni != nb_in() || no != 3) return 1;
        if (in[0].desc.dims.d[cd] != 32 || in[1].desc.dims.d[cd] != 16 || in[4].desc.dims.d[cd] != 128) return 1;
        if (has_bias_ && (in[5].desc.dims.nbDims != 2 || in[5].desc.dims.d[0] != 2 || in[5].desc.dims.d[1] != 32)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int H = in[1].dims.d[hwc8_ ? 2 : 1], W = in[1].dims.d[hwc8_ ? 3 : 2], tiles = (H >> 1) * (W >> 1);
        float const* ob = has_bias_ ? static_cast<float const*>(inputs[5]) : nullptr;
        bool const use_v3 = (has_bias_ != 0) || (tail_linear_blend_ != 0.0f);
        if (in[0].type == DataType::kFLOAT) {
            if (!hwc8_ || in[0].format == TensorFormat::kHWC) {
                if (use_v3) {
                    rr_tail_out_source_fp32_kernel<true, true><<<(tiles + 7) / 8, 256, 0, stream>>>(
                        static_cast<float const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                        static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
                        static_cast<__half const*>(inputs[4]), ob,
                        static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), static_cast<__half*>(outputs[2]), H, W, tail_scale_, tail_linear_blend_);
                } else {
                    rr_tail_out_source_fp32_kernel<true, false><<<(tiles + 7) / 8, 256, 0, stream>>>(
                        static_cast<float const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                        static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
                        static_cast<__half const*>(inputs[4]), nullptr,
                        static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), static_cast<__half*>(outputs[2]), H, W, tail_scale_, 0.0f);
                }
            } else {
                if (use_v3) {
                    rr_tail_out_source_fp32_kernel<false, true><<<(tiles + 7) / 8, 256, 0, stream>>>(
                        static_cast<float const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                        static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
                        static_cast<__half const*>(inputs[4]), ob,
                        static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), static_cast<__half*>(outputs[2]), H, W, tail_scale_, tail_linear_blend_);
                } else {
                    rr_tail_out_source_fp32_kernel<false, false><<<(tiles + 7) / 8, 256, 0, stream>>>(
                        static_cast<float const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                        static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
                        static_cast<__half const*>(inputs[4]), nullptr,
                        static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), static_cast<__half*>(outputs[2]), H, W, tail_scale_, 0.0f);
                }
            }
        } else {
            if (use_v3) {
                rr_tail_out_source_kernel<true><<<(tiles + 7) / 8, 256, 0, stream>>>(
                    static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                    static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
                    static_cast<__half const*>(inputs[4]), ob,
                    static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), static_cast<__half*>(outputs[2]), H, W, tail_scale_, tail_linear_blend_);
            } else {
                rr_tail_out_source_kernel<false><<<(tiles + 7) / 8, 256, 0, stream>>>(
                    static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                    static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
                    static_cast<__half const*>(inputs[4]), nullptr,
                    static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), static_cast<__half*>(outputs[2]), H, W, tail_scale_, 0.0f);
            }
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class RRPackPhaseInPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    float scale_; int32_t hwc8_{0};
    PluginField f_[2];
    PluginFieldCollection fc_;
    void init_f() {
        f_[0] = {"scale", &scale_, PluginFieldType::kFLOAT32, 1};
        f_[1] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
        fc_ = {2, f_};
    }
public:
    explicit RRPackPhaseInPlugin(float sc = 0.125f, int32_t h = 0) : scale_(sc), hwc8_(h) { init_f(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) RRPackPhaseInPlugin(scale_, hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "RelayRefinePackPhaseIn_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 4) return 1; out[0] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 4 || no != 1 || ns != 0) return 1;
        out[0].nbDims = 4; out[0].d[0] = b.constant(1);
        if (hwc8_) { out[0].d[1] = b.constant(64); out[0].d[2] = in[0].d[2]; out[0].d[3] = in[0].d[3]; }
        else       { out[0].d[1] = in[0].d[1]; out[0].d[2] = in[0].d[2]; out[0].d[3] = b.constant(64); }
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        return io && ni == 4 && no == 1 && p >= 0 && p < 5 && rd_match_nhwc_fmt(p, io, 0, hwc8_ != 0) && io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        int const cd = hwc8_ ? 1 : 3;
        return (ni == 4 && no == 1 && in[0].desc.dims.d[cd] == 32 && in[1].desc.dims.d[cd] == 128 && in[2].desc.dims.d[cd] == 16 && in[3].desc.dims.d[cd] == 16) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int H = in[0].dims.d[hwc8_ ? 2 : 1], W = in[0].dims.d[hwc8_ ? 3 : 2], tiles = (H >> 1) * (W >> 1);
        rr_pack_phase_in_kernel<<<(tiles + 7) / 8, 256, 0, stream>>>(
            static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
            static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
            static_cast<__half*>(outputs[0]), H, W, scale_);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

template <typename T, char const* NAME>
class SimpleCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override { return new (std::nothrow) T(); }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return NAME; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
template <typename T, char const* NAME>
class Hwc8SimpleCreator final : public IPluginCreatorV3One {
    PluginField f_[1]; PluginFieldCollection fc_{1, f_};
public:
    Hwc8SimpleCreator() { f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1}; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0;
        if (fc) for (int i = 0; i < fc->nbFields; ++i)
            if (fc->fields[i].data && fc->fields[i].length == 1 && !std::strcmp(fc->fields[i].name, "hwc8"))
                h = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) T(h);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return NAME; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};

class RRPackPhaseInCreator final : public IPluginCreatorV3One {
    PluginField f_[2];
    PluginFieldCollection fc_;
public:
    RRPackPhaseInCreator() {
        f_[0] = {"scale", nullptr, PluginFieldType::kFLOAT32, 1};
        f_[1] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
        fc_ = {2, f_};
    }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        float sc = 0.125f; int32_t h = 0;
        if (fc) {
            for (int i = 0; i < fc->nbFields; ++i) {
                if (!fc->fields[i].data || fc->fields[i].length != 1) continue;
                if (!std::strcmp(fc->fields[i].name, "scale")) sc = *static_cast<float const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
            }
        }
        return new (std::nothrow) RRPackPhaseInPlugin(sc, h);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "RelayRefinePackPhaseIn_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};


class RRCatDiffPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int has_du_;
    PluginField f_[1];
    PluginFieldCollection fc_;
    void init_f() { f_[0] = {"has_du", &has_du_, PluginFieldType::kINT32, 1}; fc_ = {1, f_}; }
    int ni_req() const { return has_du_ ? 5 : 4; }
public:
    explicit RRCatDiffPlugin(int hd = 0) : has_du_(hd) { init_f(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) RRCatDiffPlugin(has_du_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "RelayRefineCatDiff_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != ni_req()) return 1; out[0] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != ni_req() || no != 1 || ns != 0) return 1;
        out[0] = in[0]; out[0].d[3] = b.constant(has_du_ ? 384 : 256); return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        return io && ni == ni_req() && no == 1 && p >= 0 && p < ni + 1 && io[p].desc.format == TensorFormat::kLINEAR && io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == ni_req() && no == 1 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int N = in[0].dims.d[0] * in[0].dims.d[1] * in[0].dims.d[2];
        int total_u4 = N * 16;
        rr_cat_diff_kernel<<<(total_u4 + 255) / 256, 256, 0, stream>>>(
            static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
            static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
            has_du_ ? static_cast<__half const*>(inputs[4]) : nullptr,
            static_cast<__half*>(outputs[0]), N, has_du_);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class RRCatDiffCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_;
public:
    RRCatDiffCreator() { f_[0] = {"has_du", nullptr, PluginFieldType::kINT32, 1}; fc_ = {1, f_}; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int hd = 0;
        if (fc) {
            for (int i = 0; i < fc->nbFields; ++i) {
                if (fc->fields[i].data && fc->fields[i].length == 1 && !std::strcmp(fc->fields[i].name, "has_du"))
                    hd = *static_cast<int const*>(fc->fields[i].data);
            }
        }
        return new (std::nothrow) RRCatDiffPlugin(hd);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "RelayRefineCatDiff_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};

class RRTailOutSourceCreator final : public IPluginCreatorV3One {
    PluginField f_[4];
    PluginFieldCollection fc_;
public:
    RRTailOutSourceCreator() {
        f_[0] = {"hwc8",              nullptr, PluginFieldType::kINT32,   1};
        f_[1] = {"tail_scale",        nullptr, PluginFieldType::kFLOAT32, 1};
        f_[2] = {"tail_linear_blend", nullptr, PluginFieldType::kFLOAT32, 1};
        f_[3] = {"has_bias",          nullptr, PluginFieldType::kINT32,   1};
        fc_ = {4, f_};
    }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0, hb = 0; float ts = 1.0f, tlb = 0.0f;
        if (fc) {
            for (int i = 0; i < fc->nbFields; ++i) {
                if (!fc->fields[i].data || fc->fields[i].length != 1) continue;
                if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "tail_scale")) ts = *static_cast<float const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "tail_linear_blend")) tlb = *static_cast<float const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "has_bias")) hb = *static_cast<int32_t const*>(fc->fields[i].data);
            }
        }
        return new (std::nothrow) RRTailOutSourcePlugin(h, ts, tlb, hb);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "RelayRefineTailOutSource_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};

static char const kTI[] = "RelayRefineTailIn_TRT";
static char const kTO[] = "RelayRefineTailOut_TRT";
} // namespace relayrefine_tail

nvinfer1::IPluginCreatorInterface* const* rd_get_creators_refinetail(int32_t& count) noexcept {
    static relayrefine_tail::Hwc8SimpleCreator<relayrefine_tail::RRTailInPlugin, relayrefine_tail::kTI> c1;
    static relayrefine_tail::SimpleCreator<relayrefine_tail::RRTailOutPlugin, relayrefine_tail::kTO> c2;
    static relayrefine_tail::RRTailOutSourceCreator c3;
    static relayrefine_tail::RRPackPhaseInCreator c4;
    static relayrefine_tail::RRCatDiffCreator c5;
    static nvinfer1::IPluginCreatorInterface* const list[] = {&c1, &c2, &c3, &c4, &c5};
    count = 5;
    return list;
}

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return rd_get_creators_refinetail(nb);
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
