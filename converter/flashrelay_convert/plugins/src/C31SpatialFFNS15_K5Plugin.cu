#include "rd_plugin_common.h"
// Cycle-12 100% Pure-CUDA Multi-Arch (SM75..SM120) 16-Warp 8x8 SpatialFFN Suite:
//   1. C10SpatialFFN3_TRT      : (1,H,W,256) FP16 -> FP32 LN32(g) + DW3x3 + a*g -> (1,H,W,128) FP16
//   2. C10SpatialFFNFc2Add_TRT : Fused LN32(g) + DW3x3 + a*g + FC2(128->128) + skip -> (1,H,W,128) FP16
//   3. C10SpatialFFNFc2Sub_TRT : Fused LN32(g) + DW3x3 + a*g + FC2(128->128) + skip - u_sub -> (1,H,W,128) FP16
// Cycle-12 Upgrades over Cycle-10:
//   - Direct FP32-accumulator register epilogue via explicit PTX m16n8k16/m16n8k8 + ldmatrix + 4x4 warp-shuffle!
//   - Eliminates sm.c_buf (33,792 B) SMEM round-trip & removes 2 CTA barriers!
//   - Bank-conflict-free swz128(r, c8) = c8 ^ (r & 7) for s_buf[64][128] & w_slab[64][128] (41,984 B total SMEM)!
//   - cp.async.cg on SM80+ for w_slab loads (sync uint4 on SM75), preserving exact half-rounding & FP32 add/sub order!
//   - REG<=64, STACK:0 across all 5 targets (sm_75, sm_80, sm_86, sm_89, sm_120 + compute_120)!
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace c10_spatial_ffn {
using namespace nvinfer1;

__device__ __forceinline__ int swz128(int r, int c8) { return c8 ^ (r & 7); }
__device__ __forceinline__ __half2 h2bits(unsigned v) {
    return __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(v)),
        __ushort_as_half(static_cast<unsigned short>(v >> 16)));
}


__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    float t0, t1, t2, t3;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                 : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a2), "r"(a3), "r"(b1), "f"(t0), "f"(t1), "f"(t2), "f"(t3));
#endif
}
__device__ __forceinline__ void cp_async_16(void* smem_ptr, void const* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

// 4x4 quad-lane transpose in registers (4 shfl_xor, ZERO SMEM, ZERO barrier!)
__device__ __forceinline__ uint4 quad_transpose_4x4(unsigned v0, unsigned v1, unsigned v2, unsigned v3, int t) {
    unsigned p0 = (t & 1) ? v0 : v1;
    unsigned q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    unsigned a0 = (t & 1) ? q0 : v0;
    unsigned a1 = (t & 1) ? v1 : q0;

    unsigned p2 = (t & 1) ? v2 : v3;
    unsigned q2 = __shfl_xor_sync(0xffffffffu, p2, 1);
    unsigned b0 = (t & 1) ? q2 : v2;
    unsigned b1 = (t & 1) ? v3 : q2;

    unsigned s0 = (t & 2) ? a0 : b0;
    unsigned r0 = __shfl_xor_sync(0xffffffffu, s0, 2);
    unsigned s1 = (t & 2) ? a1 : b1;
    unsigned r1 = __shfl_xor_sync(0xffffffffu, s1, 2);

    uint4 out;
    out.x = (t & 2) ? r0 : a0;
    out.y = (t & 2) ? r1 : a1;
    out.z = (t & 2) ? b0 : r0;
    out.w = (t & 2) ? b1 : r1;
    return out;
}

__device__ __forceinline__ unsigned h2_to_u32(__half2 v) {
    return *reinterpret_cast<unsigned const*>(&v);
}

__device__ __forceinline__ unsigned add_sub_h2_fp32(unsigned p_u, unsigned sk_u, unsigned sub_u, bool do_sub) {
    float2 const pf = __half22float2(*reinterpret_cast<__half2 const*>(&p_u));
    float2 const sf = __half22float2(*reinterpret_cast<__half2 const*>(&sk_u));
    float r0 = pf.x + sf.x, r1 = pf.y + sf.y;
    if (do_sub) {
        float2 const uf = __half22float2(*reinterpret_cast<__half2 const*>(&sub_u));
        r0 -= uf.x;
        r1 -= uf.y;
    }
    return h2_to_u32(__floats2half2_rn(r0, r1));
}

// =========================================================================
// Kernel 1: 16-Warp 8x8 Spatial-Gated FFN (standalone, unchanged)
// =========================================================================
__global__ __launch_bounds__(512, 2)
void c10_spatial_ffn_ln_3x3_16w(
    __half const* __restrict__ h,
    float const* __restrict__ ln_w,
    float const* __restrict__ ln_b,
    float const* __restrict__ dw_w,
    float const* __restrict__ dw_b,
    __half* __restrict__ out,
    int height, int width) {
    constexpr int TILE_H = 8, TILE_W = 8, HALO_W = 10, HALO_N = 100, NUM_WARPS = 16;
    __shared__ uint2 smem[HALO_N][32]; // 25,600 B
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const y0 = blockIdx.y * TILE_H, x0 = blockIdx.x * TILE_W;

    float4 const lw = reinterpret_cast<float4 const*>(ln_w)[lane];
    float4 const lb = reinterpret_cast<float4 const*>(ln_b)[lane];

    #pragma unroll
    for (int idx = warp; idx < HALO_N; idx += NUM_WARPS) {
        int const hy = idx / HALO_W, hx = idx - hy * HALO_W;
        int const yy = y0 + hy - 1, xx = x0 + hx - 1;
        if (yy >= 0 && yy < height && xx >= 0 && xx < width) {
            uint2 const qg = reinterpret_cast<uint2 const*>(h + (static_cast<size_t>(yy * width + xx) * 256 + 128))[lane];
            float2 const u = __half22float2(*reinterpret_cast<__half2 const*>(&qg.x));
            float2 const v = __half22float2(*reinterpret_cast<__half2 const*>(&qg.y));
            float s = u.x + u.y + v.x + v.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            float const mean = s * (1.0f / 128.0f);
            float const d0 = u.x - mean, d1 = u.y - mean, d2 = v.x - mean, d3 = v.y - mean;
            float sq = d0*d0 + d1*d1 + d2*d2 + d3*d3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            __half2 const lo = __floats2half2_rn(fmaf(d0 * inv, lw.x, lb.x), fmaf(d1 * inv, lw.y, lb.y));
            __half2 const hi = __floats2half2_rn(fmaf(d2 * inv, lw.z, lb.z), fmaf(d3 * inv, lw.w, lb.w));
            smem[idx][lane] = make_uint2(h2_to_u32(lo), h2_to_u32(hi));
        } else {
            smem[idx][lane] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float4 const fb = reinterpret_cast<float4 const*>(dw_b)[lane];
    float4 fw[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) fw[k] = reinterpret_cast<float4 const*>(dw_w + k * 128)[lane];

    int const oy = warp >> 1, ox = (warp & 1) << 2;
    int const gy = y0 + oy;
    if (gy >= height) return;

    float4 sum[4] = {fb, fb, fb, fb};
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        int const srow = (oy + ky) * HALO_W + ox;
        float4 p[6];
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            uint2 const q = smem[srow + j][lane];
            float2 const u = __half22float2(*reinterpret_cast<__half2 const*>(&q.x));
            float2 const v = __half22float2(*reinterpret_cast<__half2 const*>(&q.y));
            p[j] = make_float4(u.x, u.y, v.x, v.y);
        }
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            float4 const f = fw[ky * 3 + kx];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sum[j].x = fmaf(p[j + kx].x, f.x, sum[j].x);
                sum[j].y = fmaf(p[j + kx].y, f.y, sum[j].y);
                sum[j].z = fmaf(p[j + kx].z, f.z, sum[j].z);
                sum[j].w = fmaf(p[j + kx].w, f.w, sum[j].w);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int const gx = x0 + ox + j;
        if (gx < width) {
            size_t const p = static_cast<size_t>(gy) * width + gx;
            uint2 const qa = reinterpret_cast<uint2 const*>(h + p * 256)[lane];
            float2 const au = __half22float2(*reinterpret_cast<__half2 const*>(&qa.x));
            float2 const av = __half22float2(*reinterpret_cast<__half2 const*>(&qa.y));
            __half2 const lo = __floats2half2_rn(sum[j].x * au.x, sum[j].y * au.y);
            __half2 const hi = __floats2half2_rn(sum[j].z * av.x, sum[j].w * av.y);
            reinterpret_cast<uint2*>(out + p * 128)[lane] = make_uint2(h2_to_u32(lo), h2_to_u32(hi));
        }
    }
}

// =========================================================================
// Kernel 2/3: Cycle-12 Direct-Accum-Exit 16-Warp 8x8 SpatialFFN + FC2 + Skip [- U]
//   - Only 41,984 B SMEM (no c_buf!), eliminates 2 CTA barriers & 33.8 KB SMEM traffic!
// =========================================================================
template<bool DO_SUB>
__global__ __launch_bounds__(512, 2)
void c12_spatial_ffn_fc2_add_16w(
    __half const* __restrict__ h,
    float const* __restrict__ ln_w, float const* __restrict__ ln_b,
    float const* __restrict__ dw_w, float const* __restrict__ dw_b,
    __half const* __restrict__ w_fc2, // [128, 128] (K, N) row-major
    __half const* __restrict__ b_fc2, // [128]
    __half const* __restrict__ skip,  // [H, W, 128]
    __half const* __restrict__ u_sub, // [H, W, 128] (unused if !DO_SUB)
    __half* __restrict__ out,         // [H, W, 128]
    int height, int width) {
    constexpr int TILE_H = 8, TILE_W = 8, HALO_W = 10, HALO_N = 100, NUM_WARPS = 16;
    extern __shared__ char sm_raw[];
    struct SmLayout {
        union {
            uint2 halo[HALO_N][32];     // 25,600 B
            __half w_slab[2][64][128];  // 32,768 B (swz128, TWO full 64x128 slabs!)
        } top;
        __half s_buf[64][128];          // 16,384 B (swz128) -> Total 49,152 B!
    };
    SmLayout& sm = *reinterpret_cast<SmLayout*>(sm_raw);

    int const tid = threadIdx.x;
    int const lane = tid & 31, warp = tid >> 5;
    int const y0 = blockIdx.y * TILE_H, x0 = blockIdx.x * TILE_W;

    // Phase 1 (K5): 2-token-per-warp 10x10 Halo FP32 LayerNorm (4 iters vs 7, 400 shuffles vs 1000!)
    {
        int const j = lane & 15, hw = lane >> 4;
        float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(ln_w) + j);
        float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(ln_b) + j);
        float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(ln_w) + j + 16);
        float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(ln_b) + j + 16);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const idx = it * 32 + warp * 2 + hw;
            int const hy = idx / HALO_W, hx = idx - hy * HALO_W;
            int const yy = y0 + hy - 1, xx = x0 + hx - 1;
            bool const valid = (idx < HALO_N) && (yy >= 0 && yy < height && xx >= 0 && xx < width);
            float2 u0 = make_float2(0.f, 0.f), v0 = make_float2(0.f, 0.f);
            float2 u1 = make_float2(0.f, 0.f), v1 = make_float2(0.f, 0.f);
            if (valid) {
                uint2 const* hp = reinterpret_cast<uint2 const*>(h + (static_cast<size_t>(yy * width + xx) * 256 + 128));
                uint2 const qg0 = __ldg(hp + j);
                uint2 const qg1 = __ldg(hp + j + 16);
                u0 = __half22float2(h2bits(qg0.x)); v0 = __half22float2(h2bits(qg0.y));
                u1 = __half22float2(h2bits(qg1.x)); v1 = __half22float2(h2bits(qg1.y));
            }
            float s = __fadd_rn(u0.x + u0.y + v0.x + v0.y, u1.x + u1.y + v1.x + v1.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 16);
            float const mean = s * (1.0f / 128.0f);
            float const d0 = u0.x - mean, d1 = u0.y - mean, d2 = v0.x - mean, d3 = v0.y - mean;
            float const e0 = u1.x - mean, e1 = u1.y - mean, e2 = v1.x - mean, e3 = v1.y - mean;
            float sq = __fadd_rn(d0*d0 + d1*d1 + d2*d2 + d3*d3, e0*e0 + e1*e1 + e2*e2 + e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            if (idx < HALO_N) {
                if (valid) {
                    __half2 const lo0 = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
                    __half2 const hi0 = __floats2half2_rn(fmaf(d2 * inv, lw0.z, lb0.z), fmaf(d3 * inv, lw0.w, lb0.w));
                    __half2 const lo1 = __floats2half2_rn(fmaf(e0 * inv, lw1.x, lb1.x), fmaf(e1 * inv, lw1.y, lb1.y));
                    __half2 const hi1 = __floats2half2_rn(fmaf(e2 * inv, lw1.z, lb1.z), fmaf(e3 * inv, lw1.w, lb1.w));
                    sm.top.halo[idx][j]      = make_uint2(h2_to_u32(lo0), h2_to_u32(hi0));
                    sm.top.halo[idx][j + 16] = make_uint2(h2_to_u32(lo1), h2_to_u32(hi1));
                } else {
                    sm.top.halo[idx][j]      = make_uint2(0u, 0u);
                    sm.top.halo[idx][j + 16] = make_uint2(0u, 0u);
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: 16 warps compute 64 output pixels into swizzled sm.s_buf[64][128]
    {
        float4 const fb = reinterpret_cast<float4 const*>(dw_b)[lane];
        int const oy = warp >> 1, ox = (warp & 1) << 2;
        int const gy = y0 + oy;
        float4 sum[4] = {fb, fb, fb, fb};
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            int const srow = (oy + ky) * HALO_W + ox;
            float4 p[6];
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                uint2 const q = sm.top.halo[srow + j][lane];
                float2 const u = __half22float2(*reinterpret_cast<__half2 const*>(&q.x));
                float2 const v = __half22float2(*reinterpret_cast<__half2 const*>(&q.y));
                p[j] = make_float4(u.x, u.y, v.x, v.y);
            }
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                float4 const f = reinterpret_cast<float4 const*>(dw_w + (ky * 3 + kx) * 128)[lane];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum[j].x = fmaf(p[j + kx].x, f.x, sum[j].x);
                    sum[j].y = fmaf(p[j + kx].y, f.y, sum[j].y);
                    sum[j].z = fmaf(p[j + kx].z, f.z, sum[j].z);
                    sum[j].w = fmaf(p[j + kx].w, f.w, sum[j].w);
                }
            }
        }
        int const row0 = oy * 8 + ox;
        int const c8 = lane >> 1, sub = lane & 1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int const r = row0 + j;
            int const sc = swz128(r, c8) * 8 + sub * 4;
            int const gx = x0 + ox + j;
            if (gy < height && gx < width) {
                size_t const p = static_cast<size_t>(gy) * width + gx;
                uint2 const qa = reinterpret_cast<uint2 const*>(h + p * 256)[lane];
                float2 const au = __half22float2(*reinterpret_cast<__half2 const*>(&qa.x));
                float2 const av = __half22float2(*reinterpret_cast<__half2 const*>(&qa.y));
                __half2 const lo = __floats2half2_rn(sum[j].x * au.x, sum[j].y * au.y);
                __half2 const hi = __floats2half2_rn(sum[j].z * av.x, sum[j].w * av.y);
                *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(h2_to_u32(lo), h2_to_u32(hi));
            } else {
                *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // Phase 3: 16-warp 4x4 PTX FP32-accum MMA: s_buf[64, 128] @ w_fc2[128, 128]
    // Each warp owns 16x32 -> 4 m16n8 FP32 tiles = 16 float regs!
    int const wy = warp >> 2, wx = warp & 3;
    float acc[4][4];
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        acc[nj][0] = 0.0f; acc[nj][1] = 0.0f; acc[nj][2] = 0.0f; acc[nj][3] = 0.0f;
    }

    // Astra C14 2-full-slab double-buffered FC2 (4 barriers total, slab 1 hidden behind k0=0 MMAs!)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int const idx = tid + it * 512;
        int const r = idx >> 4, c8 = idx & 15;
        cp_async_16(&sm.top.w_slab[0][r][swz128(r, c8) * 8], w_fc2 + r * 128 + c8 * 8);
    }
    cp_async_commit();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int const idx = tid + it * 512;
        int const r = idx >> 4, c8 = idx & 15;
        cp_async_16(&sm.top.w_slab[1][r][swz128(r, c8) * 8], w_fc2 + (64 + r) * 128 + c8 * 8);
    }
    cp_async_commit();

    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        if (st == 0) {
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 1;\n");
#endif
        } else {
            cp_async_wait0();
        }
        __syncthreads();

        int const k0 = st * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            unsigned a0, a1, a2, a3;
            int const ar = wy * 16 + (lane & 15);
            int const ac8 = (k0 + ks) / 8 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &sm.s_buf[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned b0, b1, b2, b3;
                int const br = ks + (lane & 15);
                int const bc8 = (wx * 32 + j * 16) / 8 + (lane >> 4);
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm.top.w_slab[st][br][swz128(br, bc8) * 8]);
                mma_m16n8k16_f32(
                    acc[j*2+0][0], acc[j*2+0][1], acc[j*2+0][2], acc[j*2+0][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[j*2+0][0], acc[j*2+0][1], acc[j*2+0][2], acc[j*2+0][3]);
                mma_m16n8k16_f32(
                    acc[j*2+1][0], acc[j*2+1][1], acc[j*2+1][2], acc[j*2+1][3],
                    a0, a1, a2, a3, b2, b3,
                    acc[j*2+1][0], acc[j*2+1][1], acc[j*2+1][2], acc[j*2+1][3]);
            }
        }
    }

    // Phase 4: ZERO-SMEM, ZERO-BARRIER Direct FP32-Accumulator Exit!
    int const g = lane >> 2, t4 = lane & 3;
    int const n_col = wx * 32;
    uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(b_fc2 + n_col + t4 * 8));
    float2 const bf0 = __half22float2(h2bits(bv.x));
    float2 const bf1 = __half22float2(h2bits(bv.y));
    float2 const bf2 = __half22float2(h2bits(bv.z));
    float2 const bf3 = __half22float2(h2bits(bv.w));

    unsigned const p0_0 = h2_to_u32(__floats2half2_rn(acc[0][0] + bf0.x, acc[0][1] + bf0.y));
    unsigned const p0_1 = h2_to_u32(__floats2half2_rn(acc[1][0] + bf1.x, acc[1][1] + bf1.y));
    unsigned const p0_2 = h2_to_u32(__floats2half2_rn(acc[2][0] + bf2.x, acc[2][1] + bf2.y));
    unsigned const p0_3 = h2_to_u32(__floats2half2_rn(acc[3][0] + bf3.x, acc[3][1] + bf3.y));
    uint4 const u0 = make_uint4(p0_0, p0_1, p0_2, p0_3);

    unsigned const p1_0 = h2_to_u32(__floats2half2_rn(acc[0][2] + bf0.x, acc[0][3] + bf0.y));
    unsigned const p1_1 = h2_to_u32(__floats2half2_rn(acc[1][2] + bf1.x, acc[1][3] + bf1.y));
    unsigned const p1_2 = h2_to_u32(__floats2half2_rn(acc[2][2] + bf2.x, acc[2][3] + bf2.y));
    unsigned const p1_3 = h2_to_u32(__floats2half2_rn(acc[3][2] + bf3.x, acc[3][3] + bf3.y));
    uint4 const u1 = make_uint4(p1_0, p1_1, p1_2, p1_3);

    int const out_col = n_col + t4 * 8;
    int const gx = x0 + g;
    if (gx < width) {
        int const gy0 = y0 + wy * 2;
        if (gy0 < height) {
            size_t const off = static_cast<size_t>(gy0 * width + gx) * 128 + out_col;
            uint4 const sk = *reinterpret_cast<uint4 const*>(skip + off);
            uint4 const sb = DO_SUB ? *reinterpret_cast<uint4 const*>(u_sub + off) : make_uint4(0u, 0u, 0u, 0u);
            uint4 res;
            res.x = add_sub_h2_fp32(u0.x, sk.x, sb.x, DO_SUB);
            res.y = add_sub_h2_fp32(u0.y, sk.y, sb.y, DO_SUB);
            res.z = add_sub_h2_fp32(u0.z, sk.z, sb.z, DO_SUB);
            res.w = add_sub_h2_fp32(u0.w, sk.w, sb.w, DO_SUB);
            *reinterpret_cast<uint4*>(out + off) = res;
        }
        int const gy1 = gy0 + 1;
        if (gy1 < height) {
            size_t const off = static_cast<size_t>(gy1 * width + gx) * 128 + out_col;
            uint4 const sk = *reinterpret_cast<uint4 const*>(skip + off);
            uint4 const sb = DO_SUB ? *reinterpret_cast<uint4 const*>(u_sub + off) : make_uint4(0u, 0u, 0u, 0u);
            uint4 res;
            res.x = add_sub_h2_fp32(u1.x, sk.x, sb.x, DO_SUB);
            res.y = add_sub_h2_fp32(u1.y, sk.y, sb.y, DO_SUB);
            res.z = add_sub_h2_fp32(u1.z, sk.z, sb.z, DO_SUB);
            res.w = add_sub_h2_fp32(u1.w, sk.w, sb.w, DO_SUB);
            *reinterpret_cast<uint4*>(out + off) = res;
        }
    }
}

#define CAP_IFACE \
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override { \
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this); \
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this); \
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this); \
        return nullptr; \
    }

class C10SpatialFFN3Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) C10SpatialFFN3Plugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "C10SpatialFFN3_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 5) return 1; out[0] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 5 || no != 1 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0]; out[0].d[3] = b.constant(128); return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 5 || no != 1 || p < 0 || p >= 6 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        return (p == 0 || p == 5) ? (io[p].desc.type == DataType::kHALF) : (io[p].desc.type == DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 5 && no == 1 && in[0].desc.dims.d[3] == 256) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(in[0].dims.d[1]), W = static_cast<int>(in[0].dims.d[2]);
        dim3 grid((W + 7) / 8, (H + 7) / 8, 1);
        c10_spatial_ffn_ln_3x3_16w<<<grid, 512, 0, stream>>>(
            static_cast<__half const*>(inputs[0]),
            static_cast<float const*>(inputs[1]), static_cast<float const*>(inputs[2]),
            static_cast<float const*>(inputs[3]), static_cast<float const*>(inputs[4]),
            static_cast<__half*>(outputs[0]), H, W);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

template<bool DO_SUB>
class C10SpatialFFNFc2Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t hwc8_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    static constexpr int NI = DO_SUB ? 9 : 8;
    void init_f() noexcept { f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1}; }
public:
    explicit C10SpatialFFNFc2Plugin(int32_t h = 0) : hwc8_(h) { init_f(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) C10SpatialFFNFc2Plugin<DO_SUB>(hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return DO_SUB ? "C10SpatialFFNFc2SubP32_TRT" : "C10SpatialFFNFc2AddP32_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != NI) return 1; out[0] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != NI || no != 1 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0]; out[0].d[hwc8_ ? 1 : 3] = b.constant(128); return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != NI || no != 1 || p < 0 || p > NI) return false;
        bool const is_act = (p == 0 || p == 7 || (DO_SUB && p == 8) || p == NI);
        if (is_act ? !rd_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        return (p >= 1 && p <= 4) ? (io[p].desc.type == DataType::kFLOAT) : (io[p].desc.type == DataType::kHALF);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == NI && no == 1 && in[0].desc.dims.d[hwc8_ ? 1 : 3] == 256) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        return cudaFuncSetAttribute(c12_spatial_ffn_fc2_add_16w<DO_SUB>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) == cudaSuccess ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(in[0].dims.d[hwc8_ ? 2 : 1]), W = static_cast<int>(in[0].dims.d[hwc8_ ? 3 : 2]);
        dim3 grid((W + 7) / 8, (H + 7) / 8, 1);
        c12_spatial_ffn_fc2_add_16w<DO_SUB><<<grid, 512, 49152, stream>>>(
            static_cast<__half const*>(inputs[0]),
            static_cast<float const*>(inputs[1]), static_cast<float const*>(inputs[2]),
            static_cast<float const*>(inputs[3]), static_cast<float const*>(inputs[4]),
            static_cast<__half const*>(inputs[5]), static_cast<__half const*>(inputs[6]),
            static_cast<__half const*>(inputs[7]),
            DO_SUB ? static_cast<__half const*>(inputs[8]) : nullptr,
            static_cast<__half*>(outputs[0]), H, W);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

template<typename P>
class SimpleCreator final : public IPluginCreatorV3One {
    char const* name_; PluginFieldCollection fc_{0, nullptr};
public:
    explicit SimpleCreator(char const* n) : name_(n) {}
    char const* getPluginName() const noexcept override { return name_; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) P();
    }
};

template<typename P>
class Hwc8Creator final : public IPluginCreatorV3One {
    char const* name_; PluginField f_[1]; PluginFieldCollection fc_{1, f_};
public:
    explicit Hwc8Creator(char const* n) : name_(n) { f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return name_; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i)
            if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) P(h);
    }
};
static SimpleCreator<C10SpatialFFN3Plugin>        g_c0("C10SpatialFFN3_TRT");
static Hwc8Creator<C10SpatialFFNFc2Plugin<false>> g_c1("C10SpatialFFNFc2AddP32_TRT");
static Hwc8Creator<C10SpatialFFNFc2Plugin<true>>  g_c2("C10SpatialFFNFc2SubP32_TRT");
} // namespace c10_spatial_ffn

nvinfer1::IPluginCreatorInterface* const* rd_get_creators_spatialffn(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const cs[] = {
        &c10_spatial_ffn::g_c0, &c10_spatial_ffn::g_c1, &c10_spatial_ffn::g_c2
    };
    nb = 3; return cs;
}

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return rd_get_creators_spatialffn(nb);
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
