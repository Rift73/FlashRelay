#pragma once
// Derived from v1 fr_norm_gemm.cu with a 384-wide unpermuted output for OCAB QKV.
#include "fr_plugin_common.h"
// Multi-Arch (SM75..SM120) Pure-CUDA Double-Buffered SMEM Fused LN+GEMM & Proj+Skip+LN+GEMM:
//   - L1-cached cp.async.ca for weights W/W1/W2, streaming cp.async.cg for activations X
//   - Eliminates smSkip in ProjFuse (coalesced __ldg(SKIP) in Phase 2), overlapping W2[0] prefetch
//     across BOTH Phase-1 epilogue AND Phase-2 LN (-1 CTA barrier, zero cold-weight stall!)
//   - Branchless Abramowitz & Stegun 7.1.26 erf GELU (4.77e-7 max FP32 err)
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace six_norm_gemm {
using namespace nvinfer1;

__device__ __forceinline__ float exact_gelu(float x) {
    // Single-EX2 GELU approximation (max abs err 3.11e-7, 1 MUFU.EX2, 0 reciprocal; A&S on sm_80/86/89 for 0 spill at REG:64)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    float const z = x * 0.7071067811865475f;
    float const az = fabsf(z);
    float const t = 1.0f / fmaf(0.3275911f, az, 1.0f);
    float const poly = t * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    float const e = fmaf(-poly, exp2f(-1.4426950408889634f * az * az), 1.0f);
    return 0.5f * x * (1.0f + copysignf(e, z));
#else
    float const a = fminf(fabsf(x), 8.0f);
    float const p = fmaf(a, fmaf(a, fmaf(a, fmaf(a, fmaf(a, -0.000029923910915f, 0.00073987222277f), -0.0079774577171f), 0.053238179535f), 0.45891568065f), 1.1511471272f);
    return fmaf(-0.5f * a, exp2f(-a * p), fmaxf(x, 0.0f));
#endif
}
__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void mma_m16n8k16_f16(
    unsigned& d0, unsigned& d1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned c0, unsigned c1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
#else
    unsigned t0, t1;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                 : "=r"(t0), "=r"(t1)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(c0), "r"(c1));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a2), "r"(a3), "r"(b1), "r"(t0), "r"(t1));
#endif
}
__device__ __forceinline__ void cp_async_16_cg(void* smem_ptr, void const* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
#endif
}
__device__ __forceinline__ void cp_async_16_ca(void* smem_ptr, void const* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}
template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}
__device__ __forceinline__ int swz128(int r, int c8) { return c8 ^ (r & 7); }
__device__ __forceinline__ int proj_inter_col(int row, int col) { return col ^ ((row & 1) << 5); }
__device__ __forceinline__ size_t qk_off_packed(int r, int c) {
    return (static_cast<size_t>(r >> 3) * 1536)
         + (static_cast<size_t>(c >> 3) * 64)
         + ((r & 7) * 8)
         + (c & 7);
}
__device__ __forceinline__ size_t vg_off_packed(int M, int r, int c) {
    return static_cast<size_t>(M) * 192 + static_cast<size_t>(r) * 256 + (c - 192);
}

__device__ __forceinline__ int swz64(int r, int c8)  { return c8 ^ (r & 7); }

__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}
__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y));
#else
    *reinterpret_cast<uint2*>(ptr) = v;
#endif
}
__device__ __forceinline__ uint2 ld_u2_cs(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<uint2 const*>(ptr));
#endif
}

__device__ __forceinline__ __half2 h2bits(unsigned v) {
    return __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(v)),
        __ushort_as_half(static_cast<unsigned short>(v >> 16)));
}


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
template<bool DO_GELU>
__device__ __forceinline__ unsigned apply_bias_act_h2(unsigned v_u, __half2 bias) {
    if constexpr (!DO_GELU) {
        __half2 vh = *reinterpret_cast<__half2*>(&v_u);
        __half2 r = __hadd2(vh, bias);
        return *reinterpret_cast<unsigned*>(&r);
    } else {
        float2 vf = __half22float2(*reinterpret_cast<__half2*>(&v_u));
        float2 bf = __half22float2(bias);
        __half2 r = __floats2half2_rn(exact_gelu(vf.x + bf.x), exact_gelu(vf.y + bf.y));
        return *reinterpret_cast<unsigned*>(&r);
    }
}

template<int N_OUT, bool DO_GELU, bool FULL_TILE, bool PACK_QK = false, bool QK_NORM = false>
__device__ __forceinline__ void matmul_smY_shfl(
    __half (*smY)[128],
    __half (*smB)[64][64],
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half* __restrict__ OUT,
    int m0, int M, int tid, int wm, int wn, int lane) {
    constexpr int NT = N_OUT / 64;
    int const group = lane >> 2;
    int const t4 = lane & 3;
    int const gr0 = m0 + wm * 16 + group;
    int const gr1 = gr0 + 8;

    auto load_w = [&](int nt_idx, int ks, int st) FR_LAMBDA_INLINE {
        int const n_base = nt_idx * 64;
        int const k_off = ks * 64;
        #pragma unroll
        for (int it = 0; it < 1; ++it) {
            int const u4 = tid + it * 512;
            int const r = u4 >> 3, c8 = u4 & 7;
            cp_async_16_cg(&smB[st][r][swz64(r, c8) * 8], W + static_cast<size_t>(n_base + r) * 128 + k_off + c8 * 8);
        }
        cp_async_commit();
    };

    bool const is_gate = (t4 == 3);
    uint4* qkn_dst0 = nullptr;
    int qkn_dn = 0, qkn_dr = 0;
    if constexpr (QK_NORM && PACK_QK && FULL_TILE) {
        size_t const qbase_u4 = static_cast<size_t>(gr0 >> 3) * 192u + static_cast<size_t>(3 * wn + t4) * 8u + static_cast<size_t>(gr0 & 7);
        size_t const gbase_u4 = static_cast<size_t>(M) * 24u + static_cast<size_t>(gr0) * 32u + static_cast<size_t>(16 + wn);
        qkn_dst0 = reinterpret_cast<uint4*>(OUT) + (is_gate ? gbase_u4 : qbase_u4);
        qkn_dn   = is_gate ? 2 : 48;
        qkn_dr   = is_gate ? 256 : 192;
    }

    #pragma unroll (QK_NORM && !FULL_TILE ? 1 : 7)
    for (int nt = 0; nt < NT; ++nt) {
        unsigned acc0[4] = {0u, 0u, 0u, 0u};
        unsigned acc1[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15);
            int const ac8 = kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                constexpr bool USE_CONTIG_B = true;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                constexpr bool USE_CONTIG_B = (N_OUT == 448 || N_OUT == 384);
#else
                constexpr bool USE_CONTIG_B = false;
#endif
                if constexpr (USE_CONTIG_B) {
                    int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                    int const bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[nj2*2+0], acc1[nj2*2+0]);
                    mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
                } else {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[nj2*2+0], acc1[nj2*2+0]);
                    mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
                }
            }
        }
        cp_async_wait<0>();
        __syncthreads();
        if (nt + 1 < NT) load_w(nt + 1, 0, 0);

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15);
            int const ac8 = 8 + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                constexpr bool USE_CONTIG_B = true;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                constexpr bool USE_CONTIG_B = (N_OUT == 448 || N_OUT == 384);
#else
                constexpr bool USE_CONTIG_B = false;
#endif
                if constexpr (USE_CONTIG_B) {
                    int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                    int const bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[nj2*2+0], acc1[nj2*2+0]);
                    mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
                } else {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[nj2*2+0], acc1[nj2*2+0]);
                    mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
                }
            }
        }

        int const n_col = nt * 64 + wn * 32;
        int const b_col = n_col + t4 * 8;
#if __CUDA_ARCH__ >= 800
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + b_col));
        __half2 const bh0 = *reinterpret_cast<__half2 const*>(&bv.x);
        __half2 const bh1 = *reinterpret_cast<__half2 const*>(&bv.y);
        __half2 const bh2 = *reinterpret_cast<__half2 const*>(&bv.z);
        __half2 const bh3 = *reinterpret_cast<__half2 const*>(&bv.w);
#else
        uint2 const bv0 = __ldg(reinterpret_cast<uint2 const*>(B + b_col));
        uint2 const bv1 = __ldg(reinterpret_cast<uint2 const*>(B + b_col + 4));
        __half2 const bh0 = *reinterpret_cast<__half2 const*>(&bv0.x);
        __half2 const bh1 = *reinterpret_cast<__half2 const*>(&bv0.y);
        __half2 const bh2 = *reinterpret_cast<__half2 const*>(&bv1.x);
        __half2 const bh3 = *reinterpret_cast<__half2 const*>(&bv1.y);
#endif
        acc0[0] = apply_bias_act_h2<DO_GELU>(acc0[0], bh0);
        acc0[1] = apply_bias_act_h2<DO_GELU>(acc0[1], bh1);
        acc0[2] = apply_bias_act_h2<DO_GELU>(acc0[2], bh2);
        acc0[3] = apply_bias_act_h2<DO_GELU>(acc0[3], bh3);
        acc1[0] = apply_bias_act_h2<DO_GELU>(acc1[0], bh0);
        acc1[1] = apply_bias_act_h2<DO_GELU>(acc1[1], bh1);
        acc1[2] = apply_bias_act_h2<DO_GELU>(acc1[2], bh2);
        acc1[3] = apply_bias_act_h2<DO_GELU>(acc1[3], bh3);

        if constexpr (QK_NORM) {
            if (nt < 4) {
                auto norm_row = [&](unsigned const (&acc)[4]) FR_LAMBDA_INLINE -> uint4 {
                    float2 const f0 = __half22float2(h2bits(acc[0]));
                    float2 const f1 = __half22float2(h2bits(acc[1]));
                    float2 const f2 = __half22float2(h2bits(acc[2]));
                    float2 const f3 = __half22float2(h2bits(acc[3]));
                    float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, 0.0f));
                    sq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq));
                    sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq));
                    sq = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq));
                    sq = is_gate ? 0.0f : sq;
                    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
                    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
                    float const inv = 1.4142135623730951f * rsqrtf(fmaf(sq, 1.0f / 24.0f, 1.0f));
                    __half2 const h0 = __floats2half2_rn(f0.x * inv, f0.y * inv);
                    __half2 const h1 = __floats2half2_rn(f1.x * inv, f1.y * inv);
                    __half2 const h2 = __floats2half2_rn(f2.x * inv, f2.y * inv);
                    __half2 const h3 = __floats2half2_rn(f3.x * inv, f3.y * inv);
                    unsigned const n0 = *reinterpret_cast<unsigned const*>(&h0);
                    unsigned const n1 = *reinterpret_cast<unsigned const*>(&h1);
                    unsigned const n2 = *reinterpret_cast<unsigned const*>(&h2);
                    unsigned const n3 = *reinterpret_cast<unsigned const*>(&h3);
                    return make_uint4(
                        is_gate ? acc[0] : n0,
                        is_gate ? acc[1] : n1,
                        is_gate ? acc[2] : n2,
                        is_gate ? acc[3] : n3);
                };
                if constexpr (PACK_QK && FULL_TILE) {
                    uint4 const u0 = norm_row(acc0);
                    st_u4_cs(qkn_dst0 + static_cast<size_t>(nt) * qkn_dn, u0);
                    uint4 const u1 = norm_row(acc1);
                    st_u4_cs(qkn_dst0 + static_cast<size_t>(nt) * qkn_dn + qkn_dr, u1);
                } else {
                    int const head = nt * 2 + wn;
                    auto store_row = [&](uint4 const u, int gr) FR_LAMBDA_INLINE {
                        if (FULL_TILE || gr < M) {
                            if (!is_gate) {
                                int const qk_col = head * 24 + t4 * 8;
                                if constexpr (PACK_QK) st_u4_cs(OUT + qk_off_packed(gr, qk_col), u);
                                else *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr) * N_OUT + qk_col) = u;
                            } else {
                                int const g_col = 320 + head * 8;
                                if constexpr (PACK_QK) st_u4_cs(OUT + vg_off_packed(M, gr, g_col), u);
                                else *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr) * N_OUT + g_col) = u;
                            }
                        }
                    };
                    store_row(norm_row(acc0), gr0);
                    store_row(norm_row(acc1), gr1);
                }
            } else {
                uint4 const u0 = make_uint4(acc0[0], acc0[1], acc0[2], acc0[3]);
                uint4 const u1 = make_uint4(acc1[0], acc1[1], acc1[2], acc1[3]);
                int const dst_col = ((nt < 6) ? (n_col - 64) : n_col) + t4 * 8;
                if constexpr (PACK_QK) {
                    if (FULL_TILE || gr0 < M) st_u4_cs(OUT + vg_off_packed(M, gr0, dst_col), u0);
                    if (FULL_TILE || gr1 < M) st_u4_cs(OUT + vg_off_packed(M, gr1, dst_col), u1);
                } else {
                    if (FULL_TILE || gr0 < M) *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr0) * N_OUT + dst_col) = u0;
                    if (FULL_TILE || gr1 < M) *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr1) * N_OUT + dst_col) = u1;
                }
            }
        } else {
            uint4 const u0 = make_uint4(acc0[0], acc0[1], acc0[2], acc0[3]);
            uint4 const u1 = make_uint4(acc1[0], acc1[1], acc1[2], acc1[3]);
            int const out_col = n_col + t4 * 8;
            if constexpr (PACK_QK) {
                if (nt < 3) {
                    if (FULL_TILE || gr0 < M) st_u4_cs(OUT + qk_off_packed(gr0, out_col), u0);
                    if (FULL_TILE || gr1 < M) st_u4_cs(OUT + qk_off_packed(gr1, out_col), u1);
                } else {
                    if (FULL_TILE || gr0 < M) st_u4_cs(OUT + vg_off_packed(M, gr0, out_col), u0);
                    if (FULL_TILE || gr1 < M) st_u4_cs(OUT + vg_off_packed(M, gr1, out_col), u1);
                }
            } else {
                if (FULL_TILE || gr0 < M) *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr0) * N_OUT + out_col) = u0;
                if (FULL_TILE || gr1 < M) *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr1) * N_OUT + out_col) = u1;
            }
        }

        if (nt + 1 < NT) {
            cp_async_wait<0>();
            __syncthreads();
            load_w(nt + 1, 1, 1);
        }
    }
}
template<int N_OUT, bool DO_GELU, bool FULL_TILE, bool PACK_QK = false, bool QK_NORM = false>
__global__ __launch_bounds__(512, 2)
void norm_gemm_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half* __restrict__ OUT,
    int M) {
    extern __shared__ char sm_raw[];
    __half (*smY)[128] = reinterpret_cast<__half (*)[128]>(sm_raw);
    __half (*smB)[64][64] = reinterpret_cast<__half (*)[64][64]>(sm_raw + 32768);

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const m0 = blockIdx.x * 128;
    if (!FULL_TILE && m0 >= M) return;

    #pragma unroll
    for (int it = 0; it < 1; ++it) {
        int const u4 = tid + it * 512;
        int const r = u4 >> 3, c8 = u4 & 7;
        cp_async_16_cg(&smB[0][r][swz64(r, c8) * 8], W + static_cast<size_t>(r) * 128 + c8 * 8);
    }
    cp_async_commit();
    #pragma unroll
    for (int it = 0; it < 1; ++it) {
        int const u4 = tid + it * 512;
        int const r = u4 >> 3, c8 = u4 & 7;
        cp_async_16_cg(&smB[1][r][swz64(r, c8) * 8], W + static_cast<size_t>(r) * 128 + 64 + c8 * 8);
    }
    cp_async_commit();

    {
        int const j = lane & 15, hw = lane >> 4;
        uint2 const lw_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j);
        uint2 const lb_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j);
        uint2 const lw_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j + 16);
        uint2 const lb_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j + 16);
        float2 const lw0 = __half22float2(h2bits(lw_u0.x)), lw1 = __half22float2(h2bits(lw_u0.y));
        float2 const lb0 = __half22float2(h2bits(lb_u0.x)), lb1 = __half22float2(h2bits(lb_u0.y));
        float2 const lw2 = __half22float2(h2bits(lw_u1.x)), lw3 = __half22float2(h2bits(lw_u1.y));
        float2 const lb2 = __half22float2(h2bits(lb_u1.x)), lb3 = __half22float2(h2bits(lb_u1.y));
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw;
            int const gr = m0 + r;
            float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
            if (FULL_TILE || gr < M) {
                uint2 const* xp = reinterpret_cast<uint2 const*>(X + static_cast<size_t>(gr) * 128);
                uint2 const xu0 = __ldg(xp + j);
                uint2 const xu1 = __ldg(xp + j + 16);
                float2 const x0 = __half22float2(h2bits(xu0.x)), x1 = __half22float2(h2bits(xu0.y));
                float2 const z0 = __half22float2(h2bits(xu1.x)), z1 = __half22float2(h2bits(xu1.y));
                f0 = x0.x; f1 = x0.y; f2 = x1.x; f3 = x1.y;
                g0 = z0.x; g1 = z0.y; g2 = z1.x; g3 = z1.y;
            }
            float const s0 = f0 + f1 + f2 + f3;
            float const s1 = g0 + g1 + g2 + g3;
            float sum = __fadd_rn(s0, s1);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.0f / 128.0f);
            float const d0 = f0 - mean, d1 = f1 - mean, d2 = f2 - mean, d3 = f3 - mean;
            float const e0 = g0 - mean, e1 = g1 - mean, e2 = g2 - mean, e3 = g3 - mean;
            float const sq0 = d0*d0 + d1*d1 + d2*d2 + d3*d3;
            float const sq1 = e0*e0 + e1*e1 + e2*e2 + e3*e3;
            float sq = __fadd_rn(sq0, sq1);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);

            uint2 y_u0;
            reinterpret_cast<__half2*>(&y_u0)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
            reinterpret_cast<__half2*>(&y_u0)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
            int const c8_0 = swz128(r, j >> 1);
            *reinterpret_cast<uint2*>(&smY[r][c8_0 * 8 + (j & 1) * 4]) = y_u0;

            uint2 y_u1;
            reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
            reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));
            int const c8_1 = swz128(r, (j + 16) >> 1);
            *reinterpret_cast<uint2*>(&smY[r][c8_1 * 8 + (j & 1) * 4]) = y_u1;
        }
    }
    cp_async_wait<1>();
    __syncthreads();

    matmul_smY_shfl<N_OUT, DO_GELU, FULL_TILE, PACK_QK, QK_NORM>(smY, smB, W, B, OUT, m0, M, tid, wm, wn, lane);
}
}
namespace drft {
struct NormQKV {
    static constexpr char const* name="Six_NormQKV";
    static constexpr int inputs=5,outChannels=384;
    static constexpr size_t bytes=0;
    static DataType dtype(int){return DataType::kHALF;}
    static bool shape(int i,Dims const& d){
        if(i==0)return ChannelMerge::shape(0,d);
        if(i==3)return d.nbDims==2 && d.d[0]==384 && d.d[1]==128;
        return d.nbDims==1 && d.d[0]==(i==4?384:128);
    }
    static int run(void const* const* p,void* out,void*,cudaStream_t s){
        auto h=[=](int j){return static_cast<half const*>(p[j]);};
        six_norm_gemm::norm_gemm_kernel<384,false,true><<<648,512,49152,s>>>(h(0),h(1),h(2),h(3),h(4),static_cast<half*>(out),N);
        return cudaPeekAtLastError()!=cudaSuccess;
    }
};
template<> inline int initialize<NormQKV>(){
    return cudaFuncSetAttribute(six_norm_gemm::norm_gemm_kernel<384,false,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,49152)==cudaSuccess?0:1;
}
}
