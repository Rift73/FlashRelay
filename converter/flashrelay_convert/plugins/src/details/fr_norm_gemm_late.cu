#define FR_IET_PAIR_V 0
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

namespace lg_norm_gemm {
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
    return static_cast<size_t>(M) * 192 + static_cast<size_t>(r) * 128 + (c - 192);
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

template<int N_OUT, bool DO_GELU, bool FULL_TILE, bool PACK_QK = false, bool QK_NORM = false, bool RAW_QK = false>
__device__ __forceinline__ void matmul_smY_shfl(
    __half (*smY)[128],
    __half (*smB)[64][64],
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half* __restrict__ OUT,
    int m0, int M, int tid, int wm, int wn, int lane) {
    constexpr int NT = QK_NORM ? 5 : N_OUT / 64;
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
        size_t const gbase_u4 = static_cast<size_t>(M) * 24u + static_cast<size_t>(gr0) * 16u + static_cast<size_t>(wn);
        qkn_dst0 = reinterpret_cast<uint4*>(OUT) + (is_gate ? gbase_u4 : qbase_u4);
        qkn_dn   = is_gate ? 2 : 48;
        qkn_dr   = is_gate ? 128 : 192;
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
                constexpr bool USE_CONTIG_B = (N_OUT == 448);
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
                constexpr bool USE_CONTIG_B = (N_OUT == 448);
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
                    if constexpr(RAW_QK) return make_uint4(acc[0],acc[1],acc[2],acc[3]);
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
                int const dst_col = n_col + t4 * 8;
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


__device__ __forceinline__ int swz32_ng(int r, int c8) { return c8 ^ ((r >> 1) & 3); }


#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ unsigned ngn_ex2_f16x2(unsigned x) { unsigned y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }
__device__ __forceinline__ unsigned ngn_max_f16x2(unsigned a, unsigned b) { unsigned y; asm("max.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y; }
__device__ __forceinline__ unsigned ngn_sub_f16x2(unsigned a, unsigned b) { unsigned y; asm("sub.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y; }
__device__ __forceinline__ unsigned ngn_mul_f16x2(unsigned a, unsigned b) { unsigned y; asm("mul.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y; }
__device__ __forceinline__ void ngn_ldmatrix_x4_trans(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
#endif

#include "duo.cuh"
#include "dualwindow_gate.cuh"

template<int SHIFT>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
__global__ __launch_bounds__(256, 3)
#else
__global__ __launch_bounds__(256, 2)
#endif
void norm_gemm_near2_fused_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half const* __restrict__ pq_n,
    __half const* __restrict__ pk_n,
    __half* __restrict__ QKVG_far,
    __half* __restrict__ O_out,
    int H, int W_img) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
    union SmUnion {
        struct {
            __half smY[64][128];
            union {
                __half w128[2][128][32];
                __half w64[2][64][64];
            } w;
        } p1;
        struct {
            __half sm_q[2][64][32];
            __half sm_k[2][64][32];
            __half sm_v[2][64][32];
            __half sm_g[2][64][32];
        } p2;
    };
    __shared__ __align__(128) SmUnion sm;
    __shared__ int sm_py[8];
    __shared__ int sm_px[8];

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 2, wn = warp & 3; // 2x4 warps -> 32x32 per warp for BN128!
    int const group = lane >> 2, t4 = lane & 3;

    int const nw = (W_img + SHIFT + 7) >> 3;
    int const bid = static_cast<int>(blockIdx.x);
    int const origin_y = (bid / nw) * 8 - SHIFT;
    int const origin_x = (bid % nw) * 8 - SHIFT;
    bool const interior = (origin_y >= 0 && origin_y + 8 <= H && origin_x >= 0 && origin_x + 8 <= W_img);

    if (!interior && tid < 8) {
        int const nh = (H + SHIFT + 7) >> 3;
        int const pb = nh * 8 - H - SHIFT;
        int const pr = nw * 8 - W_img - SHIFT;
        sm_py[tid] = fr_mirror_idx_pad(origin_y + tid, H, SHIFT, pb) * W_img;
        sm_px[tid] = fr_mirror_idx_pad(origin_x + tid, W_img, SHIFT, pr);
    }

    auto load_w128 = [&](int n0, int n1, int n2, int n3, int ks, int st) FR_LAMBDA_INLINE {
        int const r0w = tid >> 2, c8 = tid & 3;
        int const src0 = (r0w < 32) ? (n0 + r0w) : (n1 + r0w - 32);
        int const src1 = (r0w < 32) ? (n2 + r0w) : (n3 + r0w - 32);
        cp_async_16_cg(&sm.p1.w.w128[st][r0w][swz32_ng(r0w, c8) * 8],
                       W + static_cast<size_t>(src0) * 128 + ks * 32 + c8 * 8);
        cp_async_16_cg(&sm.p1.w.w128[st][64 + r0w][swz32_ng(64 + r0w, c8) * 8],
                       W + static_cast<size_t>(src1) * 128 + ks * 32 + c8 * 8);
        cp_async_commit();
    };
    auto load_w64 = [&](int n0, int n1, int ks, int st) FR_LAMBDA_INLINE {
        int const r = tid >> 3, c8 = tid & 7;
        cp_async_16_cg(&sm.p1.w.w64[st][r][swz64(r, c8) * 8],
                       W + static_cast<size_t>(n0 + r) * 128 + ks * 64 + c8 * 8);
        cp_async_16_cg(&sm.p1.w.w64[st][32 + r][swz64(32 + r, c8) * 8],
                       W + static_cast<size_t>(n1 + r) * 128 + ks * 64 + c8 * 8);
        cp_async_commit();
    };

    load_w128(256, 288, 384, 416, 0, 0);
    load_w128(256, 288, 384, 416, 1, 1);
    if (!interior) __syncthreads();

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
        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw;
            int const mp = interior ? ((origin_y + (r >> 3)) * W_img + (origin_x + (r & 7)))
                                    : (sm_py[r >> 3] + sm_px[r & 7]);
            uint2 const* xp = reinterpret_cast<uint2 const*>(X + static_cast<size_t>(mp) * 128);
            uint2 const xu0 = ld_u2_cs(xp + j), xu1 = ld_u2_cs(xp + j + 16);
            float2 const x0 = __half22float2(h2bits(xu0.x)), x1 = __half22float2(h2bits(xu0.y));
            float2 const z0 = __half22float2(h2bits(xu1.x)), z1 = __half22float2(h2bits(xu1.y));
            float sum = __fadd_rn(x0.x + x0.y + x1.x + x1.y, z0.x + z0.y + z1.x + z1.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.0f / 128.0f);
            float const d0 = x0.x - mean, d1 = x0.y - mean, d2 = x1.x - mean, d3 = x1.y - mean;
            float const e0 = z0.x - mean, e1 = z0.y - mean, e2 = z1.x - mean, e3 = z1.y - mean;
            float sq = __fadd_rn(d0*d0 + d1*d1 + d2*d2 + d3*d3, e0*e0 + e1*e1 + e2*e2 + e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            uint2 y_u0, y_u1;
            reinterpret_cast<__half2*>(&y_u0)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
            reinterpret_cast<__half2*>(&y_u0)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
            reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
            reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));
            *reinterpret_cast<uint2*>(&sm.p1.smY[r][swz128(r, j >> 1) * 8 + (j & 1) * 4]) = y_u0;
            *reinterpret_cast<uint2*>(&sm.p1.smY[r][swz128(r, (j + 16) >> 1) * 8 + (j & 1) * 4]) = y_u1;
        }
    }
    cp_async_wait<1>();
    __syncthreads();

    auto mma_n128_step = [&](unsigned acc0[8], unsigned acc1[8], int ks, int st) FR_LAMBDA_INLINE {
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const ar = wm * 32 + mi * 16 + (lane & 15), ac8 = ks * 4 + kh * 2 + (lane >> 4);
                ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p1.smY[ar][swz128(ar, ac8) * 8]);
            }
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                unsigned b0, b1, b2, b3;
#if (__CUDA_ARCH__ < 1200)
                int const br = wn * 32 + nj * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &sm.p1.w.w128[st][br][swz32_ng(br, bc8) * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int const idx = mi * 4 + nj * 2;
                    mma_m16n8k16_f16(acc0[idx+0], acc1[idx+0], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, acc0[idx+0], acc1[idx+0]);
                    mma_m16n8k16_f16(acc0[idx+1], acc1[idx+1], a0[mi], a1[mi], a2[mi], a3[mi], b2, b3, acc0[idx+1], acc1[idx+1]);
                }
#else
                int const br = wn * 32 + nj * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(b0, b1, b2, b3, &sm.p1.w.w128[st][br][swz32_ng(br, bc8) * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int const idx = mi * 4 + nj * 2;
                    mma_m16n8k16_f16(acc0[idx+0], acc1[idx+0], a0[mi], a1[mi], a2[mi], a3[mi], b0, b2, acc0[idx+0], acc1[idx+0]);
                    mma_m16n8k16_f16(acc0[idx+1], acc1[idx+1], a0[mi], a1[mi], a2[mi], a3[mi], b1, b3, acc0[idx+1], acc1[idx+1]);
                }
#endif
            }
        }
    };

    // Contraction 0: N128 {256, 288, 384, 416} -> Far V & Far G
    {
        unsigned acc0[8] = {}, acc1[8] = {};
        mma_n128_step(acc0, acc1, 0, 0); cp_async_wait<0>(); __syncthreads(); load_w128(256, 288, 384, 416, 2, 0);
        mma_n128_step(acc0, acc1, 1, 1); cp_async_wait<0>(); __syncthreads(); load_w128(256, 288, 384, 416, 3, 1);
        mma_n128_step(acc0, acc1, 2, 0); cp_async_wait<0>(); __syncthreads(); load_w64(64, 160, 0, 0);
        mma_n128_step(acc0, acc1, 3, 1);
        int const out_col = (wn == 0 ? 256 : (wn == 1 ? 288 : (wn == 2 ? 384 : 416))) + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + out_col));
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const r0 = wm * 32 + mi * 16 + group, r1 = r0 + 8;
            int const ry0 = origin_y + (r0 >> 3), rx0 = origin_x + (r0 & 7);
            int const ry1 = origin_y + (r1 >> 3), rx1 = origin_x + (r1 & 7);
            uint4 const u0 = make_uint4(apply_bias_act_h2<false>(acc0[mi*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc0[mi*4+1], h2bits(bv.y)),
                                        apply_bias_act_h2<false>(acc0[mi*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc0[mi*4+3], h2bits(bv.w)));
            uint4 const u1 = make_uint4(apply_bias_act_h2<false>(acc1[mi*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc1[mi*4+1], h2bits(bv.y)),
                                        apply_bias_act_h2<false>(acc1[mi*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc1[mi*4+3], h2bits(bv.w)));
            int const M_c0 = H * W_img;
            if (interior || (ry0 >= 0 && ry0 < H && rx0 >= 0 && rx0 < W_img)) st_u4_cs(QKVG_far + vg_off_packed(M_c0, ry0 * W_img + rx0, out_col), u0);
            if (interior || (ry1 >= 0 && ry1 < H && rx1 >= 0 && rx1 < W_img)) st_u4_cs(QKVG_far + vg_off_packed(M_c0, ry1 * W_img + rx1, out_col), u1);
        }
        cp_async_wait<0>(); __syncthreads();
        load_w64(64, 160, 1, 1);
    }

    // Contraction 1: N64 {64, 160} -> Far Q[24..47] & Far K[24..47] (4x2 warps, BK64)
    {
        int const wm2 = warp >> 1, wn2 = warp & 1;
        unsigned a0[4] = {}, a1[4] = {};
        auto mma_n64_half = [&](int st) FR_LAMBDA_INLINE {
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned ma0, ma1, ma2, ma3;
                int const ar = wm2 * 16 + (lane & 15), ac8 = st * 8 + kh * 2 + (lane >> 4);
                ldmatrix_x4(ma0, ma1, ma2, ma3, &sm.p1.smY[ar][swz128(ar, ac8) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    unsigned mb0, mb1, mb2, mb3;
#if (__CUDA_ARCH__ < 1200)
                    int const br = wn2 * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(mb0, mb1, mb2, mb3, &sm.p1.w.w64[st][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(a0[nj2*2+0], a1[nj2*2+0], ma0, ma1, ma2, ma3, mb0, mb1, a0[nj2*2+0], a1[nj2*2+0]);
                    mma_m16n8k16_f16(a0[nj2*2+1], a1[nj2*2+1], ma0, ma1, ma2, ma3, mb2, mb3, a0[nj2*2+1], a1[nj2*2+1]);
#else
                    int const br = wn2 * 32 + nj2 * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(mb0, mb1, mb2, mb3, &sm.p1.w.w64[st][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(a0[nj2*2+0], a1[nj2*2+0], ma0, ma1, ma2, ma3, mb0, mb2, a0[nj2*2+0], a1[nj2*2+0]);
                    mma_m16n8k16_f16(a0[nj2*2+1], a1[nj2*2+1], ma0, ma1, ma2, ma3, mb1, mb3, a0[nj2*2+1], a1[nj2*2+1]);
#endif
                }
            }
        };
        mma_n64_half(0); cp_async_wait<0>(); __syncthreads(); load_w128(0, 32, 96, 128, 0, 0);
        mma_n64_half(1);
        int const out_col = (wn2 == 0 ? 64 : 160) + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + out_col));
        int const r0 = wm2 * 16 + group, r1 = r0 + 8;
        int const ry0 = origin_y + (r0 >> 3), rx0 = origin_x + (r0 & 7);
        int const ry1 = origin_y + (r1 >> 3), rx1 = origin_x + (r1 & 7);
        uint4 const u0 = make_uint4(apply_bias_act_h2<false>(a0[0], h2bits(bv.x)), apply_bias_act_h2<false>(a0[1], h2bits(bv.y)),
                                    apply_bias_act_h2<false>(a0[2], h2bits(bv.z)), apply_bias_act_h2<false>(a0[3], h2bits(bv.w)));
        uint4 const u1 = make_uint4(apply_bias_act_h2<false>(a1[0], h2bits(bv.x)), apply_bias_act_h2<false>(a1[1], h2bits(bv.y)),
                                    apply_bias_act_h2<false>(a1[2], h2bits(bv.z)), apply_bias_act_h2<false>(a1[3], h2bits(bv.w)));
        if (interior || (ry0 >= 0 && ry0 < H && rx0 >= 0 && rx0 < W_img)) st_u4_cs(QKVG_far + qk_off_packed(ry0 * W_img + rx0, out_col), u0);
        if (interior || (ry1 >= 0 && ry1 < H && rx1 >= 0 && rx1 < W_img)) st_u4_cs(QKVG_far + qk_off_packed(ry1 * W_img + rx1, out_col), u1);
        cp_async_wait<0>(); __syncthreads();
        load_w128(0, 32, 96, 128, 1, 1);
    }

    // Contraction 2: N128 {0, 32, 96, 128} -> Mixed Near+Far Q & K (retain 16 regs qk_h[4]!)
    uint4 qk_h[4];
    {
        unsigned acc0[8] = {}, acc1[8] = {};
        mma_n128_step(acc0, acc1, 0, 0); cp_async_wait<0>(); __syncthreads(); load_w128(0, 32, 96, 128, 2, 0);
        mma_n128_step(acc0, acc1, 1, 1); cp_async_wait<0>(); __syncthreads(); load_w128(0, 32, 96, 128, 3, 1);
        mma_n128_step(acc0, acc1, 2, 0); cp_async_wait<0>(); __syncthreads(); load_w128(192, 224, 320, 352, 0, 0);
        mma_n128_step(acc0, acc1, 3, 1);
        int const out_col = (wn == 0 ? 0 : (wn == 1 ? 32 : (wn == 2 ? 96 : 128))) + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + out_col));
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            qk_h[mi*2+0] = make_uint4(apply_bias_act_h2<false>(acc0[mi*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc0[mi*4+1], h2bits(bv.y)),
                                      apply_bias_act_h2<false>(acc0[mi*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc0[mi*4+3], h2bits(bv.w)));
            qk_h[mi*2+1] = make_uint4(apply_bias_act_h2<false>(acc1[mi*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc1[mi*4+1], h2bits(bv.y)),
                                      apply_bias_act_h2<false>(acc1[mi*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc1[mi*4+3], h2bits(bv.w)));
            if ((wn == 1 || wn == 3) && t4 >= 2) {
                int const r0 = wm * 32 + mi * 16 + group, r1 = r0 + 8;
                int const ry0 = origin_y + (r0 >> 3), rx0 = origin_x + (r0 & 7);
                int const ry1 = origin_y + (r1 >> 3), rx1 = origin_x + (r1 & 7);
                if (interior || (ry0 >= 0 && ry0 < H && rx0 >= 0 && rx0 < W_img)) st_u4_cs(QKVG_far + qk_off_packed(ry0 * W_img + rx0, out_col), qk_h[mi*2+0]);
                if (interior || (ry1 >= 0 && ry1 < H && rx1 >= 0 && rx1 < W_img)) st_u4_cs(QKVG_far + qk_off_packed(ry1 * W_img + rx1, out_col), qk_h[mi*2+1]);
            }
        }
        cp_async_wait<0>(); __syncthreads();
        load_w128(192, 224, 320, 352, 1, 1);
    }

    // Contraction 3: N128 {192, 224, 320, 352} -> Near V & Near G (write directly to sm.p2 without extra vg_h[4]!)
    {
        auto mma_n128_c3 = [&](unsigned acc0[8], unsigned acc1[8], int ks, int st) FR_LAMBDA_INLINE {
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    unsigned a0, a1, a2, a3;
                    int const ar = wm * 32 + mi * 16 + (lane & 15), ac8 = ks * 4 + kh * 2 + (lane >> 4);
                    ldmatrix_x4(a0, a1, a2, a3, &sm.p1.smY[ar][swz128(ar, ac8) * 8]);
                    #pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        unsigned b0, b1, b2, b3;
                        int const idx = mi * 4 + nj * 2;
#if (__CUDA_ARCH__ < 1200)
                        int const br = wn * 32 + nj * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                        ldmatrix_x4(b0, b1, b2, b3, &sm.p1.w.w128[st][br][swz32_ng(br, bc8) * 8]);
                        mma_m16n8k16_f16(acc0[idx+0], acc1[idx+0], a0, a1, a2, a3, b0, b1, acc0[idx+0], acc1[idx+0]);
                        mma_m16n8k16_f16(acc0[idx+1], acc1[idx+1], a0, a1, a2, a3, b2, b3, acc0[idx+1], acc1[idx+1]);
#else
                        int const br = wn * 32 + nj * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                        ldmatrix_x4(b0, b1, b2, b3, &sm.p1.w.w128[st][br][swz32_ng(br, bc8) * 8]);
                        mma_m16n8k16_f16(acc0[idx+0], acc1[idx+0], a0, a1, a2, a3, b0, b2, acc0[idx+0], acc1[idx+0]);
                        mma_m16n8k16_f16(acc0[idx+1], acc1[idx+1], a0, a1, a2, a3, b1, b3, acc0[idx+1], acc1[idx+1]);
#endif
                    }
                }
            }
        };
        unsigned acc0[8] = {}, acc1[8] = {};
        mma_n128_c3(acc0, acc1, 0, 0); cp_async_wait<0>(); __syncthreads(); load_w128(192, 224, 320, 352, 2, 0);
        mma_n128_c3(acc0, acc1, 1, 1); cp_async_wait<0>(); __syncthreads(); load_w128(192, 224, 320, 352, 3, 1);
        mma_n128_c3(acc0, acc1, 2, 0); cp_async_wait<0>(); __syncthreads();
        mma_n128_c3(acc0, acc1, 3, 1);
        __syncthreads();

        int const out_col = (wn == 0 ? 192 : (wn == 1 ? 224 : (wn == 2 ? 320 : 352))) + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + out_col));
        int const slot = (wn & 1) * 4 + t4;
        int const qk_hi = (slot < 3) ? 0 : ((slot < 6) ? 1 : (slot - 6));
        int const qk_c  = (slot < 3) ? slot : ((slot < 6) ? (slot - 3) : 3);
        __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
        unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const r0 = wm * 32 + mi * 16 + group, r1 = r0 + 8;
            uint4 const vg0 = make_uint4(apply_bias_act_h2<false>(acc0[mi*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc0[mi*4+1], h2bits(bv.y)),
                                         apply_bias_act_h2<false>(acc0[mi*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc0[mi*4+3], h2bits(bv.w)));
            uint4 const vg1 = make_uint4(apply_bias_act_h2<false>(acc1[mi*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc1[mi*4+1], h2bits(bv.y)),
                                         apply_bias_act_h2<false>(acc1[mi*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc1[mi*4+3], h2bits(bv.w)));
            uint4 qkv0 = qk_h[mi*2+0], qkv1 = qk_h[mi*2+1];
            if (wn < 2) {
                if (slot >= 6) {
                    qkv0 = __ldg(reinterpret_cast<uint4 const*>(pq_n + (qk_hi * 64 + r0) * 8));
                    qkv1 = __ldg(reinterpret_cast<uint4 const*>(pq_n + (qk_hi * 64 + r1) * 8));
                }
                qkv0.x = ngn_mul_f16x2(qkv0.x, sc_u); qkv0.y = ngn_mul_f16x2(qkv0.y, sc_u);
                qkv0.z = ngn_mul_f16x2(qkv0.z, sc_u); qkv0.w = ngn_mul_f16x2(qkv0.w, sc_u);
                qkv1.x = ngn_mul_f16x2(qkv1.x, sc_u); qkv1.y = ngn_mul_f16x2(qkv1.y, sc_u);
                qkv1.z = ngn_mul_f16x2(qkv1.z, sc_u); qkv1.w = ngn_mul_f16x2(qkv1.w, sc_u);
                *reinterpret_cast<uint4*>(&sm.p2.sm_q[qk_hi][r0][swz32_ng(r0, qk_c) * 8]) = qkv0;
                *reinterpret_cast<uint4*>(&sm.p2.sm_q[qk_hi][r1][swz32_ng(r1, qk_c) * 8]) = qkv1;
                *reinterpret_cast<uint4*>(&sm.p2.sm_v[wn][r0][swz32_ng(r0, t4) * 8])      = vg0;
                *reinterpret_cast<uint4*>(&sm.p2.sm_v[wn][r1][swz32_ng(r1, t4) * 8])      = vg1;
            } else {
                if (slot >= 6) {
                    qkv0 = __ldg(reinterpret_cast<uint4 const*>(pk_n + (qk_hi * 64 + r0) * 8));
                    qkv1 = __ldg(reinterpret_cast<uint4 const*>(pk_n + (qk_hi * 64 + r1) * 8));
                }
                *reinterpret_cast<uint4*>(&sm.p2.sm_k[qk_hi][r0][swz32_ng(r0, qk_c) * 8]) = qkv0;
                *reinterpret_cast<uint4*>(&sm.p2.sm_k[qk_hi][r1][swz32_ng(r1, qk_c) * 8]) = qkv1;
                *reinterpret_cast<uint4*>(&sm.p2.sm_g[wn - 2][r0][t4 * 8])                = vg0;
                *reinterpret_cast<uint4*>(&sm.p2.sm_g[wn - 2][r1][t4 * 8])                = vg1;
            }
        }
    }
    __syncthreads();

    int const lhead = warp >> 2, qtile = warp & 3;
    int const m_base = qtile * 16;
    unsigned q_reg[2][4];
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        int const qrr = m_base + (lane & 15);
        ldmatrix_x4(q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3],
                    &sm.p2.sm_q[lhead][qrr][swz32_ng(qrr, kh * 2 + (lane >> 4)) * 8]);
    }
    unsigned sh0[8], sh1[8];
    unsigned m0_h = 0xfbffu | (0xfbffu << 16), m1_h = m0_h;
    #pragma unroll
    for (int nj2 = 0; nj2 < 4; ++nj2) {
        unsigned d0a = 0u, d1a = 0u, d0b = 0u, d1b = 0u;
        int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned k0, k1, k2, k3;
            int const kc8 = swz32_ng(kr, kh * 2 + ((lane >> 3) & 1));
            ldmatrix_x4(k0, k1, k2, k3, &sm.p2.sm_k[lhead][kr][kc8 * 8]);
            mma_m16n8k16_f16(d0a, d1a, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k1, d0a, d1a);
            mma_m16n8k16_f16(d0b, d1b, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k2, k3, d0b, d1b);
        }
        sh0[nj2 * 2 + 0] = d0a; sh1[nj2 * 2 + 0] = d1a;
        sh0[nj2 * 2 + 1] = d0b; sh1[nj2 * 2 + 1] = d1b;
        m0_h = ngn_max_f16x2(m0_h, ngn_max_f16x2(d0a, d0b));
        m1_h = ngn_max_f16x2(m1_h, ngn_max_f16x2(d1a, d1b));
    }
    unsigned pm = ngn_max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
    pm = ngn_max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
    pm = ngn_max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
    unsigned const mn0_u = __byte_perm(pm, 0u, 0x1010);
    unsigned const mn1_u = __byte_perm(pm, 0u, 0x3232);

    unsigned pv0[4] = {}, pv1[4] = {};
    __half2 sum0_h = __float2half2_rn(0.f), sum1_h = __float2half2_rn(0.f);
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        unsigned a0 = ngn_ex2_f16x2(ngn_sub_f16x2(sh0[kk * 2 + 0], mn0_u));
        unsigned a1 = ngn_ex2_f16x2(ngn_sub_f16x2(sh1[kk * 2 + 0], mn1_u));
        unsigned a2 = ngn_ex2_f16x2(ngn_sub_f16x2(sh0[kk * 2 + 1], mn0_u));
        unsigned a3 = ngn_ex2_f16x2(ngn_sub_f16x2(sh1[kk * 2 + 1], mn1_u));
        sum0_h = __hadd2(sum0_h, __hadd2(*reinterpret_cast<__half2*>(&a0), *reinterpret_cast<__half2*>(&a2)));
        sum1_h = __hadd2(sum1_h, __hadd2(*reinterpret_cast<__half2*>(&a1), *reinterpret_cast<__half2*>(&a3)));
        int const vr = kk * 16 + (lane & 15);
        #pragma unroll
        for (int vj2 = 0; vj2 < 2; ++vj2) {
            unsigned v0, v1, v2, v3;
            int const vc8 = swz32_ng(vr, vj2 * 2 + (lane >> 4));
            ngn_ldmatrix_x4_trans(v0, v1, v2, v3, &sm.p2.sm_v[lhead][vr][vc8 * 8]);
            mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
            mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
        }
    }
    float2 sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
    float denom0 = sf0.x + sf0.y, denom1 = sf1.x + sf1.y;
    denom0 += __shfl_xor_sync(0xffffffffu, denom0, 1); denom0 += __shfl_xor_sync(0xffffffffu, denom0, 2);
    denom1 += __shfl_xor_sync(0xffffffffu, denom1, 1); denom1 += __shfl_xor_sync(0xffffffffu, denom1, 2);
    float const i0 = 1.0f / denom0, i1 = 1.0f / denom1;

    #pragma unroll
    for (int vj = 0; vj < 4; ++vj) {
        float2 u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
        float2 v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
        __half2 hu = __floats2half2_rn(u.x * i0, u.y * i0);
        __half2 hv = __floats2half2_rn(v.x * i1, v.y * i1);
        pv0[vj] = *reinterpret_cast<unsigned*>(&hu);
        pv1[vj] = *reinterpret_cast<unsigned*>(&hv);
    }

    auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
        int const ry = origin_y + (r_loc >> 3), rx = origin_x + (r_loc & 7);
        if (interior || (ry >= 0 && ry < H && rx >= 0 && rx < W_img)) {
            uint4 const gq = *reinterpret_cast<uint4 const*>(&sm.p2.sm_g[lhead][r_loc][t4 * 8]);
            __half2* yh = reinterpret_cast<__half2*>(&yq);
            __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
            }
            size_t const o_mp = static_cast<size_t>(ry) * W_img + rx;
            st_u4_cs(O_out + o_mp * 128 + lhead * 32 + t4 * 8, yq);
        }
    };
    int const r0_loc = m_base + group, r1_loc = r0_loc + 8;
    gate_store(r0_loc, make_uint4(pv0[0], pv0[1], pv0[2], pv0[3]));
    gate_store(r1_loc, make_uint4(pv1[0], pv1[1], pv1[2], pv1[3]));
#endif
}

template<int SHIFT>
__global__ __launch_bounds__(256, 3)
void norm_gemm_near1_fused_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half const* __restrict__ pq_n,
    __half const* __restrict__ pk_n,
    __half* __restrict__ QKVG_far,
    __half* __restrict__ O_out,
    int H, int W_img) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
    union SmUnion {
        struct {
            __half smY[64][128];
            __half smW[2][64][64];
        } p1;
        struct {
            __half sm_q[64][32];
            __half sm_k[64][32];
            __half sm_v[64][32];
            __half sm_g[64][32];
        } p2;
    };
    __shared__ __align__(128) SmUnion sm;
    __shared__ int sm_py[8];
    __shared__ int sm_px[8];

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const group = lane >> 2, t4 = lane & 3;

    int const nh = (H + SHIFT + 7) >> 3;
    int const nw = (W_img + SHIFT + 7) >> 3;
    int const pb = nh * 8 - H - SHIFT;
    int const pr = nw * 8 - W_img - SHIFT;
    int const M = H * W_img;
    int const bid = static_cast<int>(blockIdx.x);
    int const origin_y = (bid / nw) * 8 - SHIFT;
    int const origin_x = (bid % nw) * 8 - SHIFT;

    if (tid < 8) {
        sm_py[tid] = fr_mirror_idx_pad(origin_y + tid, H, SHIFT, pb) * W_img;
        sm_px[tid] = fr_mirror_idx_pad(origin_x + tid, W_img, SHIFT, pr);
    }

    auto load_w_pair = [&](int n0, int n1, int ks, int st) FR_LAMBDA_INLINE {
        int const r = tid >> 3, c8 = tid & 7;
        cp_async_16_cg(&sm.p1.smW[st][r][swz64(r, c8) * 8],
                       W + static_cast<size_t>(n0 + r) * 128 + ks * 64 + c8 * 8);
        cp_async_16_cg(&sm.p1.smW[st][32 + r][swz64(32 + r, c8) * 8],
                       W + static_cast<size_t>(n1 + r) * 128 + ks * 64 + c8 * 8);
        cp_async_commit();
    };

    load_w_pair(32, 64, 0, 0);
    load_w_pair(32, 64, 1, 1);
    __syncthreads();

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
            int const mp = sm_py[r >> 3] + sm_px[r & 7];
            uint2 const* xp = reinterpret_cast<uint2 const*>(X + static_cast<size_t>(mp) * 128);
            uint2 const xu0 = ld_u2_cs(xp + j), xu1 = ld_u2_cs(xp + j + 16);
            float2 const x0 = __half22float2(h2bits(xu0.x)), x1 = __half22float2(h2bits(xu0.y));
            float2 const z0 = __half22float2(h2bits(xu1.x)), z1 = __half22float2(h2bits(xu1.y));
            float sum = __fadd_rn(x0.x + x0.y + x1.x + x1.y, z0.x + z0.y + z1.x + z1.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.0f / 128.0f);
            float const d0 = x0.x - mean, d1 = x0.y - mean, d2 = x1.x - mean, d3 = x1.y - mean;
            float const e0 = z0.x - mean, e1 = z0.y - mean, e2 = z1.x - mean, e3 = z1.y - mean;
            float sq = __fadd_rn(d0*d0 + d1*d1 + d2*d2 + d3*d3, e0*e0 + e1*e1 + e2*e2 + e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            uint2 y_u0, y_u1;
            reinterpret_cast<__half2*>(&y_u0)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
            reinterpret_cast<__half2*>(&y_u0)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
            reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
            reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));
            *reinterpret_cast<uint2*>(&sm.p1.smY[r][swz128(r, j >> 1) * 8 + (j & 1) * 4]) = y_u0;
            *reinterpret_cast<uint2*>(&sm.p1.smY[r][swz128(r, (j + 16) >> 1) * 8 + (j & 1) * 4]) = y_u1;
        }
    }
    cp_async_wait<1>();
    __syncthreads();

    int const r0 = wm * 16 + group, r1 = r0 + 8;
    int const ry0 = origin_y + (r0 >> 3), rx0 = origin_x + (r0 & 7);
    int const ry1 = origin_y + (r1 >> 3), rx1 = origin_x + (r1 & 7);
    bool const v0_in = (ry0 >= 0 && ry0 < H && rx0 >= 0 && rx0 < W_img);
    bool const v1_in = (ry1 >= 0 && ry1 < H && rx1 >= 0 && rx1 < W_img);
    int const mp0 = ry0 * W_img + rx0;
    int const mp1 = ry1 * W_img + rx1;

    constexpr int P_N0[7] = { 32, 128, 256, 384,   0, 192, 320};
    constexpr int P_N1[7] = { 64, 160, 288, 416,  96, 224, 352};

    uint4 qk_h0, qk_h1, v_h0, v_h1, g_h0, g_h1;

    #pragma unroll
    for (int gp = 0; gp < 7; ++gp) {
        unsigned a0[4] = {}, a1[4] = {};
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned ma0, ma1, ma2, ma3;
            int const ar = wm * 16 + (lane & 15), ac8 = kh * 2 + (lane >> 4);
            ldmatrix_x4(ma0, ma1, ma2, ma3, &sm.p1.smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                int const bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &sm.p1.smW[0][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(a0[nj2*2+0], a1[nj2*2+0], ma0, ma1, ma2, ma3, b0, b1, a0[nj2*2+0], a1[nj2*2+0]);
                mma_m16n8k16_f16(a0[nj2*2+1], a1[nj2*2+1], ma0, ma1, ma2, ma3, b2, b3, a0[nj2*2+1], a1[nj2*2+1]);
            }
        }
        cp_async_wait<0>();
        __syncthreads();
        if (gp + 1 < 7) load_w_pair(P_N0[gp + 1], P_N1[gp + 1], 0, 0);

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned ma0, ma1, ma2, ma3;
            int const ar = wm * 16 + (lane & 15), ac8 = 8 + kh * 2 + (lane >> 4);
            ldmatrix_x4(ma0, ma1, ma2, ma3, &sm.p1.smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                int const bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &sm.p1.smW[1][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(a0[nj2*2+0], a1[nj2*2+0], ma0, ma1, ma2, ma3, b0, b1, a0[nj2*2+0], a1[nj2*2+0]);
                mma_m16n8k16_f16(a0[nj2*2+1], a1[nj2*2+1], ma0, ma1, ma2, ma3, b2, b3, a0[nj2*2+1], a1[nj2*2+1]);
            }
        }

        int const out_col = (wn == 0 ? P_N0[gp] : P_N1[gp]) + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + out_col));
        __half2 const bh0 = h2bits(bv.x), bh1 = h2bits(bv.y), bh2 = h2bits(bv.z), bh3 = h2bits(bv.w);
        uint4 const u0 = make_uint4(apply_bias_act_h2<false>(a0[0], bh0), apply_bias_act_h2<false>(a0[1], bh1), apply_bias_act_h2<false>(a0[2], bh2), apply_bias_act_h2<false>(a0[3], bh3));
        uint4 const u1 = make_uint4(apply_bias_act_h2<false>(a1[0], bh0), apply_bias_act_h2<false>(a1[1], bh1), apply_bias_act_h2<false>(a1[2], bh2), apply_bias_act_h2<false>(a1[3], bh3));

        if (gp <= 1) {
            if (v0_in) st_u4_cs(QKVG_far + qk_off_packed(mp0, out_col), u0);
            if (v1_in) st_u4_cs(QKVG_far + qk_off_packed(mp1, out_col), u1);
        } else if (gp <= 3) {
            if (v0_in) st_u4_cs(QKVG_far + vg_off_packed(M, mp0, out_col), u0);
            if (v1_in) st_u4_cs(QKVG_far + vg_off_packed(M, mp1, out_col), u1);
        } else if (gp == 4) {
            if (t4 == 3) {
                if (v0_in) st_u4_cs(QKVG_far + qk_off_packed(mp0, out_col), u0);
                if (v1_in) st_u4_cs(QKVG_far + qk_off_packed(mp1, out_col), u1);
            }
            qk_h0 = u0; qk_h1 = u1;
        } else if (gp == 5) {
            if (wn == 1) {
                if (v0_in) st_u4_cs(QKVG_far + vg_off_packed(M, mp0, out_col), u0);
                if (v1_in) st_u4_cs(QKVG_far + vg_off_packed(M, mp1, out_col), u1);
            } else { v_h0 = u0; v_h1 = u1; }
        } else {
            if (wn == 1) {
                if (v0_in) st_u4_cs(QKVG_far + vg_off_packed(M, mp0, out_col), u0);
                if (v1_in) st_u4_cs(QKVG_far + vg_off_packed(M, mp1, out_col), u1);
            } else { g_h0 = u0; g_h1 = u1; }
        }

        if (gp + 1 < 7) {
            cp_async_wait<0>();
            __syncthreads();
            load_w_pair(P_N0[gp + 1], P_N1[gp + 1], 1, 1);
        }
    }
    __syncthreads();

    if (wn == 0) {
        if (t4 == 3) {
            qk_h0 = __ldg(reinterpret_cast<uint4 const*>(pq_n + r0 * 8));
            qk_h1 = __ldg(reinterpret_cast<uint4 const*>(pq_n + r1 * 8));
        }
        __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
        unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
        qk_h0.x = ngn_mul_f16x2(qk_h0.x, sc_u); qk_h0.y = ngn_mul_f16x2(qk_h0.y, sc_u);
        qk_h0.z = ngn_mul_f16x2(qk_h0.z, sc_u); qk_h0.w = ngn_mul_f16x2(qk_h0.w, sc_u);
        qk_h1.x = ngn_mul_f16x2(qk_h1.x, sc_u); qk_h1.y = ngn_mul_f16x2(qk_h1.y, sc_u);
        qk_h1.z = ngn_mul_f16x2(qk_h1.z, sc_u); qk_h1.w = ngn_mul_f16x2(qk_h1.w, sc_u);
        *reinterpret_cast<uint4*>(&sm.p2.sm_q[r0][swz32_ng(r0, t4) * 8]) = qk_h0;
        *reinterpret_cast<uint4*>(&sm.p2.sm_q[r1][swz32_ng(r1, t4) * 8]) = qk_h1;
        *reinterpret_cast<uint4*>(&sm.p2.sm_v[r0][swz32_ng(r0, t4) * 8]) = v_h0;
        *reinterpret_cast<uint4*>(&sm.p2.sm_v[r1][swz32_ng(r1, t4) * 8]) = v_h1;
        *reinterpret_cast<uint4*>(&sm.p2.sm_g[r0][t4 * 8])               = g_h0;
        *reinterpret_cast<uint4*>(&sm.p2.sm_g[r1][t4 * 8])               = g_h1;
    } else {
        if (t4 == 3) {
            qk_h0 = __ldg(reinterpret_cast<uint4 const*>(pk_n + r0 * 8));
            qk_h1 = __ldg(reinterpret_cast<uint4 const*>(pk_n + r1 * 8));
        }
        *reinterpret_cast<uint4*>(&sm.p2.sm_k[r0][swz32_ng(r0, t4) * 8]) = qk_h0;
        *reinterpret_cast<uint4*>(&sm.p2.sm_k[r1][swz32_ng(r1, t4) * 8]) = qk_h1;
    }
    __syncthreads();

    if (warp < 4) {
        int const m_base = warp * 16;
        unsigned q_reg[2][4];
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int const qrr = m_base + (lane & 15);
            ldmatrix_x4(q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3],
                        &sm.p2.sm_q[qrr][swz32_ng(qrr, kh * 2 + (lane >> 4)) * 8]);
        }
        unsigned sh0[8], sh1[8];
        unsigned m0_h = 0xfbffu | (0xfbffu << 16), m1_h = m0_h;
        #pragma unroll
        for (int nj2 = 0; nj2 < 4; ++nj2) {
            unsigned d0a = 0u, d1a = 0u, d0b = 0u, d1b = 0u;
            int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned k0, k1, k2, k3;
                int const kc8 = swz32_ng(kr, kh * 2 + ((lane >> 3) & 1));
                ldmatrix_x4(k0, k1, k2, k3, &sm.p2.sm_k[kr][kc8 * 8]);
                mma_m16n8k16_f16(d0a, d1a, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k1, d0a, d1a);
                mma_m16n8k16_f16(d0b, d1b, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k2, k3, d0b, d1b);
            }
            sh0[nj2 * 2 + 0] = d0a; sh1[nj2 * 2 + 0] = d1a;
            sh0[nj2 * 2 + 1] = d0b; sh1[nj2 * 2 + 1] = d1b;
            m0_h = ngn_max_f16x2(m0_h, ngn_max_f16x2(d0a, d0b));
            m1_h = ngn_max_f16x2(m1_h, ngn_max_f16x2(d1a, d1b));
        }
        unsigned pm = ngn_max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
        pm = ngn_max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
        pm = ngn_max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
        unsigned const mn0_u = __byte_perm(pm, 0u, 0x1010);
        unsigned const mn1_u = __byte_perm(pm, 0u, 0x3232);

        unsigned pv0[4] = {}, pv1[4] = {};
        __half2 sum0_h = __float2half2_rn(0.f), sum1_h = __float2half2_rn(0.f);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned a0 = ngn_ex2_f16x2(ngn_sub_f16x2(sh0[kk * 2 + 0], mn0_u));
            unsigned a1 = ngn_ex2_f16x2(ngn_sub_f16x2(sh1[kk * 2 + 0], mn1_u));
            unsigned a2 = ngn_ex2_f16x2(ngn_sub_f16x2(sh0[kk * 2 + 1], mn0_u));
            unsigned a3 = ngn_ex2_f16x2(ngn_sub_f16x2(sh1[kk * 2 + 1], mn1_u));
            sum0_h = __hadd2(sum0_h, __hadd2(*reinterpret_cast<__half2*>(&a0), *reinterpret_cast<__half2*>(&a2)));
            sum1_h = __hadd2(sum1_h, __hadd2(*reinterpret_cast<__half2*>(&a1), *reinterpret_cast<__half2*>(&a3)));
            int const vr = kk * 16 + (lane & 15);
            #pragma unroll
            for (int vj2 = 0; vj2 < 2; ++vj2) {
                unsigned v0, v1, v2, v3;
                int const vc8 = swz32_ng(vr, vj2 * 2 + (lane >> 4));
                ngn_ldmatrix_x4_trans(v0, v1, v2, v3, &sm.p2.sm_v[vr][vc8 * 8]);
                mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
            }
        }
        float2 sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
        float denom0 = sf0.x + sf0.y, denom1 = sf1.x + sf1.y;
        denom0 += __shfl_xor_sync(0xffffffffu, denom0, 1); denom0 += __shfl_xor_sync(0xffffffffu, denom0, 2);
        denom1 += __shfl_xor_sync(0xffffffffu, denom1, 1); denom1 += __shfl_xor_sync(0xffffffffu, denom1, 2);
        float const i0 = 1.0f / denom0, i1 = 1.0f / denom1;

        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            float2 u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
            float2 v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
            __half2 hu = __floats2half2_rn(u.x * i0, u.y * i0);
            __half2 hv = __floats2half2_rn(v.x * i1, v.y * i1);
            pv0[vj] = *reinterpret_cast<unsigned*>(&hu);
            pv1[vj] = *reinterpret_cast<unsigned*>(&hv);
        }
        auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
            int const ry = origin_y + (r_loc >> 3), rx = origin_x + (r_loc & 7);
            if (ry >= 0 && ry < H && rx >= 0 && rx < W_img) {
                uint4 const gq = *reinterpret_cast<uint4 const*>(&sm.p2.sm_g[r_loc][t4 * 8]);
                __half2* yh = reinterpret_cast<__half2*>(&yq);
                __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                    yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
                }
                size_t const o_mp = static_cast<size_t>(ry) * W_img + rx;
                st_u4_cs(O_out + o_mp * 128 + t4 * 8, yq);
            }
        };
        int const r0_loc = m_base + group, r1_loc = r0_loc + 8;
        gate_store(r0_loc, make_uint4(pv0[0], pv0[1], pv0[2], pv0[3]));
        gate_store(r1_loc, make_uint4(pv1[0], pv1[1], pv1[2], pv1[3]));
    }
#endif
}

template<int SHIFT>
__global__ __launch_bounds__(256, 2)
void norm_gemm_near4_fused_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half const* __restrict__ pq_n,
    __half const* __restrict__ pk_n,
    __half* __restrict__ O_out,
    int H, int W_img) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
    extern __shared__ char sm_raw[];
    // 48 KiB dynamic SMEM: smY[64][128] (16 KiB persistent!) + 32 KiB union (smW / sm_qkvg for 2 heads at a time!)
    __half (*smY)[128] = reinterpret_cast<__half (*)[128]>(sm_raw);
    union SmTail {
        __half smW[2][64][64];
        struct {
            __half sm_q[2][64][32];
            __half sm_k[2][64][32];
            __half sm_v[2][64][32];
            __half sm_g[2][64][32];
        } p2;
    };
    SmTail& tail = *reinterpret_cast<SmTail*>(sm_raw + 16384);
    __shared__ int sm_py[8];
    __shared__ int sm_px[8];

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const group = lane >> 2, t4 = lane & 3;
    int const r0 = wm * 16 + group, r1 = r0 + 8;

    int const nh = (H + SHIFT + 7) >> 3;
    int const nw = (W_img + SHIFT + 7) >> 3;
    int const pb = nh * 8 - H - SHIFT;
    int const pr = nw * 8 - W_img - SHIFT;
    int const bid = static_cast<int>(blockIdx.x);
    int const origin_y = (bid / nw) * 8 - SHIFT;
    int const origin_x = (bid % nw) * 8 - SHIFT;

    if (tid < 8) {
        sm_py[tid] = fr_mirror_idx_pad(origin_y + tid, H, SHIFT, pb) * W_img;
        sm_px[tid] = fr_mirror_idx_pad(origin_x + tid, W_img, SHIFT, pr);
    }
    __syncthreads();

    // FP32 LayerNorm once into smY[64][128] (stays live for BOTH head-pairs!)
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
            int const mp = sm_py[r >> 3] + sm_px[r & 7];
            uint2 const* xp = reinterpret_cast<uint2 const*>(X + static_cast<size_t>(mp) * 128);
            uint2 const xu0 = ld_u2_cs(xp + j), xu1 = ld_u2_cs(xp + j + 16);
            float2 const x0 = __half22float2(h2bits(xu0.x)), x1 = __half22float2(h2bits(xu0.y));
            float2 const z0 = __half22float2(h2bits(xu1.x)), z1 = __half22float2(h2bits(xu1.y));
            float sum = __fadd_rn(x0.x + x0.y + x1.x + x1.y, z0.x + z0.y + z1.x + z1.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.0f / 128.0f);
            float const d0 = x0.x - mean, d1 = x0.y - mean, d2 = x1.x - mean, d3 = x1.y - mean;
            float const e0 = z0.x - mean, e1 = z0.y - mean, e2 = z1.x - mean, e3 = z1.y - mean;
            float sq = __fadd_rn(d0*d0 + d1*d1 + d2*d2 + d3*d3, e0*e0 + e1*e1 + e2*e2 + e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            uint2 y_u0, y_u1;
            reinterpret_cast<__half2*>(&y_u0)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
            reinterpret_cast<__half2*>(&y_u0)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
            reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
            reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, j >> 1) * 8 + (j & 1) * 4]) = y_u0;
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, (j + 16) >> 1) * 8 + (j & 1) * 4]) = y_u1;
        }
    }
    __syncthreads();

    auto load_w_pair = [&](int n0, int n1, int ks, int st) FR_LAMBDA_INLINE {
        int const r = tid >> 3, c8 = tid & 7;
        cp_async_16_cg(&tail.smW[st][r][swz64(r, c8) * 8],
                       W + static_cast<size_t>(n0 + r) * 128 + ks * 64 + c8 * 8);
        cp_async_16_cg(&tail.smW[st][32 + r][swz64(32 + r, c8) * 8],
                       W + static_cast<size_t>(n1 + r) * 128 + ks * 64 + c8 * 8);
        cp_async_commit();
    };

    // Pass hp=0: heads 0,1 (Q[0..47], K[96..143], V[192..255], G[320..383])
    // Pass hp=1: heads 2,3 (Q[48..95], K[144..191], V[256..319], G[384..447])
    #pragma unroll 1
    for (int hp = 0; hp < 2; ++hp) {
        int const p_n0[4] = {hp == 0 ? 0 : 32,  hp == 0 ? 96 : 128, hp == 0 ? 192 : 256, hp == 0 ? 320 : 384};
        int const p_n1[4] = {hp == 0 ? 32 : 64, hp == 0 ? 128 : 160, hp == 0 ? 224 : 288, hp == 0 ? 352 : 416};
        load_w_pair(p_n0[0], p_n1[0], 0, 0);
        load_w_pair(p_n0[0], p_n1[0], 1, 1);
        cp_async_wait<1>();
        __syncthreads();

        uint4 q_h0, q_h1, k_h0, k_h1, v_h0, v_h1, g_h0, g_h1;
        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            unsigned a0[4] = {}, a1[4] = {};
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned ma0, ma1, ma2, ma3;
                int const ar = wm * 16 + (lane & 15), ac8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(ma0, ma1, ma2, ma3, &smY[ar][swz128(ar, ac8) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    unsigned b0, b1, b2, b3;
                    int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                    int const bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &tail.smW[0][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(a0[nj2*2+0], a1[nj2*2+0], ma0, ma1, ma2, ma3, b0, b1, a0[nj2*2+0], a1[nj2*2+0]);
                    mma_m16n8k16_f16(a0[nj2*2+1], a1[nj2*2+1], ma0, ma1, ma2, ma3, b2, b3, a0[nj2*2+1], a1[nj2*2+1]);
                }
            }
            cp_async_wait<0>(); __syncthreads();
            if (gp + 1 < 4) load_w_pair(p_n0[gp + 1], p_n1[gp + 1], 0, 0);
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned ma0, ma1, ma2, ma3;
                int const ar = wm * 16 + (lane & 15), ac8 = 8 + kh * 2 + (lane >> 4);
                ldmatrix_x4(ma0, ma1, ma2, ma3, &smY[ar][swz128(ar, ac8) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    unsigned b0, b1, b2, b3;
                    int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                    int const bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &tail.smW[1][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(a0[nj2*2+0], a1[nj2*2+0], ma0, ma1, ma2, ma3, b0, b1, a0[nj2*2+0], a1[nj2*2+0]);
                    mma_m16n8k16_f16(a0[nj2*2+1], a1[nj2*2+1], ma0, ma1, ma2, ma3, b2, b3, a0[nj2*2+1], a1[nj2*2+1]);
                }
            }
            int const out_col = (wn == 0 ? p_n0[gp] : p_n1[gp]) + t4 * 8;
            uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + out_col));
            __half2 const bh0 = h2bits(bv.x), bh1 = h2bits(bv.y), bh2 = h2bits(bv.z), bh3 = h2bits(bv.w);
            uint4 const u0 = make_uint4(apply_bias_act_h2<false>(a0[0], bh0), apply_bias_act_h2<false>(a0[1], bh1), apply_bias_act_h2<false>(a0[2], bh2), apply_bias_act_h2<false>(a0[3], bh3));
            uint4 const u1 = make_uint4(apply_bias_act_h2<false>(a1[0], bh0), apply_bias_act_h2<false>(a1[1], bh1), apply_bias_act_h2<false>(a1[2], bh2), apply_bias_act_h2<false>(a1[3], bh3));
            if (gp == 0) { q_h0 = u0; q_h1 = u1; }
            else if (gp == 1) { k_h0 = u0; k_h1 = u1; }
            else if (gp == 2) { v_h0 = u0; v_h1 = u1; }
            else { g_h0 = u0; g_h1 = u1; }
            if (gp + 1 < 4) { cp_async_wait<0>(); __syncthreads(); load_w_pair(p_n0[gp + 1], p_n1[gp + 1], 1, 1); }
        }
        __syncthreads();

        {
            int const slot = wn * 4 + t4; // hp==0: 0..5 -> h0(0..2),h1(0..2), 6..7 -> pos! hp==1: 2..7 -> h0(0..2),h1(0..2), 0..1 -> pos!
            int qk_h, qk_c; bool is_pos;
            if (hp == 0) {
                is_pos = (slot >= 6);
                qk_h = is_pos ? (slot - 6) : (slot < 3 ? 0 : 1);
                qk_c = is_pos ? 3 : (slot < 3 ? slot : slot - 3);
            } else {
                is_pos = (slot < 2);
                int const s2 = slot - 2;
                qk_h = is_pos ? slot : (s2 < 3 ? 0 : 1);
                qk_c = is_pos ? 3 : (s2 < 3 ? s2 : s2 - 3);
            }
            if (is_pos) {
                int const gh = hp * 2 + qk_h;
                q_h0 = __ldg(reinterpret_cast<uint4 const*>(pq_n + (gh * 64 + r0) * 8));
                q_h1 = __ldg(reinterpret_cast<uint4 const*>(pq_n + (gh * 64 + r1) * 8));
                k_h0 = __ldg(reinterpret_cast<uint4 const*>(pk_n + (gh * 64 + r0) * 8));
                k_h1 = __ldg(reinterpret_cast<uint4 const*>(pk_n + (gh * 64 + r1) * 8));
            }
            __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
            unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
            q_h0.x = ngn_mul_f16x2(q_h0.x, sc_u); q_h0.y = ngn_mul_f16x2(q_h0.y, sc_u);
            q_h0.z = ngn_mul_f16x2(q_h0.z, sc_u); q_h0.w = ngn_mul_f16x2(q_h0.w, sc_u);
            q_h1.x = ngn_mul_f16x2(q_h1.x, sc_u); q_h1.y = ngn_mul_f16x2(q_h1.y, sc_u);
            q_h1.z = ngn_mul_f16x2(q_h1.z, sc_u); q_h1.w = ngn_mul_f16x2(q_h1.w, sc_u);
            *reinterpret_cast<uint4*>(&tail.p2.sm_q[qk_h][r0][swz32_ng(r0, qk_c) * 8]) = q_h0;
            *reinterpret_cast<uint4*>(&tail.p2.sm_q[qk_h][r1][swz32_ng(r1, qk_c) * 8]) = q_h1;
            *reinterpret_cast<uint4*>(&tail.p2.sm_k[qk_h][r0][swz32_ng(r0, qk_c) * 8]) = k_h0;
            *reinterpret_cast<uint4*>(&tail.p2.sm_k[qk_h][r1][swz32_ng(r1, qk_c) * 8]) = k_h1;
            *reinterpret_cast<uint4*>(&tail.p2.sm_v[wn][r0][swz32_ng(r0, t4) * 8])     = v_h0;
            *reinterpret_cast<uint4*>(&tail.p2.sm_v[wn][r1][swz32_ng(r1, t4) * 8])     = v_h1;
            *reinterpret_cast<uint4*>(&tail.p2.sm_g[wn][r0][t4 * 8])                   = g_h0;
            *reinterpret_cast<uint4*>(&tail.p2.sm_g[wn][r1][t4 * 8])                   = g_h1;
        }
        __syncthreads();

        int const lhead = warp >> 2, qtile = warp & 3;
        int const gh_out = hp * 2 + lhead;
        int const m_base = qtile * 16;
        unsigned q_reg[2][4];
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int const qrr = m_base + (lane & 15);
            ldmatrix_x4(q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3],
                        &tail.p2.sm_q[lhead][qrr][swz32_ng(qrr, kh * 2 + (lane >> 4)) * 8]);
        }
        unsigned sh0[8], sh1[8];
        unsigned m0_h = 0xfbffu | (0xfbffu << 16), m1_h = m0_h;
        #pragma unroll
        for (int nj2 = 0; nj2 < 4; ++nj2) {
            unsigned d0a = 0u, d1a = 0u, d0b = 0u, d1b = 0u;
            int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned k0, k1, k2, k3;
                int const kc8 = swz32_ng(kr, kh * 2 + ((lane >> 3) & 1));
                ldmatrix_x4(k0, k1, k2, k3, &tail.p2.sm_k[lhead][kr][kc8 * 8]);
                mma_m16n8k16_f16(d0a, d1a, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k1, d0a, d1a);
                mma_m16n8k16_f16(d0b, d1b, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k2, k3, d0b, d1b);
            }
            sh0[nj2 * 2 + 0] = d0a; sh1[nj2 * 2 + 0] = d1a;
            sh0[nj2 * 2 + 1] = d0b; sh1[nj2 * 2 + 1] = d1b;
            m0_h = ngn_max_f16x2(m0_h, ngn_max_f16x2(d0a, d0b));
            m1_h = ngn_max_f16x2(m1_h, ngn_max_f16x2(d1a, d1b));
        }
        unsigned pm = ngn_max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
        pm = ngn_max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
        pm = ngn_max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
        unsigned const mn0_u = __byte_perm(pm, 0u, 0x1010);
        unsigned const mn1_u = __byte_perm(pm, 0u, 0x3232);

        unsigned pv0[4] = {}, pv1[4] = {};
        __half2 sum0_h = __float2half2_rn(0.f), sum1_h = __float2half2_rn(0.f);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned a0 = ngn_ex2_f16x2(ngn_sub_f16x2(sh0[kk * 2 + 0], mn0_u));
            unsigned a1 = ngn_ex2_f16x2(ngn_sub_f16x2(sh1[kk * 2 + 0], mn1_u));
            unsigned a2 = ngn_ex2_f16x2(ngn_sub_f16x2(sh0[kk * 2 + 1], mn0_u));
            unsigned a3 = ngn_ex2_f16x2(ngn_sub_f16x2(sh1[kk * 2 + 1], mn1_u));
            sum0_h = __hadd2(sum0_h, __hadd2(*reinterpret_cast<__half2*>(&a0), *reinterpret_cast<__half2*>(&a2)));
            sum1_h = __hadd2(sum1_h, __hadd2(*reinterpret_cast<__half2*>(&a1), *reinterpret_cast<__half2*>(&a3)));
            int const vr = kk * 16 + (lane & 15);
            #pragma unroll
            for (int vj2 = 0; vj2 < 2; ++vj2) {
                unsigned v0, v1, v2, v3;
                int const vc8 = swz32_ng(vr, vj2 * 2 + (lane >> 4));
                ngn_ldmatrix_x4_trans(v0, v1, v2, v3, &tail.p2.sm_v[lhead][vr][vc8 * 8]);
                mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
            }
        }
        float2 sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
        float denom0 = sf0.x + sf0.y, denom1 = sf1.x + sf1.y;
        denom0 += __shfl_xor_sync(0xffffffffu, denom0, 1); denom0 += __shfl_xor_sync(0xffffffffu, denom0, 2);
        denom1 += __shfl_xor_sync(0xffffffffu, denom1, 1); denom1 += __shfl_xor_sync(0xffffffffu, denom1, 2);
        float const i0 = 1.0f / denom0, i1 = 1.0f / denom1;
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            float2 u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
            float2 v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
            __half2 hu = __floats2half2_rn(u.x * i0, u.y * i0);
            __half2 hv = __floats2half2_rn(v.x * i1, v.y * i1);
            pv0[vj] = *reinterpret_cast<unsigned*>(&hu);
            pv1[vj] = *reinterpret_cast<unsigned*>(&hv);
        }
        auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
            int const ry = origin_y + (r_loc >> 3), rx = origin_x + (r_loc & 7);
            if (ry >= 0 && ry < H && rx >= 0 && rx < W_img) {
                uint4 const gq = *reinterpret_cast<uint4 const*>(&tail.p2.sm_g[lhead][r_loc][t4 * 8]);
                __half2* yh = reinterpret_cast<__half2*>(&yq);
                __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                    yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
                }
                size_t const o_mp = static_cast<size_t>(ry) * W_img + rx;
                st_u4_cs(O_out + o_mp * 128 + gh_out * 32 + t4 * 8, yq);
            }
        };
        int const r0_loc = m_base + group, r1_loc = r0_loc + 8;
        gate_store(r0_loc, make_uint4(pv0[0], pv0[1], pv0[2], pv0[3]));
        gate_store(r1_loc, make_uint4(pv1[0], pv1[1], pv1[2], pv1[3]));
        if (hp == 0) __syncthreads();
    }
#endif
}

template<bool FULL_TILE>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
__global__ __launch_bounds__(512, 2)
#else
__global__ __launch_bounds__(512, 1)
#endif
void norm_gemm_448_bn128_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half* __restrict__ OUT,
    int M) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ char sm_raw[];
    __half (*smY)[128] = reinterpret_cast<__half (*)[128]>(sm_raw);
    __half (*smW128)[128][32] = reinterpret_cast<__half (*)[128][32]>(sm_raw + 32768);
    __half (*smW64)[64][64]   = reinterpret_cast<__half (*)[64][64]>(sm_raw + 32768);

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const m0 = blockIdx.x * 128;
    if (!FULL_TILE && m0 >= M) return;
    bool const full_cta = FULL_TILE || (m0 + 128 <= M);

    auto load_w128 = [&](int n_base, int ks, int st) FR_LAMBDA_INLINE {
        int const r = tid >> 2, c8 = tid & 3;
        cp_async_16_cg(&smW128[st][r][swz32_ng(r, c8) * 8],
                       W + static_cast<size_t>(n_base + r) * 128 + ks * 32 + c8 * 8);
        cp_async_commit();
    };
    auto load_w64 = [&](int n_base, int ks, int st) FR_LAMBDA_INLINE {
        int const r = tid >> 3, c8 = tid & 7;
        cp_async_16_cg(&smW64[st][r][swz64(r, c8) * 8],
                       W + static_cast<size_t>(n_base + r) * 128 + ks * 64 + c8 * 8);
        cp_async_commit();
    };

    // Prefetch first two K=32 slabs of W[0..127] during LN!
    load_w128(0, 0, 0);
    load_w128(0, 1, 1);

    // Identical FP32 LayerNorm -> swizzled smY[128][128]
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
            if (full_cta || gr < M) {
                uint2 const* xp = reinterpret_cast<uint2 const*>(X + static_cast<size_t>(gr) * 128);
                uint2 const xu0 = ld_u2_cs(xp + j), xu1 = ld_u2_cs(xp + j + 16);
                float2 const x0 = __half22float2(h2bits(xu0.x)), x1 = __half22float2(h2bits(xu0.y));
                float2 const z0 = __half22float2(h2bits(xu1.x)), z1 = __half22float2(h2bits(xu1.y));
                f0 = x0.x; f1 = x0.y; f2 = x1.x; f3 = x1.y;
                g0 = z0.x; g1 = z0.y; g2 = z1.x; g3 = z1.y;
            }
            float sum = __fadd_rn(f0 + f1 + f2 + f3, g0 + g1 + g2 + g3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.0f / 128.0f);
            float const d0 = f0 - mean, d1 = f1 - mean, d2 = f2 - mean, d3 = f3 - mean;
            float const e0 = g0 - mean, e1 = g1 - mean, e2 = g2 - mean, e3 = g3 - mean;
            float sq = __fadd_rn(d0*d0 + d1*d1 + d2*d2 + d3*d3, e0*e0 + e1*e1 + e2*e2 + e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            uint2 y_u0, y_u1;
            reinterpret_cast<__half2*>(&y_u0)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
            reinterpret_cast<__half2*>(&y_u0)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
            reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
            reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, j >> 1) * 8 + (j & 1) * 4]) = y_u0;
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, (j + 16) >> 1) * 8 + (j & 1) * 4]) = y_u1;
        }
    }
    cp_async_wait<1>();
    __syncthreads();

    int const group = lane >> 2, t4 = lane & 3;
    int const wy = warp >> 2, wx = warp & 3;

    auto st_out = [&](__half* dst, uint4 v) FR_LAMBDA_INLINE {
        st_u4_cs(dst, v);
    };

    // Three N128 tiles: [0,128) QK, [192,320) V, [320,448) G using 4x4 warps (32x32 warp tiles!)
    constexpr int N128_BASES[3] = {0, 192, 320};
    #pragma unroll
    for (int t_idx = 0; t_idx < 3; ++t_idx) {
        int const n_base = N128_BASES[t_idx];
        unsigned c00[4] = {}, c01[4] = {}, c10[4] = {}, c11[4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int const st = ks & 1;
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned a00, a01, a02, a03, a10, a11, a12, a13;
                int const ar0 = wy * 32 + (lane & 15), ar1 = ar0 + 16;
                int const ac8 = ks * 4 + kh * 2 + (lane >> 4);
                ldmatrix_x4(a00, a01, a02, a03, &smY[ar0][swz128(ar0, ac8) * 8]);
                ldmatrix_x4(a10, a11, a12, a13, &smY[ar1][swz128(ar1, ac8) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    unsigned b0, b1, b2, b3;
                    int const br = wx * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                    int const bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &smW128[st][br][swz32_ng(br, bc8) * 8]);
                    mma_m16n8k16_f16(c00[nj2*2+0], c01[nj2*2+0], a00, a01, a02, a03, b0, b1, c00[nj2*2+0], c01[nj2*2+0]);
                    mma_m16n8k16_f16(c00[nj2*2+1], c01[nj2*2+1], a00, a01, a02, a03, b2, b3, c00[nj2*2+1], c01[nj2*2+1]);
                    mma_m16n8k16_f16(c10[nj2*2+0], c11[nj2*2+0], a10, a11, a12, a13, b0, b1, c10[nj2*2+0], c11[nj2*2+0]);
                    mma_m16n8k16_f16(c10[nj2*2+1], c11[nj2*2+1], a10, a11, a12, a13, b2, b3, c10[nj2*2+1], c11[nj2*2+1]);
                }
            }
            if (ks < 2) {
                cp_async_wait<0>();
                __syncthreads();
                load_w128(n_base, ks + 2, st);
            } else if (ks == 2) {
                cp_async_wait<0>();
                __syncthreads();
                if (t_idx + 1 < 3) load_w128(N128_BASES[t_idx + 1], 0, st);
                else               load_w64(128, 0, 0);
            }
        }
        int const out_col = n_base + wx * 32 + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + out_col));
        __half2 const bh0 = h2bits(bv.x), bh1 = h2bits(bv.y), bh2 = h2bits(bv.z), bh3 = h2bits(bv.w);
        uint4 const u00 = make_uint4(apply_bias_act_h2<false>(c00[0], bh0), apply_bias_act_h2<false>(c00[1], bh1), apply_bias_act_h2<false>(c00[2], bh2), apply_bias_act_h2<false>(c00[3], bh3));
        uint4 const u01 = make_uint4(apply_bias_act_h2<false>(c01[0], bh0), apply_bias_act_h2<false>(c01[1], bh1), apply_bias_act_h2<false>(c01[2], bh2), apply_bias_act_h2<false>(c01[3], bh3));
        uint4 const u10 = make_uint4(apply_bias_act_h2<false>(c10[0], bh0), apply_bias_act_h2<false>(c10[1], bh1), apply_bias_act_h2<false>(c10[2], bh2), apply_bias_act_h2<false>(c10[3], bh3));
        uint4 const u11 = make_uint4(apply_bias_act_h2<false>(c11[0], bh0), apply_bias_act_h2<false>(c11[1], bh1), apply_bias_act_h2<false>(c11[2], bh2), apply_bias_act_h2<false>(c11[3], bh3));
        int const gr0 = m0 + wy * 32 + group;
        if (t_idx == 0) {
            if (full_cta) {
                st_out(OUT + qk_off_packed(gr0,      out_col), u00);
                st_out(OUT + qk_off_packed(gr0 + 8,  out_col), u01);
                st_out(OUT + qk_off_packed(gr0 + 16, out_col), u10);
                st_out(OUT + qk_off_packed(gr0 + 24, out_col), u11);
            } else {
                if (gr0      < M) st_out(OUT + qk_off_packed(gr0,      out_col), u00);
                if (gr0 + 8  < M) st_out(OUT + qk_off_packed(gr0 + 8,  out_col), u01);
                if (gr0 + 16 < M) st_out(OUT + qk_off_packed(gr0 + 16, out_col), u10);
                if (gr0 + 24 < M) st_out(OUT + qk_off_packed(gr0 + 24, out_col), u11);
            }
        } else {
            if (full_cta) {
                st_out(OUT + vg_off_packed(M, gr0,      out_col), u00);
                st_out(OUT + vg_off_packed(M, gr0 + 8,  out_col), u01);
                st_out(OUT + vg_off_packed(M, gr0 + 16, out_col), u10);
                st_out(OUT + vg_off_packed(M, gr0 + 24, out_col), u11);
            } else {
                if (gr0      < M) st_out(OUT + vg_off_packed(M, gr0,      out_col), u00);
                if (gr0 + 8  < M) st_out(OUT + vg_off_packed(M, gr0 + 8,  out_col), u01);
                if (gr0 + 16 < M) st_out(OUT + vg_off_packed(M, gr0 + 16, out_col), u10);
                if (gr0 + 24 < M) st_out(OUT + vg_off_packed(M, gr0 + 24, out_col), u11);
            }
        }
        cp_async_wait<0>();
        __syncthreads();
        if (t_idx + 1 < 3) load_w128(N128_BASES[t_idx + 1], 1, 1);
        else               load_w64(128, 1, 1);
    }

    // Final N64 tile [128, 192) QK using 8x2 warps (smW64[0] ready, smW64[1] in flight!)
    int const wm = warp >> 1, wn = warp & 1;
    unsigned acc0[4] = {}, acc1[4] = {};
    #pragma unroll
    for (int kh = 0; kh < 4; ++kh) {
        unsigned a0, a1, a2, a3;
        int const ar = wm * 16 + (lane & 15), ac8 = kh * 2 + (lane >> 4);
        ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
        #pragma unroll
        for (int nj2 = 0; nj2 < 2; ++nj2) {
            unsigned b0, b1, b2, b3;
            int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b0, b1, b2, b3, &smW64[0][br][swz64(br, bc8) * 8]);
            mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[nj2*2+0], acc1[nj2*2+0]);
            mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
        }
    }
    cp_async_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int kh = 0; kh < 4; ++kh) {
        unsigned a0, a1, a2, a3;
        int const ar = wm * 16 + (lane & 15), ac8 = 8 + kh * 2 + (lane >> 4);
        ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
        #pragma unroll
        for (int nj2 = 0; nj2 < 2; ++nj2) {
            unsigned b0, b1, b2, b3;
            int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b0, b1, b2, b3, &smW64[1][br][swz64(br, bc8) * 8]);
            mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[nj2*2+0], acc1[nj2*2+0]);
            mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
        }
    }
    int const out_col = 128 + wn * 32 + t4 * 8;
    uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B + out_col));
    __half2 const bh0 = h2bits(bv.x), bh1 = h2bits(bv.y), bh2 = h2bits(bv.z), bh3 = h2bits(bv.w);
    uint4 const u0 = make_uint4(apply_bias_act_h2<false>(acc0[0], bh0), apply_bias_act_h2<false>(acc0[1], bh1), apply_bias_act_h2<false>(acc0[2], bh2), apply_bias_act_h2<false>(acc0[3], bh3));
    uint4 const u1 = make_uint4(apply_bias_act_h2<false>(acc1[0], bh0), apply_bias_act_h2<false>(acc1[1], bh1), apply_bias_act_h2<false>(acc1[2], bh2), apply_bias_act_h2<false>(acc1[3], bh3));
    int const gr0 = m0 + wm * 16 + group, gr1 = gr0 + 8;
    if (full_cta || gr0 < M) st_out(OUT + qk_off_packed(gr0, out_col), u0);
    if (full_cta || gr1 < M) st_out(OUT + qk_off_packed(gr1, out_col), u1);
#endif
}

template<int N_OUT, bool DO_GELU, bool FULL_TILE, bool PACK_QK = false, bool QK_NORM = false, bool RAW_QK = false>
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

    matmul_smY_shfl<N_OUT, DO_GELU, FULL_TILE, PACK_QK, QK_NORM, RAW_QK>(smY, smB, W, B, OUT, m0, M, tid, wm, wn, lane);
}

template<int N_OUT, bool DO_GELU, bool FULL_TILE>
__global__ __launch_bounds__(512, 2)
void proj_fuse_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ W1,
    __half const* __restrict__ B1,
    __half const* __restrict__ SKIP,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ W2,
    __half const* __restrict__ B2,
    __half* __restrict__ OUT,
    __half* __restrict__ SUM,
    int M) {
    extern __shared__ char sm_raw[];
    __half (*smY)[128] = reinterpret_cast<__half (*)[128]>(sm_raw);
    __half (*smB)[64][64] = reinterpret_cast<__half (*)[64][64]>(sm_raw + 32768);

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const m0 = blockIdx.x * 128;
    if (!FULL_TILE && m0 >= M) return;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const u4 = tid + it * 512;
        int const r = u4 >> 4, c8 = u4 & 15;
        int const gr = m0 + r;
        if (FULL_TILE || gr < M) cp_async_16_cg(&smY[r][swz128(r, c8) * 8], X + static_cast<size_t>(gr) * 128 + c8 * 8);
        else        reinterpret_cast<uint4*>(smY[r])[swz128(r, c8)] = make_uint4(0, 0, 0, 0);
    }
    auto load_w1 = [&](int n_base, int ks, int st) FR_LAMBDA_INLINE {
        int const k_off = ks * 64;
        #pragma unroll
        for (int it = 0; it < 1; ++it) {
            int const u4 = tid + it * 512;
            int const r = u4 >> 3, c8 = u4 & 7;
            cp_async_16_cg(&smB[st][r][swz64(r, c8) * 8], W1 + static_cast<size_t>(n_base + r) * 128 + k_off + c8 * 8);
        }
        cp_async_commit();
    };
    load_w1(0, 0, 0);
    load_w1(0, 1, 1);
    cp_async_wait<1>();
    __syncthreads();

    unsigned acc0[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
    unsigned acc1[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
    auto mma_half = [&](int nh, int ks, int st) FR_LAMBDA_INLINE {
        int const ac_off = ks * 8;
        int const ni_off = nh * 4;
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15);
            int const ac8 = ac_off + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                if constexpr (N_OUT == 256) {
                    int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                    int const bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                    mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
                } else {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                    mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
                }
#else
                {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                    mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
                }
#endif
            }
        }
    };

    mma_half(0, 0, 0);
    cp_async_wait<0>();
    __syncthreads();
    load_w1(64, 0, 0);
    mma_half(0, 1, 1);
    cp_async_wait<0>();
    __syncthreads();
    load_w1(64, 1, 1);
    mma_half(1, 0, 0);
    cp_async_wait<0>();
    __syncthreads();
    mma_half(1, 1, 1);
    __syncthreads();

    // IMMEDIATELY prefetch W2[0] into freed smB[0..1] BEFORE Phase-1 epilogue & Phase-2 LN!
    // Eliminates smSkip, hides W2[0] across epilogue+LN, AND cuts 1 CTA barrier!
    #pragma unroll
    for (int it = 0; it < 1; ++it) {
        int const u4 = tid + it * 512;
        int const r = u4 >> 3, c8 = u4 & 7;
        cp_async_16_cg(&smB[0][r][swz64(r, c8) * 8], W2 + static_cast<size_t>(r) * 128 + c8 * 8);
    }
    cp_async_commit();
    #pragma unroll
    for (int it = 0; it < 1; ++it) {
        int const u4 = tid + it * 512;
        int const r = u4 >> 3, c8 = u4 & 7;
        cp_async_16_cg(&smB[1][r][swz64(r, c8) * 8], W2 + static_cast<size_t>(r) * 128 + 64 + c8 * 8);
    }
    cp_async_commit();

    int const group = lane >> 2;
    int const t4 = lane & 3;
    int const r0 = wm * 16 + group;
    int const r1 = r0 + 8;
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const n_col = nh * 64 + wn * 32;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B1 + n_col + t4 * 8));
        __half2 const bh0 = h2bits(bv.x);
        __half2 const bh1 = h2bits(bv.y);
        __half2 const bh2 = h2bits(bv.z);
        __half2 const bh3 = h2bits(bv.w);
        unsigned u00 = apply_bias_act_h2<false>(acc0[nh*4+0], bh0);
        unsigned u01 = apply_bias_act_h2<false>(acc0[nh*4+1], bh1);
        unsigned u02 = apply_bias_act_h2<false>(acc0[nh*4+2], bh2);
        unsigned u03 = apply_bias_act_h2<false>(acc0[nh*4+3], bh3);
        unsigned u10 = apply_bias_act_h2<false>(acc1[nh*4+0], bh0);
        unsigned u11 = apply_bias_act_h2<false>(acc1[nh*4+1], bh1);
        unsigned u12 = apply_bias_act_h2<false>(acc1[nh*4+2], bh2);
        unsigned u13 = apply_bias_act_h2<false>(acc1[nh*4+3], bh3);
        uint4 const q0 = make_uint4(u00, u01, u02, u03);
        uint4 const q1 = make_uint4(u10, u11, u12, u13);
        int const pcol = n_col + t4 * 8;
        *reinterpret_cast<uint4*>(&smY[r0][proj_inter_col(r0, pcol)]) = q0;
        *reinterpret_cast<uint4*>(&smY[r1][proj_inter_col(r1, pcol)]) = q1;
    }
    __syncthreads();

#if __CUDA_ARCH__ >= 800
    if constexpr (N_OUT == 256) {
        int const j = lane & 15, hw = lane >> 4;
        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw;
            int const gr = m0 + r;
            int const xbit = (r & 1) << 5;
            uint2 const pu0 = *reinterpret_cast<uint2 const*>(&smY[r][(j * 4) ^ xbit]);
            uint2 const pu1 = *reinterpret_cast<uint2 const*>(&smY[r][((j + 16) * 4) ^ xbit]);
            uint2 const su0 = (FULL_TILE || gr < M) ? __ldg(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + j) : make_uint2(0u, 0u);
            uint2 const su1 = (FULL_TILE || gr < M) ? __ldg(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + j + 16) : make_uint2(0u, 0u);
            __half2 const r0h = __hadd2(h2bits(pu0.x), h2bits(su0.x));
            __half2 const r1h = __hadd2(h2bits(pu0.y), h2bits(su0.y));
            __half2 const r2h = __hadd2(h2bits(pu1.x), h2bits(su1.x));
            __half2 const r3h = __hadd2(h2bits(pu1.y), h2bits(su1.y));
            if (FULL_TILE || gr < M) {
                uint2 sum_u0, sum_u1;
                reinterpret_cast<__half2*>(&sum_u0)[0] = r0h;
                reinterpret_cast<__half2*>(&sum_u0)[1] = r1h;
                reinterpret_cast<__half2*>(&sum_u1)[0] = r2h;
                reinterpret_cast<__half2*>(&sum_u1)[1] = r3h;
                uint2* dst = reinterpret_cast<uint2*>(SUM + static_cast<size_t>(gr) * 128);
                dst[j] = sum_u0;
                dst[j + 16] = sum_u1;
            }
            float2 const rf0 = __half22float2(r0h), rf1 = __half22float2(r1h);
            float2 const rf2 = __half22float2(r2h), rf3 = __half22float2(r3h);
            float const f0 = rf0.x, f1 = rf0.y, f2 = rf1.x, f3 = rf1.y;
            float const g0 = rf2.x, g1 = rf2.y, g2 = rf3.x, g3 = rf3.y;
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

            uint2 const lw_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j);
            uint2 const lb_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j);
            float2 const lw0 = __half22float2(h2bits(lw_u0.x)), lw1 = __half22float2(h2bits(lw_u0.y));
            float2 const lb0 = __half22float2(h2bits(lb_u0.x)), lb1 = __half22float2(h2bits(lb_u0.y));
            uint2 y_u0;
            reinterpret_cast<__half2*>(&y_u0)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
            reinterpret_cast<__half2*>(&y_u0)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));

            uint2 const lw_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j + 16);
            uint2 const lb_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j + 16);
            float2 const lw2 = __half22float2(h2bits(lw_u1.x)), lw3 = __half22float2(h2bits(lw_u1.y));
            float2 const lb2 = __half22float2(h2bits(lb_u1.x)), lb3 = __half22float2(h2bits(lb_u1.y));
            uint2 y_u1;
            reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
            reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));

            __syncwarp();
            int const c8_0 = swz128(r, j >> 1);
            int const c8_1 = swz128(r, (j + 16) >> 1);
            *reinterpret_cast<uint2*>(&smY[r][c8_0 * 8 + (j & 1) * 4]) = y_u0;
            *reinterpret_cast<uint2*>(&smY[r][c8_1 * 8 + (j & 1) * 4]) = y_u1;
        }
    } else
#endif
    {    uint2 const lw_u = __ldg(reinterpret_cast<uint2 const*>(ln_w) + lane);
    uint2 const lb_u = __ldg(reinterpret_cast<uint2 const*>(ln_b) + lane);
    __half2 const* lwh = reinterpret_cast<__half2 const*>(&lw_u);
    __half2 const* lbh = reinterpret_cast<__half2 const*>(&lb_u);
    float2 const lw0 = __half22float2(lwh[0]), lw1 = __half22float2(lwh[1]);
    float2 const lb0 = __half22float2(lbh[0]), lb1 = __half22float2(lbh[1]);

    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        int const r = warp * 8 + ri;
        int const gr = m0 + r;
        uint2 const pu = *reinterpret_cast<uint2 const*>(&smY[r][(lane * 4) ^ ((r & 1) << 5)]);
        uint2 const su = (FULL_TILE || gr < M) ? __ldg(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + lane) : make_uint2(0u, 0u);
        __half2 const* ph = reinterpret_cast<__half2 const*>(&pu);
        __half2 const* sh = reinterpret_cast<__half2 const*>(&su);
        __half2 const r0h = __hadd2(ph[0], sh[0]);
        __half2 const r1h = __hadd2(ph[1], sh[1]);
        if (FULL_TILE || gr < M) {
            uint2 sum_u;
            reinterpret_cast<__half2*>(&sum_u)[0] = r0h;
            reinterpret_cast<__half2*>(&sum_u)[1] = r1h;
            reinterpret_cast<uint2*>(SUM + static_cast<size_t>(gr) * 128)[lane] = sum_u;
        }
        float2 const rf0 = __half22float2(r0h), rf1 = __half22float2(r1h);
        float const f0 = rf0.x, f1 = rf0.y, f2 = rf1.x, f3 = rf1.y;
        float sum = f0 + f1 + f2 + f3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        float const mean = sum * (1.0f / 128.0f);
        float const d0 = f0 - mean, d1 = f1 - mean, d2 = f2 - mean, d3 = f3 - mean;
        float sq = d0*d0 + d1*d1 + d2*d2 + d3*d3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
        uint2 y_u;
        reinterpret_cast<__half2*>(&y_u)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
        reinterpret_cast<__half2*>(&y_u)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
        __syncwarp();
        int const c8 = swz128(r, lane >> 1);
        *reinterpret_cast<uint2*>(&smY[r][c8 * 8 + (lane & 1) * 4]) = y_u;
    }
    }
    cp_async_wait<1>();
    __syncthreads();

    matmul_smY_shfl<N_OUT, DO_GELU, FULL_TILE>(smY, smB, W2, B2, OUT, m0, M, tid, wm, wn, lane);
}

class NormGemmPackedPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_out_{448}, do_gelu_{0}, hwc8_{0};
    PluginField f_[3]; PluginFieldCollection fc_{3, f_};
    void init_f() noexcept {
        f_[0] = {"n_out", &n_out_, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", &do_gelu_, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
    }
public:
    NormGemmPackedPlugin(int32_t n, int32_t g, int32_t h = 0) : n_out_(n), do_gelu_(g), hwc8_(h) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) NormGemmPackedPlugin(n_out_, do_gelu_, hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_NormGemmPacked"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 5) return 1; out[0] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& eb) noexcept override {
        if (!in || !out || ni != 5 || no != 1 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0]; out[0].d[hwc8_ ? 1 : 3] = eb.constant(n_out_); return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 5 || no != 1 || p < 0 || p > 5) return false;
        bool const is_act = (p == 0 || p == 5);
        if (is_act ? !fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        return io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 5 && no == 1 && in[0].desc.dims.d[hwc8_ ? 1 : 3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        if (cudaFuncSetAttribute(norm_gemm_kernel<448, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<256, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<256, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<128, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<448, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<256, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<256, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<128, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
            return 1;
        }
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[0] * inDesc[0].dims.d[hwc8_ ? 2 : 1] * inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const grid = (M + 127) / 128;
        auto* X  = static_cast<__half const*>(in[0]);
        auto* lw = static_cast<__half const*>(in[1]);
        auto* lb = static_cast<__half const*>(in[2]);
        auto* W  = static_cast<__half const*>(in[3]);
        auto* B  = static_cast<__half const*>(in[4]);
        auto* O  = static_cast<__half*>(out[0]);
        if ((M & 127) == 0) {
            if (n_out_ == 448)                  norm_gemm_kernel<448, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 256 && do_gelu_) norm_gemm_kernel<256, true,  true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 256)             norm_gemm_kernel<256, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 128)             norm_gemm_kernel<128, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else return 1;
        } else {
            if (n_out_ == 448)                  norm_gemm_kernel<448, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 256 && do_gelu_) norm_gemm_kernel<256, true,  false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 256)             norm_gemm_kernel<256, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 128)             norm_gemm_kernel<128, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else return 1;
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class ProjFusePackedPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_out_{256}, do_gelu_{1};
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
    void init_f() noexcept {
        f_[0] = {"n_out", &n_out_, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", &do_gelu_, PluginFieldType::kINT32, 1};
    }
public:
    ProjFusePackedPlugin(int32_t n, int32_t g) : n_out_(n), do_gelu_(g) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ProjFusePackedPlugin(n_out_, do_gelu_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_ProjFusePacked"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 2 || ni != 8) return 1; out[0] = DataType::kHALF; out[1] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& eb) noexcept override {
        if (!in || !out || ni != 8 || no != 2 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0]; out[0].d[3] = eb.constant(n_out_); out[1] = in[3]; return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 8 || no != 2 || p < 0 || p > 9 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        return io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 8 && no == 2 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        if (cudaFuncSetAttribute(proj_fuse_kernel<448, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(proj_fuse_kernel<256, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(proj_fuse_kernel<256, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(proj_fuse_kernel<448, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(proj_fuse_kernel<256, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(proj_fuse_kernel<256, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
            return 1;
        }
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[0] * inDesc[0].dims.d[1] * inDesc[0].dims.d[2]);
        int const grid = (M + 127) / 128;
        auto* X  = static_cast<__half const*>(in[0]);
        auto* W1 = static_cast<__half const*>(in[1]);
        auto* B1 = static_cast<__half const*>(in[2]);
        auto* SK = static_cast<__half const*>(in[3]);
        auto* lw = static_cast<__half const*>(in[4]);
        auto* lb = static_cast<__half const*>(in[5]);
        auto* W2 = static_cast<__half const*>(in[6]);
        auto* B2 = static_cast<__half const*>(in[7]);
        auto* O  = static_cast<__half*>(out[0]);
        auto* S  = static_cast<__half*>(out[1]);
        if ((M & 127) == 0) {
            if (n_out_ == 448)                  proj_fuse_kernel<448, false, true><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else if (n_out_ == 256 && do_gelu_) proj_fuse_kernel<256, true,  true><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else if (n_out_ == 256)             proj_fuse_kernel<256, false, true><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else return 1;
        } else {
            if (n_out_ == 448)                  proj_fuse_kernel<448, false, false><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else if (n_out_ == 256 && do_gelu_) proj_fuse_kernel<256, true,  false><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else if (n_out_ == 256)             proj_fuse_kernel<256, false, false><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else return 1;
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class NormGemmPackedCreator final : public IPluginCreatorV3One {
    PluginField f_[3]; PluginFieldCollection fc_{3, f_};
public:
    NormGemmPackedCreator() {
        f_[0] = {"n_out", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_NormGemmPacked"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t n = 448, g = 0, h = 0;
        if (fc) for (int i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "n_out")) n = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "do_gelu")) g = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) NormGemmPackedPlugin(n, g, h);
    }
};
class ProjFusePackedCreator final : public IPluginCreatorV3One {
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
public:
    ProjFusePackedCreator() {
        f_[0] = {"n_out", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_ProjFusePacked"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t n = 256, g = 1;
        if (fc) for (int i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "n_out")) n = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "do_gelu")) g = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) ProjFusePackedPlugin(n, g);
    }
};
class NormGemmAttnPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_out_{448}, do_gelu_{0}, hwc8_{0}, qk_norm_{0};
    bool use_bn128_{false};
    PluginField f_[4]; PluginFieldCollection fc_{4, f_};
    void init_f() noexcept {
        f_[0] = {"n_out", &n_out_, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", &do_gelu_, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
        f_[3] = {"qk_norm", &qk_norm_, PluginFieldType::kINT32, 1};
    }
public:
    NormGemmAttnPlugin(int32_t n, int32_t g, int32_t h = 0, int32_t qn = 0) : n_out_(n), do_gelu_(g), hwc8_(h), qk_norm_(qn) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) NormGemmAttnPlugin(n_out_, do_gelu_, hwc8_, qk_norm_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_NormGemmAttn"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 5) return 1; out[0] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& eb) noexcept override {
        if (!in || !out || ni != 5 || no != 1 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0]; out[0].d[hwc8_ ? 1 : 3] = eb.constant(448); return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 5 || no != 1 || p < 0 || p > 5) return false;
        bool const is_act = (p == 0 || p == 5);
        if (is_act ? !fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        return io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 5 && no == 1 && n_out_ == 448 && do_gelu_ == 0 && in[0].desc.dims.d[hwc8_ ? 1 : 3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        {
            int dev = 0, l2 = 64 * 1024 * 1024, maj = 0;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            }
            use_bn128_ = (l2 > 0 && l2 < 16 * 1024 * 1024 && maj >= 8);
        }
        if (cudaFuncSetAttribute(norm_gemm_448_bn128_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_448_bn128_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<448, false, true,  true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<448, false, false, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<448, false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<448, false, true,  true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<448, false, false, true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(norm_gemm_kernel<448, false, false, false, true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
            return 1;
        }
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[0] * inDesc[0].dims.d[hwc8_ ? 2 : 1] * inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const grid = (M + 127) / 128;
        auto* X  = static_cast<__half const*>(in[0]);
        auto* lw = static_cast<__half const*>(in[1]);
        auto* lb = static_cast<__half const*>(in[2]);
        auto* W  = static_cast<__half const*>(in[3]);
        auto* B  = static_cast<__half const*>(in[4]);
        auto* O  = static_cast<__half*>(out[0]);
        if (qk_norm_) {
            if ((M & 127) == 0)    norm_gemm_kernel<448, false, true,  true,  true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if ((M & 7) == 0) norm_gemm_kernel<448, false, false, true,  true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else                   norm_gemm_kernel<448, false, false, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        } else if (use_bn128_ && (M & 127) == 0) norm_gemm_448_bn128_kernel<true ><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        else if (use_bn128_ && (M & 7) == 0)     norm_gemm_448_bn128_kernel<false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        else if ((M & 127) == 0)                 norm_gemm_kernel<448, false, true,  true,  false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        else if ((M & 7) == 0)                   norm_gemm_kernel<448, false, false, true,  false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        else                                     norm_gemm_kernel<448, false, false, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class NormGemmAttnCreator final : public IPluginCreatorV3One {
    PluginField f_[4]; PluginFieldCollection fc_{4, f_};
public:
    NormGemmAttnCreator() {
        f_[0] = {"n_out", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"qk_norm", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_NormGemmAttn"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t n = 448, g = 0, h = 0, qn = 0;
        if (fc) for (int i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "n_out")) n = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "do_gelu")) g = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "qk_norm")) qn = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) NormGemmAttnPlugin(n, g, h, qn);
    }
};

static NormGemmPackedCreator g_ng;
static ProjFusePackedCreator g_pf;
static NormGemmAttnCreator g_ng_attn;
} // namespace lg_norm_gemm

namespace lg_norm_gemm_host {
static bool g_ng_use_bn128 = false;
int init_norm_gemm_attn() noexcept {
    { int dev = 0, l2 = 64*1024*1024, maj = 0; if (cudaGetDevice(&dev) == cudaSuccess) { cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev); cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev); } g_ng_use_bn128 = (l2 > 0 && l2 < 16*1024*1024 && maj >= 8); }
    if (cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_near4_fused_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_near4_fused_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_448_bn128_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_448_bn128_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_kernel<448, false, true,  true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_kernel<448, false, false, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_kernel<448, false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_kernel<448, false, true, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_kernel<448, false, true,  true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_kernel<448, false, false, true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(lg_norm_gemm::norm_gemm_kernel<448, false, false, false, true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
        return 1;
    }
    return 0;
}
int launch_norm_gemm_attn(
    __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half* O, int M,
    int pack_qk, cudaStream_t stream, int qk_norm) noexcept {
    int const grid = (M + 127) / 128;
    if (!qk_norm) {
        if (!pack_qk || M!=288*288) return 1;
        lg_norm_gemm::norm_gemm_kernel<448,false,true,true,true,true><<<grid,512,49152,stream>>>(X,lw,lb,W,B,O,M);
    } else if (qk_norm) {
        if (pack_qk && (M & 127) == 0)
            lg_norm_gemm::norm_gemm_kernel<448, false, true,  true,  true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        else if (pack_qk && (M & 7) == 0)
            lg_norm_gemm::norm_gemm_kernel<448, false, false, true,  true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        else
            lg_norm_gemm::norm_gemm_kernel<448, false, false, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    } else if (g_ng_use_bn128 && pack_qk && (M & 127) == 0)
        lg_norm_gemm::norm_gemm_448_bn128_kernel<true ><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    else if (g_ng_use_bn128 && pack_qk && (M & 7) == 0)
        lg_norm_gemm::norm_gemm_448_bn128_kernel<false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    else if (pack_qk && (M & 127) == 0)
        lg_norm_gemm::norm_gemm_kernel<448, false, true,  true,  false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    else if (pack_qk && (M & 7) == 0)
        lg_norm_gemm::norm_gemm_kernel<448, false, false, true,  false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    else
        lg_norm_gemm::norm_gemm_kernel<448, false, false, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

int launch_norm_gemm_near2(
    int shift, __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, int H, int W_img, cudaStream_t stream) noexcept {
    int const sh = shift ? 4 : 0;
    int const nwin = ((H + sh + 7) >> 3) * ((W_img + sh + 7) >> 3);
    if (sh == 0) lg_norm_gemm::norm_gemm_near2_fused_kernel<0><<<nwin, 256, 0, stream>>>(X, lw, lb, W, B, pq_n, pk_n, QKVG_far, O_out, H, W_img);
    else         lg_norm_gemm::norm_gemm_near2_fused_kernel<4><<<nwin, 256, 0, stream>>>(X, lw, lb, W, B, pq_n, pk_n, QKVG_far, O_out, H, W_img);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}


int launch_norm_gemm_near_any(
    int n_near, int shift, __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, int H, int W_img, cudaStream_t stream) noexcept {
    if (n_near!=2 || shift!=0 || H!=288 || W_img!=288) return 1;
    lg_norm_gemm::dualwindow<<<648,512,49152,stream>>>(X,lw,lb,W,B,QKVG_far,pq_n,pk_n,O_out);
    return cudaGetLastError()==cudaSuccess ? 0 : 1;
}

// Only Six_DuoGate calls this. The plugin checks full-band 288x288,
// unshifted 2-near/2-far and the packed regq contract before enqueue.
int launch_norm_gemm_near_gate(
    __half const* y, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, __half const* z, __half const* gate,
    __half* X_out, cudaStream_t stream) noexcept {
    lg_norm_gemm::dualwindow_gate<<<648, 512, 49152, stream>>>(
        y, lw, lb, W, B, QKVG_far, pq_n, pk_n, O_out, z, gate, X_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

}  // namespace lg_norm_gemm_host

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_late_norm_gemm(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const cs[] = { &lg_norm_gemm::g_ng, &lg_norm_gemm::g_pf, &lg_norm_gemm::g_ng_attn };
    nb = 3; return cs;
}

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return fr_get_creators_late_norm_gemm(nb);
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
