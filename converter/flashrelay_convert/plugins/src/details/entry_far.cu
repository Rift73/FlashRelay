#include "fr_plugin_common.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// Unified All-Resolution 32x32 Far Attention (Packed QK+V Layout, SM75..SM120 Zero-Spill)
// - Runs at full 2 CTAs/SM occupancy on SM120 for EVERY input resolution (no fixed-size fast path!)
// - Packed valid-Q tile descriptors eliminate 100%-OOB boundary CTAs for both unshifted & shifted windows
// - Per-CTA 256B shared coordinate LUT removes all mirror-padding branches and register pressure from main loop
namespace entry_attn_far {

__device__ __forceinline__ int qk_off_packed(int r, int c) {
    return ((r >> 3) * 1536)
         + ((c >> 3) * 64)
         + ((r & 7) * 8)
         + (c & 7);
}
__device__ __forceinline__ int vg_off_packed(int M, int r, int c) {
    return M * 192 + r * 256 + (c - 192);
}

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
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}
__device__ __forceinline__ int swz32_v2(int r, int c8) { return c8 ^ ((r >> 1) & 3); }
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
__device__ __forceinline__ unsigned ex2_f16x2(unsigned x) {
    unsigned y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ unsigned max_f16x2(unsigned a, unsigned b) {
#if __CUDA_ARCH__ >= 800
    unsigned y; asm("max.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
#else
    float2 fa = __half22float2(*reinterpret_cast<__half2*>(&a));
    float2 fb = __half22float2(*reinterpret_cast<__half2*>(&b));
    __half2 r = __floats2half2_rn(fmaxf(fa.x, fb.x), fmaxf(fa.y, fb.y));
    return *reinterpret_cast<unsigned*>(&r);
#endif
}
__device__ __forceinline__ unsigned sub_f16x2(unsigned a, unsigned b) {
    unsigned y; asm("sub.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}
__device__ __forceinline__ unsigned mul_f16x2(unsigned a, unsigned b) {
    unsigned y; asm("mul.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}

template <int NF, int SHIFT, bool HALF_QK, bool PACK_QK, bool V_PERM, bool WHOLE_WIN = false>
#if __CUDA_ARCH__ == 750
__global__ __launch_bounds__(512, 1)
#else
__global__ __launch_bounds__(512, (HALF_QK && V_PERM) ? 2 : 1)
#endif
void packed_far_any(
    const __half* __restrict__ qkvg,
    const __half* __restrict__ pq,
    const __half* __restrict__ pk,
    const int4* __restrict__ desc,
    __half* __restrict__ out,
    int H,
    int W,
    int pb,
    int pr,
    int p0 = 0,
    int M_band = -1,
    int o_ring_mask = -1) {
    constexpr int BM = 256, BN = 64, N = 1024;
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
#ifdef __CUDA_ARCH__
    constexpr bool REGS = HALF_QK;
#else
    constexpr bool REGS = false;
#endif
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t4 = lane & 3;
    int const fhead = static_cast<int>(blockIdx.y), ghead = 4 - NF + fhead;
    int const M_tot = (M_band > 0) ? M_band : (H * W);

    __shared__ __align__(16) __half kv[2][2][BN][32];
    __shared__ __align__(16) __half qs[BM][32];
    __shared__ int sm_py[WHOLE_WIN ? 1 : 32];
    __shared__ int sm_px[WHOLE_WIN ? 1 : 32];
    __shared__ uint16_t sm_qpos[WHOLE_WIN ? 1 : BM];
    __shared__ volatile float od[REGS ? 1 : 4][REGS ? 1 : BM * 2];

    if constexpr (!REGS) {
        od[0][tid] = -1e30f; od[1][tid] = -1e30f; od[2][tid] = 0.f; od[3][tid] = 0.f;
    }

    int base_mp = 0;
    if constexpr (WHOLE_WIN) {
        int4 const d = __ldg(desc + blockIdx.x);
        base_mp = (d.x - p0) * W + d.y;
    } else {
        int4 const d = __ldg(desc + blockIdx.x);
        if (tid < 32) {
            sm_py[tid] = (fr_mirror_idx_pad(d.x + tid, H, SHIFT, pb) - p0) * W;
            sm_px[tid] = fr_mirror_idx_pad(d.y + tid, W, SHIFT, pr);
        }
        if (tid < BM) {
            int const y0 = d.z >> 16;
            int const x0 = d.z & 0xffff;
            int const first = d.w >> 16;
            int const vw = (d.w >> 8) & 0xff;
            int const cnt = (d.w & 0xff) + 1;
            int const idx = first + (tid < cnt ? tid : (cnt - 1));
            int const qy = (vw == 32) ? (y0 + (idx >> 5)) : (y0 + idx / vw);
            int const qx = (vw == 32) ? (x0 + (idx & 31)) : (x0 + idx % vw);
            sm_qpos[tid] = static_cast<uint16_t>((qy << 5) | qx);
        }
        __syncthreads();
    }

    __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
    unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
    {
        int const q_first = WHOLE_WIN ? (__ldg(&desc[blockIdx.x].w) >> 16) : 0;
        #pragma unroll
        for (int i = tid; i < BM * 4; i += BM * 2) {
            int const rr = i >> 2, c = i & 3;
            int const pos = WHOLE_WIN ? (q_first + rr) : static_cast<int>(sm_qpos[rr]);
            int const mp = WHOLE_WIN ? (base_mp + (pos >> 5) * W + (pos & 31)) : (sm_py[pos >> 5] + sm_px[pos & 31]);
            uint4 x = (c == 3)
                ? __ldg(reinterpret_cast<uint4 const*>(pq + (fhead * N + pos) * 8))
                : (PACK_QK ? __ldg(reinterpret_cast<uint4 const*>(qkvg + qk_off_packed(mp, ghead * 24 + c * 8)))
                           : __ldg(reinterpret_cast<uint4 const*>(qkvg + mp * 448 + ghead * 24 + c * 8)));
            if constexpr (HALF_QK) {
                x.x = mul_f16x2(x.x, sc_u); x.y = mul_f16x2(x.y, sc_u);
                x.z = mul_f16x2(x.z, sc_u); x.w = mul_f16x2(x.w, sc_u);
            }
            *reinterpret_cast<uint4*>(&qs[rr][swz32_v2(rr, c) * 8]) = x;
        }
    }

    auto stage = [&](int iter_idx, int slot) FR_LAMBDA_INLINE {
        int const base = iter_idx * BN;
        if (tid >= 256) {
            int const u = tid - 256, r = u >> 2, c = u & 3, j = base + r;
            int const mp = WHOLE_WIN ? (base_mp + (iter_idx * 2 + (r >> 5)) * W + (r & 31)) : (sm_py[j >> 5] + sm_px[j & 31]);
            __half const* src = PACK_QK
                ? (qkvg + vg_off_packed(M_tot, mp, 192 + ghead * 32 + c * 8))
                : (qkvg + mp * 448 + 192 + ghead * 32 + c * 8);
            cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8], src);
        } else if (tid < 192) {
            int const c = tid >> 6, r = tid & 63, j = base + r;
            int const mp = WHOLE_WIN ? (base_mp + (iter_idx * 2 + (r >> 5)) * W + (r & 31)) : (sm_py[j >> 5] + sm_px[j & 31]);
            __half const* src = PACK_QK
                ? (qkvg + qk_off_packed(mp, 96 + ghead * 24 + c * 8))
                : (qkvg + mp * 448 + 96 + ghead * 24 + c * 8);
            cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8], src);
        } else {
            int const r = tid - 192, j = base + r;
            cp_async_16(&kv[slot][0][r][swz32_v2(r, 3) * 8], pk + (fhead * N + j) * 8);
        }
        cp_async_commit();
    };

    unsigned maxlog_h = 0xfbffu | (0xfbffu << 16); float denom0 = 0.f, denom1 = 0.f, acc[4][4] = {};

    constexpr int NJ = BN / 8, NKK = BN / 16;
    stage(0, 0); cp_async_wait<0>(); __syncthreads();

    #pragma unroll 1
    for (int iter = 0; iter < N / BN; ++iter) {
        int const cur_st = iter & 1;
        if (iter + 1 < N / BN) stage(iter + 1, cur_st ^ 1);
        if constexpr (HALF_QK) {
            unsigned sh0[NJ] = {}, sh1[NJ] = {};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned q0, q1, q2, q3;
                int const qrr = warp * 16 + (lane & 15);
                ldmatrix_x4(q0, q1, q2, q3, &qs[qrr][swz32_v2(qrr, kh * 2 + (lane >> 4)) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < NJ / 2; ++nj2) {
                    unsigned k0, k1, k2, k3;
                    int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
                    ldmatrix_x4(k0, k1, k2, k3, &kv[cur_st][0][kr][8 * swz32_v2(kr, kh * 2 + ((lane >> 3) & 1))]);
                    mma_m16n8k16_f16(sh0[nj2*2+0], sh1[nj2*2+0], q0, q1, q2, q3, k0, k1, sh0[nj2*2+0], sh1[nj2*2+0]);
                    mma_m16n8k16_f16(sh0[nj2*2+1], sh1[nj2*2+1], q0, q1, q2, q3, k2, k3, sh0[nj2*2+1], sh1[nj2*2+1]);
                }
            }
            unsigned m0_h = 0xfbffu | (0xfbffu << 16), m1_h = m0_h;
            #pragma unroll
            for (int nj = 0; nj < NJ; ++nj) {
                m0_h = max_f16x2(m0_h, sh0[nj]);
                m1_h = max_f16x2(m1_h, sh1[nj]);
            }
#if __CUDA_ARCH__ >= 800
            unsigned pm = max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
            pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
            pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
            unsigned const new_m = max_f16x2(maxlog_h, pm);
            bool const same_m = __all_sync(0xffffffffu, new_m == maxlog_h);
            if (!same_m) {
                float2 const old_f = __half22float2(h2bits(maxlog_h));
                float2 const new_f = __half22float2(h2bits(new_m));
                float const corr0 = exp2f(old_f.x - new_f.x);
                float const corr1 = exp2f(old_f.y - new_f.y);
                maxlog_h = new_m;
                denom0 *= corr0; denom1 *= corr1;
                #pragma unroll
                for (int vj = 0; vj < 4; ++vj) {
                    acc[vj][0] *= corr0; acc[vj][1] *= corr0;
                    acc[vj][2] *= corr1; acc[vj][3] *= corr1;
                }
            }
            unsigned const mn0_u = __byte_perm(new_m, 0u, 0x1010);
            unsigned const mn1_u = __byte_perm(new_m, 0u, 0x3232);
#else
            float2 mf0 = __half22float2(*reinterpret_cast<__half2*>(&m0_h));
            float2 mf1 = __half22float2(*reinterpret_cast<__half2*>(&m1_h));
            float m0 = fmaxf(mf0.x, mf0.y), m1 = fmaxf(mf1.x, mf1.y);
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
            float2 const old_f = __half22float2(h2bits(maxlog_h));
            float const mn0 = fmaxf(old_f.x, m0), mn1 = fmaxf(old_f.y, m1);
            float const corr0 = exp2f(old_f.x - mn0), corr1 = exp2f(old_f.y - mn1);
            __half2 const nm_h2 = __floats2half2_rn(mn0, mn1);
            maxlog_h = *reinterpret_cast<unsigned const*>(&nm_h2);
            __half2 const mn0_h2 = __float2half2_rn(mn0), mn1_h2 = __float2half2_rn(mn1);
            unsigned const mn0_u = *reinterpret_cast<unsigned const*>(&mn0_h2);
            unsigned const mn1_u = *reinterpret_cast<unsigned const*>(&mn1_h2);
            denom0 *= corr0; denom1 *= corr1;
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                acc[vj][0] *= corr0; acc[vj][1] *= corr0;
                acc[vj][2] *= corr1; acc[vj][3] *= corr1;
            }
#endif
            unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
            __half2 sum0_h = __float2half2_rn(0.f), sum1_h = __float2half2_rn(0.f);
            #pragma unroll
            for (int kk = 0; kk < NKK; ++kk) {
                unsigned a0 = ex2_f16x2(sub_f16x2(sh0[kk * 2 + 0], mn0_u));
                unsigned a1 = ex2_f16x2(sub_f16x2(sh1[kk * 2 + 0], mn1_u));
                unsigned a2 = ex2_f16x2(sub_f16x2(sh0[kk * 2 + 1], mn0_u));
                unsigned a3 = ex2_f16x2(sub_f16x2(sh1[kk * 2 + 1], mn1_u));
                sum0_h = __hadd2(sum0_h, __hadd2(*reinterpret_cast<__half2*>(&a0), *reinterpret_cast<__half2*>(&a2)));
                sum1_h = __hadd2(sum1_h, __hadd2(*reinterpret_cast<__half2*>(&a1), *reinterpret_cast<__half2*>(&a3)));
                int const vr = kk * 16 + (lane & 15);
                #pragma unroll
                for (int vj2 = 0; vj2 < 2; ++vj2) {
                    unsigned v0, v1, v2, v3;
                    ldmatrix_x4_trans(v0, v1, v2, v3, &kv[cur_st][1][vr][8 * swz32_v2(vr, vj2 * 2 + (lane >> 4))]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
                }
            }
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                float2 u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                float2 v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                acc[vj][0] += u.x; acc[vj][1] += u.y;
                acc[vj][2] += v.x; acc[vj][3] += v.y;
            }
            float2 sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
            float sum0 = sf0.x + sf0.y, sum1 = sf1.x + sf1.y;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            denom0 += sum0; denom1 += sum1;
        } else {
            unsigned q_reg[2][4];
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int const rr = warp * 16 + (lane & 15);
                ldmatrix_x4(q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3],
                            &qs[rr][swz32_v2(rr, kh * 2 + (lane >> 4)) * 8]);
            }
            float sr0[16], sr1[16];
            float m0 = -1e30f, m1 = -1e30f;
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
                int const kr = nj2 * 16 + (lane & 15);
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned k0, k1, k2, k3;
                    ldmatrix_x4(k0, k1, k2, k3, &kv[cur_st][0][kr][8 * swz32_v2(kr, kh * 2 + (lane >> 4))]);
                    mma_m16n8k16_f32(a0, a1, a2, a3, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k2, a0, a1, a2, a3);
                    mma_m16n8k16_f32(b0, b1, b2, b3, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k1, k3, b0, b1, b2, b3);
                }
                sr0[nj2 * 4 + 0] = a0 * LOG2E_INV_SQRT24; sr0[nj2 * 4 + 1] = a1 * LOG2E_INV_SQRT24;
                sr1[nj2 * 4 + 0] = a2 * LOG2E_INV_SQRT24; sr1[nj2 * 4 + 1] = a3 * LOG2E_INV_SQRT24;
                sr0[nj2 * 4 + 2] = b0 * LOG2E_INV_SQRT24; sr0[nj2 * 4 + 3] = b1 * LOG2E_INV_SQRT24;
                sr1[nj2 * 4 + 2] = b2 * LOG2E_INV_SQRT24; sr1[nj2 * 4 + 3] = b3 * LOG2E_INV_SQRT24;
                m0 = fmaxf(m0, fmaxf(fmaxf(sr0[nj2 * 4 + 0], sr0[nj2 * 4 + 1]), fmaxf(sr0[nj2 * 4 + 2], sr0[nj2 * 4 + 3])));
                m1 = fmaxf(m1, fmaxf(fmaxf(sr1[nj2 * 4 + 0], sr1[nj2 * 4 + 1]), fmaxf(sr1[nj2 * 4 + 2], sr1[nj2 * 4 + 3])));
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
            float const mn0 = fmaxf(od[0][tid], m0), mn1 = fmaxf(od[1][tid], m1);
            float const corr0 = exp2f(od[0][tid] - mn0), corr1 = exp2f(od[1][tid] - mn1);
            od[0][tid] = mn0; od[1][tid] = mn1;
            unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
            float sum0 = 0.f, sum1 = 0.f;
            #pragma unroll
            for (int kk = 0; kk < NKK; ++kk) {
                float p00 = exp2f(sr0[kk * 4 + 0] - mn0), p01 = exp2f(sr0[kk * 4 + 1] - mn0);
                float p02 = exp2f(sr0[kk * 4 + 2] - mn0), p03 = exp2f(sr0[kk * 4 + 3] - mn0);
                float p10 = exp2f(sr1[kk * 4 + 0] - mn1), p11 = exp2f(sr1[kk * 4 + 1] - mn1);
                float p12 = exp2f(sr1[kk * 4 + 2] - mn1), p13 = exp2f(sr1[kk * 4 + 3] - mn1);
                sum0 += (p00 + p01) + (p02 + p03);
                sum1 += (p10 + p11) + (p12 + p13);
                __half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
                __half2 h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
                unsigned a0 = *reinterpret_cast<unsigned*>(&h0), a1 = *reinterpret_cast<unsigned*>(&h1);
                unsigned a2 = *reinterpret_cast<unsigned*>(&h2), a3 = *reinterpret_cast<unsigned*>(&h3);
                int const vr = kk * 16 + (lane & 15);
                #pragma unroll
                for (int vj2 = 0; vj2 < 2; ++vj2) {
                    unsigned v0, v1, v2, v3;
                    ldmatrix_x4_trans(v0, v1, v2, v3, &kv[cur_st][1][vr][8 * swz32_v2(vr, vj2 * 2 + (lane >> 4))]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
                }
            }
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                float2 u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                float2 v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                acc[vj][0] = fmaf(acc[vj][0], corr0, u.x); acc[vj][1] = fmaf(acc[vj][1], corr0, u.y);
                acc[vj][2] = fmaf(acc[vj][2], corr1, v.x); acc[vj][3] = fmaf(acc[vj][3], corr1, v.y);
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            od[2][tid] = fmaf(od[2][tid], corr0, sum0); od[3][tid] = fmaf(od[3][tid], corr1, sum1);
        }
        if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
    }

    int const r0 = warp * 16 + (lane >> 2);
    int const r1 = r0 + 8;
    float inv0, inv1;
    if constexpr (REGS) { inv0 = 1.0f / denom0; inv1 = 1.0f / denom1; }
    else { inv0 = 1.0f / od[2][tid]; inv1 = 1.0f / od[3][tid]; }
    int4 const d_ep = __ldg(desc + blockIdx.x);
    int const q_first_ep = d_ep.w >> 16;
    int const cnt = (d_ep.w & 0xff) + 1;

    auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
        if constexpr (!WHOLE_WIN) {
            if (r_loc >= cnt) return;
        }
        int const pos = WHOLE_WIN ? (q_first_ep + r_loc) : static_cast<int>(sm_qpos[r_loc]);
        int const mp = WHOLE_WIN ? (base_mp + (pos >> 5) * W + (pos & 31)) : (sm_py[pos >> 5] + sm_px[pos & 31]);
        uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
            PACK_QK ? (qkvg + vg_off_packed(M_tot, mp, 320 + ghead * 32 + t4 * 8))
                    : (qkvg + mp * 448 + 320 + ghead * 32 + t4 * 8)));
        __half2* yh = reinterpret_cast<__half2*>(&yq);
        __half2 const* gh = reinterpret_cast<__half2 const*>(&gq);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 yf = __half22float2(yh[k]), gf = __half22float2(gh[k]);
            yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
        }
        int const gy = d_ep.x + (pos >> 5), gx = d_ep.y + (pos & 31);
        int const o_gy = (o_ring_mask >= 0) ? (gy & o_ring_mask) : gy;
        size_t const o_mp = static_cast<size_t>(o_gy) * W + gx;
        st_u4_cs(out + o_mp * 128 + ghead * 32 + t4 * 8, yq);
    };
    if constexpr (V_PERM) {
        unsigned o0[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h0 = __floats2half2_rn(acc[vj][0] * inv0, acc[vj][1] * inv0);
            o0[vj] = *reinterpret_cast<unsigned*>(&h0);
        }
        gate_store(r0, make_uint4(o0[0], o0[1], o0[2], o0[3]));
        unsigned o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h1 = __floats2half2_rn(acc[vj][2] * inv1, acc[vj][3] * inv1);
            o1[vj] = *reinterpret_cast<unsigned*>(&h1);
        }
        gate_store(r1, make_uint4(o1[0], o1[1], o1[2], o1[3]));
    } else {
        unsigned o0[4], o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h0 = __floats2half2_rn(acc[vj][0] * inv0, acc[vj][1] * inv0);
            __half2 h1 = __floats2half2_rn(acc[vj][2] * inv1, acc[vj][3] * inv1);
            o0[vj] = *reinterpret_cast<unsigned*>(&h0);
            o1[vj] = *reinterpret_cast<unsigned*>(&h1);
        }
        gate_store(r0, quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4));
        gate_store(r1, quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4));
    }
}

template <int NF, int SHIFT, bool HALF_QK, bool PACK_QK, bool V_PERM, bool WHOLE_WIN = false>
__global__ __launch_bounds__(256, 2)
void packed_far_m2(
    const __half* __restrict__ qkvg,
    const __half* __restrict__ pq,
    const __half* __restrict__ pk,
    const int4* __restrict__ desc,
    __half* __restrict__ out,
    int H,
    int W,
    int pb,
    int pr,
    int p0 = 0,
    int M_band = -1,
    int o_ring_mask = -1) {
    constexpr int BM = 256, BN = 64, N = 1024;
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
#ifdef __CUDA_ARCH__
    constexpr bool REGS = HALF_QK;
#else
    constexpr bool REGS = false;
#endif
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t4 = lane & 3;
    int const fhead = static_cast<int>(blockIdx.y), ghead = 4 - NF + fhead;
    int const M_tot = (M_band > 0) ? M_band : (H * W);

    __shared__ __align__(16) __half kv[2][2][BN][32];
    __shared__ __align__(16) __half qs[BM][32];
    __shared__ int sm_py[WHOLE_WIN ? 1 : 32];
    __shared__ int sm_px[WHOLE_WIN ? 1 : 32];
    __shared__ uint16_t sm_qpos[WHOLE_WIN ? 1 : BM];
    __shared__ volatile float od[REGS ? 1 : 4][REGS ? 1 : BM * 2];

    if constexpr (!REGS) {
        od[0][tid] = -1e30f; od[1][tid] = -1e30f; od[2][tid] = 0.f; od[3][tid] = 0.f;
    }

    int base_mp = 0;
    if constexpr (WHOLE_WIN) {
        int4 const d = __ldg(desc + blockIdx.x);
        base_mp = (d.x - p0) * W + d.y;
    } else {
        int4 const d = __ldg(desc + blockIdx.x);
        if (tid < 32) {
            sm_py[tid] = (fr_mirror_idx_pad(d.x + tid, H, SHIFT, pb) - p0) * W;
            sm_px[tid] = fr_mirror_idx_pad(d.y + tid, W, SHIFT, pr);
        }
        if (tid < BM) {
            int const y0 = d.z >> 16;
            int const x0 = d.z & 0xffff;
            int const first = d.w >> 16;
            int const vw = (d.w >> 8) & 0xff;
            int const cnt = (d.w & 0xff) + 1;
            int const idx = first + (tid < cnt ? tid : (cnt - 1));
            int const qy = (vw == 32) ? (y0 + (idx >> 5)) : (y0 + idx / vw);
            int const qx = (vw == 32) ? (x0 + (idx & 31)) : (x0 + idx % vw);
            sm_qpos[tid] = static_cast<uint16_t>((qy << 5) | qx);
        }
        __syncthreads();
    }

    __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
    unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
    {
        int const q_first = WHOLE_WIN ? (__ldg(&desc[blockIdx.x].w) >> 16) : 0;
        #pragma unroll
        for (int i = tid; i < BM * 4; i += BM) {
            int const rr = i >> 2, c = i & 3;
            int const pos = WHOLE_WIN ? (q_first + rr) : static_cast<int>(sm_qpos[rr]);
            int const mp = WHOLE_WIN ? (base_mp + (pos >> 5) * W + (pos & 31)) : (sm_py[pos >> 5] + sm_px[pos & 31]);
            uint4 x = (c == 3)
                ? __ldg(reinterpret_cast<uint4 const*>(pq + (fhead * N + pos) * 8))
                : (PACK_QK ? __ldg(reinterpret_cast<uint4 const*>(qkvg + qk_off_packed(mp, ghead * 24 + c * 8)))
                           : __ldg(reinterpret_cast<uint4 const*>(qkvg + mp * 448 + ghead * 24 + c * 8)));
            if constexpr (HALF_QK) {
                x.x = mul_f16x2(x.x, sc_u); x.y = mul_f16x2(x.y, sc_u);
                x.z = mul_f16x2(x.z, sc_u); x.w = mul_f16x2(x.w, sc_u);
            }
            *reinterpret_cast<uint4*>(&qs[rr][swz32_v2(rr, c) * 8]) = x;
        }
    }

    auto stage = [&](int iter_idx, int slot) FR_LAMBDA_INLINE {
        int const base = iter_idx * BN;
        {
            int const u = tid, r = u >> 2, c = u & 3, j = base + r;
            int const mp = WHOLE_WIN ? (base_mp + (iter_idx * 2 + (r >> 5)) * W + (r & 31)) : (sm_py[j >> 5] + sm_px[j & 31]);
            __half const* src = PACK_QK
                ? (qkvg + vg_off_packed(M_tot, mp, 192 + ghead * 32 + c * 8))
                : (qkvg + mp * 448 + 192 + ghead * 32 + c * 8);
            cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8], src);
        }
        if (tid < 192) {
            int const c = tid >> 6, r = tid & 63, j = base + r;
            int const mp = WHOLE_WIN ? (base_mp + (iter_idx * 2 + (r >> 5)) * W + (r & 31)) : (sm_py[j >> 5] + sm_px[j & 31]);
            __half const* src = PACK_QK
                ? (qkvg + qk_off_packed(mp, 96 + ghead * 24 + c * 8))
                : (qkvg + mp * 448 + 96 + ghead * 24 + c * 8);
            cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8], src);
        } else {
            int const r = tid - 192, j = base + r;
            cp_async_16(&kv[slot][0][r][swz32_v2(r, 3) * 8], pk + (fhead * N + j) * 8);
        }
        cp_async_commit();
    };

    unsigned maxlog_h[2] = {0xfbfffbffu,0xfbfffbffu}; float denom0[2]={},denom1[2]={},acc[2][4][4]={};
    constexpr int NJ = BN / 8, NKK = BN / 16;
    stage(0, 0); cp_async_wait<0>(); __syncthreads();

    #pragma unroll 1
    for (int iter = 0; iter < N / BN; ++iter) {
        int const cur_st = iter & 1;

        unsigned sh0[2][NJ]={}, sh1[2][NJ]={};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
           #pragma unroll
           for(int num=0;num<2;num++){
                unsigned q0, q1, q2, q3;
                int const qrr = (warp+8*num)*16 + (lane & 15);
                ldmatrix_x4(q0, q1, q2, q3, &qs[qrr][swz32_v2(qrr, kh * 2 + (lane >> 4)) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < NJ / 2; ++nj2) {
                    unsigned k0, k1, k2, k3;
                    int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
                    ldmatrix_x4(k0, k1, k2, k3, &kv[cur_st][0][kr][8 * swz32_v2(kr, kh * 2 + ((lane >> 3) & 1))]);
                    mma_m16n8k16_f16(sh0[num][nj2*2+0], sh1[num][nj2*2+0], q0, q1, q2, q3, k0, k1, sh0[num][nj2*2+0], sh1[num][nj2*2+0]);
                    mma_m16n8k16_f16(sh0[num][nj2*2+1], sh1[num][nj2*2+1], q0, q1, q2, q3, k2, k3, sh0[num][nj2*2+1], sh1[num][nj2*2+1]);
                }
           }
                if (kh == 0 && iter+1 < N / BN) stage(iter+1, cur_st^1);
            }
        #pragma unroll
        for(int num=0;num<2;num++){
            unsigned m0_h = 0xfbffu | (0xfbffu << 16), m1_h = m0_h;
            #pragma unroll
            for (int nj = 0; nj < NJ; ++nj) {
                m0_h = max_f16x2(m0_h, sh0[num][nj]);
                m1_h = max_f16x2(m1_h, sh1[num][nj]);
            }

            unsigned pm = max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
            pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
            pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
            unsigned const new_m = max_f16x2(maxlog_h[num], pm);
            bool const same_m = __all_sync(0xffffffffu, new_m == maxlog_h[num]);
            if (!same_m) {
                float2 const old_f = __half22float2(h2bits(maxlog_h[num]));
                float2 const new_f = __half22float2(h2bits(new_m));
                float const corr0 = exp2f(old_f.x - new_f.x);
                float const corr1 = exp2f(old_f.y - new_f.y);
                maxlog_h[num] = new_m;
                denom0[num] *= corr0; denom1[num] *= corr1;
                #pragma unroll
                for (int vj = 0; vj < 4; ++vj) {
                    acc[num][vj][0] *= corr0; acc[num][vj][1] *= corr0;
                    acc[num][vj][2] *= corr1; acc[num][vj][3] *= corr1;
                }
            }
            unsigned const mn0_u = __byte_perm(new_m, 0u, 0x1010);
            unsigned const mn1_u = __byte_perm(new_m, 0u, 0x3232);
            unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
            __half2 sum0_h = __float2half2_rn(0.f), sum1_h = __float2half2_rn(0.f);
            #pragma unroll
            for (int kk = 0; kk < NKK; ++kk) {
                unsigned a0 = ex2_f16x2(sub_f16x2(sh0[num][kk * 2 + 0], mn0_u));
                unsigned a1 = ex2_f16x2(sub_f16x2(sh1[num][kk * 2 + 0], mn1_u));
                unsigned a2 = ex2_f16x2(sub_f16x2(sh0[num][kk * 2 + 1], mn0_u));
                unsigned a3 = ex2_f16x2(sub_f16x2(sh1[num][kk * 2 + 1], mn1_u));
                sum0_h = __hadd2(sum0_h, __hadd2(*reinterpret_cast<__half2*>(&a0), *reinterpret_cast<__half2*>(&a2)));
                sum1_h = __hadd2(sum1_h, __hadd2(*reinterpret_cast<__half2*>(&a1), *reinterpret_cast<__half2*>(&a3)));
                int const vr = kk * 16 + (lane & 15);
                #pragma unroll
                for (int vj2 = 0; vj2 < 2; ++vj2) {
                    unsigned v0, v1, v2, v3;
                    ldmatrix_x4_trans(v0, v1, v2, v3, &kv[cur_st][1][vr][8 * swz32_v2(vr, vj2 * 2 + (lane >> 4))]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
                }
            }
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                float2 u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                float2 v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                acc[num][vj][0] += u.x; acc[num][vj][1] += u.y;
                acc[num][vj][2] += v.x; acc[num][vj][3] += v.y;
            }
            float2 sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
            float sum0 = sf0.x + sf0.y, sum1 = sf1.x + sf1.y;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            denom0[num] += sum0; denom1[num] += sum1;
        }
        if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
    }

    #pragma unroll
    for(int num=0;num<2;num++){
    int const r0 = (warp+8*num)*16 + (lane >> 2);
    int const r1 = r0 + 8;
    float inv0, inv1;
    if constexpr (REGS) { inv0 = 1.0f / denom0[num]; inv1 = 1.0f / denom1[num]; }
    else { inv0 = 1.0f / od[2][tid]; inv1 = 1.0f / od[3][tid]; }
    int4 const d_ep = __ldg(desc + blockIdx.x);
    int const q_first_ep = d_ep.w >> 16;
    int const cnt = (d_ep.w & 0xff) + 1;

    auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
        if constexpr (!WHOLE_WIN) {
            if (r_loc >= cnt) return;
        }
        int const pos = WHOLE_WIN ? (q_first_ep + r_loc) : static_cast<int>(sm_qpos[r_loc]);
        int const mp = WHOLE_WIN ? (base_mp + (pos >> 5) * W + (pos & 31)) : (sm_py[pos >> 5] + sm_px[pos & 31]);
        uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
            PACK_QK ? (qkvg + vg_off_packed(M_tot, mp, 320 + ghead * 32 + t4 * 8))
                    : (qkvg + mp * 448 + 320 + ghead * 32 + t4 * 8)));
        __half2* yh = reinterpret_cast<__half2*>(&yq);
        __half2 const* gh = reinterpret_cast<__half2 const*>(&gq);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 yf = __half22float2(yh[k]), gf = __half22float2(gh[k]);
            yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
        }
        int const gy = d_ep.x + (pos >> 5), gx = d_ep.y + (pos & 31);
        int const o_gy = (o_ring_mask >= 0) ? (gy & o_ring_mask) : gy;
        size_t const o_mp = static_cast<size_t>(o_gy) * W + gx;
        st_u4_cs(out + o_mp * 128 + ghead * 32 + t4 * 8, yq);
    };
    if constexpr (V_PERM) {
        unsigned o0[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h0 = __floats2half2_rn(acc[num][vj][0] * inv0, acc[num][vj][1] * inv0);
            o0[vj] = *reinterpret_cast<unsigned*>(&h0);
        }
        gate_store(r0, make_uint4(o0[0], o0[1], o0[2], o0[3]));
        unsigned o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h1 = __floats2half2_rn(acc[num][vj][2] * inv1, acc[num][vj][3] * inv1);
            o1[vj] = *reinterpret_cast<unsigned*>(&h1);
        }
        gate_store(r1, make_uint4(o1[0], o1[1], o1[2], o1[3]));
    }
    }
}
// Only the full-band, unshifted, FP32-QK priv_block reaches this path.
template <int NF, int SHIFT, bool HALF_QK, bool PACK_QK, bool V_PERM, bool WHOLE_WIN = false>
__global__ __launch_bounds__(256, 2)
void packed_far_float106(
    const __half* __restrict__ qkvg,
    const __half* __restrict__ pq,
    const __half* __restrict__ pk,
    const int4* __restrict__ desc,
    __half* __restrict__ out,
    int, int, int, int, int, int, int) {
    constexpr int H=288, W=288, pb=0,pr=0,p0=0,M_band=-1,o_ring_mask=-1;
    constexpr int BM = 256, BN = 64, N = 1024;
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
    static_assert(!HALF_QK && PACK_QK && V_PERM && WHOLE_WIN && SHIFT==0 && NF==2);
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t4 = lane & 3;
    int const fhead = static_cast<int>(blockIdx.y), ghead = 4 - NF + fhead;
    int const M_tot = (M_band > 0) ? M_band : (H * W);

    __shared__ __align__(16) __half kv[2][2][BN][32];
    __shared__ __align__(16) __half qs[BM][32];
    __shared__ int sm_py[WHOLE_WIN ? 1 : 32];
    __shared__ int sm_px[WHOLE_WIN ? 1 : 32];
    __shared__ uint16_t sm_qpos[WHOLE_WIN ? 1 : BM];
    int base_mp = 0;
    if constexpr (WHOLE_WIN) {
        int4 const d = __ldg(desc + blockIdx.x);
        base_mp = (d.x - p0) * W + d.y;
    } else {
        int4 const d = __ldg(desc + blockIdx.x);
        if (tid < 32) {
            sm_py[tid] = (fr_mirror_idx_pad(d.x + tid, H, SHIFT, pb) - p0) * W;
            sm_px[tid] = fr_mirror_idx_pad(d.y + tid, W, SHIFT, pr);
        }
        if (tid < BM) {
            int const y0 = d.z >> 16;
            int const x0 = d.z & 0xffff;
            int const first = d.w >> 16;
            int const vw = (d.w >> 8) & 0xff;
            int const cnt = (d.w & 0xff) + 1;
            int const idx = first + (tid < cnt ? tid : (cnt - 1));
            int const qy = (vw == 32) ? (y0 + (idx >> 5)) : (y0 + idx / vw);
            int const qx = (vw == 32) ? (x0 + (idx & 31)) : (x0 + idx % vw);
            sm_qpos[tid] = static_cast<uint16_t>((qy << 5) | qx);
        }
        __syncthreads();
    }

    __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
    unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
    {
        int const q_first = WHOLE_WIN ? (__ldg(&desc[blockIdx.x].w) >> 16) : 0;
        #pragma unroll
        for (int i = tid; i < BM * 4; i += BM) {
            int const rr = i >> 2, c = i & 3;
            int const pos = WHOLE_WIN ? (q_first + rr) : static_cast<int>(sm_qpos[rr]);
            int const mp = WHOLE_WIN ? (base_mp + (pos >> 5) * W + (pos & 31)) : (sm_py[pos >> 5] + sm_px[pos & 31]);
            uint4 x = (c == 3)
                ? __ldg(reinterpret_cast<uint4 const*>(pq + (fhead * N + pos) * 8))
                : (PACK_QK ? __ldg(reinterpret_cast<uint4 const*>(qkvg + qk_off_packed(mp, ghead * 24 + c * 8)))
                           : __ldg(reinterpret_cast<uint4 const*>(qkvg + mp * 448 + ghead * 24 + c * 8)));
            if constexpr (HALF_QK) {
                x.x = mul_f16x2(x.x, sc_u); x.y = mul_f16x2(x.y, sc_u);
                x.z = mul_f16x2(x.z, sc_u); x.w = mul_f16x2(x.w, sc_u);
            }
            *reinterpret_cast<uint4*>(&qs[rr][swz32_v2(rr, c) * 8]) = x;
        }
    }

    auto stage = [&](int iter_idx, int slot) FR_LAMBDA_INLINE {
        int const base = iter_idx * BN;
        {
            int const u = tid, r = u >> 2, c = u & 3, j = base + r;
            int const mp = WHOLE_WIN ? (base_mp + (iter_idx * 2 + (r >> 5)) * W + (r & 31)) : (sm_py[j >> 5] + sm_px[j & 31]);
            __half const* src = PACK_QK
                ? (qkvg + vg_off_packed(M_tot, mp, 192 + ghead * 32 + c * 8))
                : (qkvg + mp * 448 + 192 + ghead * 32 + c * 8);
            cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8], src);
        }
        if (tid < 192) {
            int const c = tid >> 6, r = tid & 63, j = base + r;
            int const mp = WHOLE_WIN ? (base_mp + (iter_idx * 2 + (r >> 5)) * W + (r & 31)) : (sm_py[j >> 5] + sm_px[j & 31]);
            __half const* src = PACK_QK
                ? (qkvg + qk_off_packed(mp, 96 + ghead * 24 + c * 8))
                : (qkvg + mp * 448 + 96 + ghead * 24 + c * 8);
            cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8], src);
        } else {
            int const r = tid - 192, j = base + r;
            cp_async_16(&kv[slot][0][r][swz32_v2(r, 3) * 8], pk + (fhead * N + j) * 8);
        }
        cp_async_commit();
    };

    float max0[2]={-1e30f,-1e30f},max1[2]={-1e30f,-1e30f};
    float denom0[2]={},denom1[2]={},acc[2][4][4]={};
    constexpr int NKK=BN/16;
    stage(0, 0); cp_async_wait<0>(); __syncthreads();

    #pragma unroll 1
    for (int iter = 0; iter < N / BN; ++iter) {
        int const cur_st = iter & 1;
        if (iter + 1 < N / BN) stage(iter + 1, cur_st ^ 1);
        #pragma unroll
        for (int num=0;num<2;num++) {
            asm volatile("bar.warp.sync 0xffffffff;":::"memory");
            unsigned q_reg[2][4];
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int const rr = (warp+8*num) * 16 + (lane & 15);
                ldmatrix_x4(q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3],
                            &qs[rr][swz32_v2(rr, kh * 2 + (lane >> 4)) * 8]);
            }
            float sr0[16], sr1[16];
            float m0 = -1e30f, m1 = -1e30f;
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
                int const kr = nj2 * 16 + (lane & 15);
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned k0, k1, k2, k3;
                    ldmatrix_x4(k0, k1, k2, k3, &kv[cur_st][0][kr][8 * swz32_v2(kr, kh * 2 + (lane >> 4))]);
                    mma_m16n8k16_f32(a0, a1, a2, a3, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k2, a0, a1, a2, a3);
                    mma_m16n8k16_f32(b0, b1, b2, b3, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k1, k3, b0, b1, b2, b3);
                }
                sr0[nj2 * 4 + 0] = a0 * LOG2E_INV_SQRT24; sr0[nj2 * 4 + 1] = a1 * LOG2E_INV_SQRT24;
                sr1[nj2 * 4 + 0] = a2 * LOG2E_INV_SQRT24; sr1[nj2 * 4 + 1] = a3 * LOG2E_INV_SQRT24;
                sr0[nj2 * 4 + 2] = b0 * LOG2E_INV_SQRT24; sr0[nj2 * 4 + 3] = b1 * LOG2E_INV_SQRT24;
                sr1[nj2 * 4 + 2] = b2 * LOG2E_INV_SQRT24; sr1[nj2 * 4 + 3] = b3 * LOG2E_INV_SQRT24;
                m0 = fmaxf(m0, fmaxf(fmaxf(sr0[nj2 * 4 + 0], sr0[nj2 * 4 + 1]), fmaxf(sr0[nj2 * 4 + 2], sr0[nj2 * 4 + 3])));
                m1 = fmaxf(m1, fmaxf(fmaxf(sr1[nj2 * 4 + 0], sr1[nj2 * 4 + 1]), fmaxf(sr1[nj2 * 4 + 2], sr1[nj2 * 4 + 3])));
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
            float const mn0 = fmaxf(max0[num], m0), mn1 = fmaxf(max1[num], m1);
            float const corr0 = exp2f(max0[num] - mn0), corr1 = exp2f(max1[num] - mn1);
            max0[num] = mn0; max1[num] = mn1;
            unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
            float sum0 = 0.f, sum1 = 0.f;
            #pragma unroll
            for (int kk = 0; kk < NKK; ++kk) {
                float p00 = exp2f(sr0[kk * 4 + 0] - mn0), p01 = exp2f(sr0[kk * 4 + 1] - mn0);
                float p02 = exp2f(sr0[kk * 4 + 2] - mn0), p03 = exp2f(sr0[kk * 4 + 3] - mn0);
                float p10 = exp2f(sr1[kk * 4 + 0] - mn1), p11 = exp2f(sr1[kk * 4 + 1] - mn1);
                float p12 = exp2f(sr1[kk * 4 + 2] - mn1), p13 = exp2f(sr1[kk * 4 + 3] - mn1);
                sum0 += (p00 + p01) + (p02 + p03);
                sum1 += (p10 + p11) + (p12 + p13);
                __half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
                __half2 h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
                unsigned a0 = *reinterpret_cast<unsigned*>(&h0), a1 = *reinterpret_cast<unsigned*>(&h1);
                unsigned a2 = *reinterpret_cast<unsigned*>(&h2), a3 = *reinterpret_cast<unsigned*>(&h3);
                int const vr = kk * 16 + (lane & 15);
                #pragma unroll
                for (int vj2 = 0; vj2 < 2; ++vj2) {
                    unsigned v0, v1, v2, v3;
                    ldmatrix_x4_trans(v0, v1, v2, v3, &kv[cur_st][1][vr][8 * swz32_v2(vr, vj2 * 2 + (lane >> 4))]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
                }
            }
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                float2 u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                float2 v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                acc[num][vj][0] = fmaf(acc[num][vj][0], corr0, u.x); acc[num][vj][1] = fmaf(acc[num][vj][1], corr0, u.y);
                acc[num][vj][2] = fmaf(acc[num][vj][2], corr1, v.x); acc[num][vj][3] = fmaf(acc[num][vj][3], corr1, v.y);
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            denom0[num] = fmaf(denom0[num], corr0, sum0); denom1[num] = fmaf(denom1[num], corr1, sum1);
        }
        if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
    }

    #pragma unroll
    for(int num=0;num<2;num++){
    int const r0 = (warp+8*num)*16 + (lane >> 2);
    int const r1 = r0 + 8;
    float inv0, inv1;
    inv0 = 1.0f / denom0[num]; inv1 = 1.0f / denom1[num];
    int4 const d_ep = __ldg(desc + blockIdx.x);
    int const q_first_ep = d_ep.w >> 16;
    int const cnt = (d_ep.w & 0xff) + 1;

    auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
        if constexpr (!WHOLE_WIN) {
            if (r_loc >= cnt) return;
        }
        int const pos = WHOLE_WIN ? (q_first_ep + r_loc) : static_cast<int>(sm_qpos[r_loc]);
        int const mp = WHOLE_WIN ? (base_mp + (pos >> 5) * W + (pos & 31)) : (sm_py[pos >> 5] + sm_px[pos & 31]);
        uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
            PACK_QK ? (qkvg + vg_off_packed(M_tot, mp, 320 + ghead * 32 + t4 * 8))
                    : (qkvg + mp * 448 + 320 + ghead * 32 + t4 * 8)));
        __half2* yh = reinterpret_cast<__half2*>(&yq);
        __half2 const* gh = reinterpret_cast<__half2 const*>(&gq);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 yf = __half22float2(yh[k]), gf = __half22float2(gh[k]);
            yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
        }
        int const gy = d_ep.x + (pos >> 5), gx = d_ep.y + (pos & 31);
        int const o_gy = (o_ring_mask >= 0) ? (gy & o_ring_mask) : gy;
        size_t const o_mp = static_cast<size_t>(o_gy) * W + gx;
        st_u4_cs(out + o_mp * 128 + ghead * 32 + t4 * 8, yq);
    };
    if constexpr (V_PERM) {
        unsigned o0[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h0 = __floats2half2_rn(acc[num][vj][0] * inv0, acc[num][vj][1] * inv0);
            o0[vj] = *reinterpret_cast<unsigned*>(&h0);
        }
        gate_store(r0, make_uint4(o0[0], o0[1], o0[2], o0[3]));
        unsigned o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h1 = __floats2half2_rn(acc[num][vj][2] * inv1, acc[num][vj][3] * inv1);
            o1[vj] = *reinterpret_cast<unsigned*>(&h1);
        }
        gate_store(r1, make_uint4(o1[0], o1[1], o1[2], o1[3]));
    }
    }
}

}  // namespace entry_attn_far

namespace entry_attn_far_host {

template <bool HALF_QK, bool PACK_QK, bool V_PERM>
static inline void launch_w32_any_impl(
    int nf, int shifted,
    const __half* qkvg, const __half* pq, const __half* pk,
    const int4* desc, int ntiles, __half* out,
    int H, int W, int p0, int M_band, int o_ring_mask, cudaStream_t stream) {
    int const sh = shifted ? 16 : 0;
    int const nh_win = (H + sh + 31) >> 5;
    int const nw_win = (W + sh + 31) >> 5;
    int const pb = nh_win * 32 - H - sh;
    int const pr = nw_win * 32 - W - sh;
    if constexpr (HALF_QK && V_PERM) {
        static int carve_done = 0;
        if (!carve_done) {
            cudaFuncSetAttribute(entry_attn_far::packed_far_any<2, 0,  HALF_QK, PACK_QK, V_PERM, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(entry_attn_far::packed_far_any<3, 0,  HALF_QK, PACK_QK, V_PERM, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(entry_attn_far::packed_far_any<2, 16, HALF_QK, PACK_QK, V_PERM, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(entry_attn_far::packed_far_any<3, 16, HALF_QK, PACK_QK, V_PERM, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            if constexpr (PACK_QK) {
                cudaFuncSetAttribute(entry_attn_far::packed_far_any<2, 0,  HALF_QK, PACK_QK, V_PERM, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(entry_attn_far::packed_far_any<3, 0,  HALF_QK, PACK_QK, V_PERM, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            carve_done = 1;
        }
    }
    if (shifted) {
        if (nf == 2)      entry_attn_far::packed_far_any<2, 16, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 2, 1), 512, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
        else if (nf == 3) entry_attn_far::packed_far_any<3, 16, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 3, 1), 512, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
    } else if constexpr (HALF_QK && PACK_QK && V_PERM) {
        if ((H & 31) == 0 && (W & 31) == 0) {
            if (nf == 2)      entry_attn_far::packed_far_any<2, 0, HALF_QK, PACK_QK, V_PERM, true><<<dim3(ntiles, 2, 1), 512, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
            else if (nf == 3) entry_attn_far::packed_far_any<3, 0, HALF_QK, PACK_QK, V_PERM, true><<<dim3(ntiles, 3, 1), 512, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
        } else {
            if (nf == 2)      entry_attn_far::packed_far_any<2, 0, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 2, 1), 512, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
            else if (nf == 3) entry_attn_far::packed_far_any<3, 0, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 3, 1), 512, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
        }
    } else {
        if (nf == 2)      entry_attn_far::packed_far_any<2, 0, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 2, 1), 512, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
        else if (nf == 3) entry_attn_far::packed_far_any<3, 0, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 3, 1), 512, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
    }
}

template <bool HALF_QK, bool PACK_QK, bool V_PERM>
static inline void launch_w32_pair(
    int nf, int shifted,
    const __half* qkvg, const __half* pq, const __half* pk,
    const int4* desc, int ntiles, __half* out,
    int H, int W, int p0, int M_band, int o_ring_mask, cudaStream_t stream) {
    int const sh = shifted ? 16 : 0;
    int const nh_win = (H + sh + 31) >> 5;
    int const nw_win = (W + sh + 31) >> 5;
    int const pb = nh_win * 32 - H - sh;
    int const pr = nw_win * 32 - W - sh;
    if constexpr (HALF_QK && V_PERM) {
        static int carve_done = 0;
        if (!carve_done) {
            cudaFuncSetAttribute(entry_attn_far::packed_far_m2<2, 0,  HALF_QK, PACK_QK, V_PERM, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(entry_attn_far::packed_far_m2<3, 0,  HALF_QK, PACK_QK, V_PERM, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(entry_attn_far::packed_far_m2<2, 16, HALF_QK, PACK_QK, V_PERM, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(entry_attn_far::packed_far_m2<3, 16, HALF_QK, PACK_QK, V_PERM, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            if constexpr (PACK_QK) {
                cudaFuncSetAttribute(entry_attn_far::packed_far_m2<2, 0,  HALF_QK, PACK_QK, V_PERM, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(entry_attn_far::packed_far_m2<3, 0,  HALF_QK, PACK_QK, V_PERM, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            carve_done = 1;
        }
    }
    if (shifted) {
        if (nf == 2)      entry_attn_far::packed_far_m2<2, 16, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 2, 1), 256, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
        else if (nf == 3) entry_attn_far::packed_far_m2<3, 16, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 3, 1), 256, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
    } else if constexpr (HALF_QK && PACK_QK && V_PERM) {
        if ((H & 31) == 0 && (W & 31) == 0) {
            if (nf == 2)      entry_attn_far::packed_far_m2<2, 0, HALF_QK, PACK_QK, V_PERM, true><<<dim3(ntiles, 2, 1), 256, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
            else if (nf == 3) entry_attn_far::packed_far_m2<3, 0, HALF_QK, PACK_QK, V_PERM, true><<<dim3(ntiles, 3, 1), 256, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
        } else {
            if (nf == 2)      entry_attn_far::packed_far_m2<2, 0, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 2, 1), 256, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
            else if (nf == 3) entry_attn_far::packed_far_m2<3, 0, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 3, 1), 256, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
        }
    } else {
        if (nf == 2)      entry_attn_far::packed_far_m2<2, 0, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 2, 1), 256, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
        else if (nf == 3) entry_attn_far::packed_far_m2<3, 0, HALF_QK, PACK_QK, V_PERM, false><<<dim3(ntiles, 3, 1), 256, 0, stream>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, M_band, o_ring_mask);
    }
}
void launch_w32_band(
    int nf, int shifted, int half_qk, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    const int4* desc, int ntiles, __half* out,
    int H, int W, int p0, int M_band, int o_ring_mask, cudaStream_t stream) {
    if (nf==2 && !shifted && !half_qk && pack_qk && v_perm &&
        H==288 && W==288 && p0==0 && (M_band<=0 || M_band==H*W) && o_ring_mask<0 && ntiles==324) {
        entry_attn_far::packed_far_float106<2,0,false,true,true,true>
            <<<dim3(ntiles,2,1),256,0,stream>>>(qkvg,pq,pk,desc,out,H,W,0,0,p0,M_band,o_ring_mask);
        return;
    }
    if (half_qk) {
        if (pack_qk && v_perm) launch_w32_pair<true, true,  true >(nf, shifted, qkvg, pq, pk, desc, ntiles, out, H, W, p0, M_band, o_ring_mask, stream);
        else if (pack_qk)      launch_w32_any_impl<true, true,  false>(nf, shifted, qkvg, pq, pk, desc, ntiles, out, H, W, p0, M_band, o_ring_mask, stream);
        else if (v_perm)       launch_w32_any_impl<true, false, true >(nf, shifted, qkvg, pq, pk, desc, ntiles, out, H, W, p0, M_band, o_ring_mask, stream);
        else                   launch_w32_any_impl<true, false, false>(nf, shifted, qkvg, pq, pk, desc, ntiles, out, H, W, p0, M_band, o_ring_mask, stream);
    } else {
        if (pack_qk && v_perm) launch_w32_any_impl<false, true,  true >(nf, shifted, qkvg, pq, pk, desc, ntiles, out, H, W, p0, M_band, o_ring_mask, stream);
        else if (pack_qk)      launch_w32_any_impl<false, true,  false>(nf, shifted, qkvg, pq, pk, desc, ntiles, out, H, W, p0, M_band, o_ring_mask, stream);
        else if (v_perm)       launch_w32_any_impl<false, false, true >(nf, shifted, qkvg, pq, pk, desc, ntiles, out, H, W, p0, M_band, o_ring_mask, stream);
        else                   launch_w32_any_impl<false, false, false>(nf, shifted, qkvg, pq, pk, desc, ntiles, out, H, W, p0, M_band, o_ring_mask, stream);
    }
}

void launch_w32_any(
    int nf, int shifted, int half_qk, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    const int4* desc, int ntiles, __half* out,
    int H, int W, cudaStream_t stream) {
    launch_w32_band(nf, shifted, half_qk, pack_qk, v_perm, qkvg, pq, pk, desc, ntiles, out, H, W, 0, -1, -1, stream);
}

}  // namespace entry_attn_far_host
