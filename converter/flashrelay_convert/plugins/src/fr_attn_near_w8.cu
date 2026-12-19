#include "fr_plugin_common.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// Unified All-Resolution 8x8 Near Attention (HALF_QK, Packed QK+V Layout, SM75..SM120 Zero-Spill)
// - Full 3 CTAs/SM occupancy for EVERY input resolution (n_near in {1, 2, 4})
// - Tiny per-unit 64B shared coordinate LUT removes mirror-padding branches from staging & Q loads
namespace fr_attn_near {

__device__ __forceinline__ int qk_off_packed(int r, int c) {
    return ((r >> 3) * 1536)
         + ((c >> 3) * 64)
         + ((r & 7) * 8)
         + (c & 7);
}
__device__ __forceinline__ int vg_off_packed(int M, int r, int c) {
    return M * 192 + r * 256 + (c - 192);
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
__device__ __forceinline__ void cp_async_16_ca(void* smem_ptr, void const* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
#endif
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

template <int NNEAR, int SHIFT, bool ALIAS, bool PAIR, bool PACK_QK, bool V_PERM>
#if __CUDA_ARCH__ >= 800
__global__ __launch_bounds__((NNEAR == 1 && !PAIR) ? 128 : 256, 4)
#else
__global__ __launch_bounds__((NNEAR == 1 && !PAIR) ? 128 : 256, 3)
#endif
void near_compact(
    const __half* __restrict__ qkvg,
    const __half* __restrict__ pq,
    const __half* __restrict__ pk,
    __half* __restrict__ out,
    int H,
    int W,
    int wy_off = 0,
    int nwin_band = -1,
    int p0 = 0,
    int M_band = -1,
    int o_ring_mask = -1) {
    constexpr int UNITS = (NNEAR == 1 && !PAIR) ? 1 : 2;
    int const nh = (H + SHIFT + 7) >> 3;
    int const nw = (W + SHIFT + 7) >> 3;
    int const nwin = (nwin_band > 0) ? nwin_band : (nh * nw);
    int const pb = nh * 8 - H - SHIFT;
    int const pr = nw * 8 - W - SHIFT;
    int const M_tot = (M_band > 0) ? M_band : (H * W);
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;

    int const t = threadIdx.x, warp = t >> 5, lane = t & 31, lhead = warp >> 2, qtile = warp & 3;
    int const lt = t & 127;
    int const logical = (NNEAR == 1 && PAIR) ? (static_cast<int>(blockIdx.x) * 2 + lhead) : static_cast<int>(blockIdx.x);
    int const bid = (logical < nwin) ? logical : (nwin - 1);
    int const gh = (NNEAR == 1) ? 0 : (static_cast<int>(blockIdx.y) * 2 + lhead);
    int const origin_y = ((bid / nw) + wy_off) * 8 - SHIFT;
    int const origin_x = (bid % nw) * 8 - SHIFT;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    constexpr bool USE_ALIAS = true;
#else
    constexpr bool USE_ALIAS = ALIAS;
#endif
    __shared__ __align__(16) __half sm_k[UNITS][64][32];
    __shared__ __align__(16) __half sm_v[USE_ALIAS ? 1 : UNITS][USE_ALIAS ? 1 : 64][USE_ALIAS ? 1 : 32];
    __shared__ int sm_py[UNITS][8];
    __shared__ int sm_px[UNITS][8];

    if (lt < 8) {
        sm_py[lhead][lt] = (fr_mirror_idx_pad(origin_y + lt, H, SHIFT, pb) - p0) * W;
        sm_px[lhead][lt] = fr_mirror_idx_pad(origin_x + lt, W, SHIFT, pr);
    }
    __syncthreads();

    auto phys = [&](int r) FR_LAMBDA_INLINE {
        return sm_py[lhead][r >> 3] + sm_px[lhead][r & 7];
    };

    auto stage = [&](bool kval, bool vval) FR_LAMBDA_INLINE {
        int const c = lt & 3;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int const r = (lt >> 2) + p * 32, mp = phys(r), sc = 8 * swz32_v2(r, c);
            if (kval) {
                auto src = (c == 3)
                    ? (pk + (gh * 64 + r) * 8)
                    : (PACK_QK ? (qkvg + qk_off_packed(mp, 96 + gh * 24 + c * 8))
                               : (qkvg + static_cast<size_t>(mp) * 448 + 96 + gh * 24 + c * 8));
                cp_async_16_ca(&sm_k[lhead][r][sc], src);
            }
            if (vval) {
                __half* dst;
                if constexpr (USE_ALIAS) dst = &sm_k[lhead][r][sc];
                else dst = &sm_v[lhead][r][sc];
                auto vsrc = PACK_QK ? (qkvg + vg_off_packed(M_tot, mp, 192 + gh * 32 + c * 8))
                                    : (qkvg + static_cast<size_t>(mp) * 448 + 192 + gh * 32 + c * 8);
                cp_async_16_ca(dst, vsrc);
            }
        }
        cp_async_commit();
    };

    stage(true, !USE_ALIAS);
    int const m_base = qtile * 16;
    unsigned q_reg[2][4];
    int const rr = m_base + (lane >> 2);
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int const p = rr + 8 * r, mp = phys(p);
        if constexpr (PACK_QK) {
            const __half* q = qkvg + qk_off_packed(mp, gh * 24) + (lane & 3) * 2;
            q_reg[0][r]     = __ldg(reinterpret_cast<unsigned const*>(q));
            q_reg[0][2 + r] = __ldg(reinterpret_cast<unsigned const*>(q + 64));
            q_reg[1][r]     = __ldg(reinterpret_cast<unsigned const*>(q + 128));
        } else {
            const __half* q = qkvg + static_cast<size_t>(mp) * 448 + gh * 24 + (lane & 3) * 2;
            q_reg[0][r]     = __ldg(reinterpret_cast<unsigned const*>(q));
            q_reg[0][2 + r] = __ldg(reinterpret_cast<unsigned const*>(q + 8));
            q_reg[1][r]     = __ldg(reinterpret_cast<unsigned const*>(q + 16));
        }
        q_reg[1][2 + r] = __ldg(reinterpret_cast<unsigned const*>(pq + (gh * 64 + p) * 8 + (lane & 3) * 2));
    }
    {
        __half2 sc = __float2half2_rn(LOG2E_INV_SQRT24);
        unsigned sc_u = *reinterpret_cast<unsigned*>(&sc);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh)
            #pragma unroll
            for (int r = 0; r < 4; ++r) q_reg[kh][r] = mul_f16x2(q_reg[kh][r], sc_u);
    }
    cp_async_wait<0>();
    __syncthreads();

    unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
    unsigned sh0[8], sh1[8];
    unsigned m0_h = 0xfbffu | (0xfbffu << 16), m1_h = m0_h;
    #pragma unroll
    for (int nj2 = 0; nj2 < 4; ++nj2) {
        unsigned d0a = 0u, d1a = 0u, d0b = 0u, d1b = 0u;
        int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned k0, k1, k2, k3;
            int const kc8 = swz32_v2(kr, kh * 2 + ((lane >> 3) & 1));
            ldmatrix_x4(k0, k1, k2, k3, &sm_k[lhead][kr][kc8 * 8]);
            mma_m16n8k16_f16(d0a, d1a, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k1, d0a, d1a);
            mma_m16n8k16_f16(d0b, d1b, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k2, k3, d0b, d1b);
        }
        sh0[nj2 * 2 + 0] = d0a; sh1[nj2 * 2 + 0] = d1a;
        sh0[nj2 * 2 + 1] = d0b; sh1[nj2 * 2 + 1] = d1b;
        m0_h = max_f16x2(m0_h, max_f16x2(d0a, d0b));
        m1_h = max_f16x2(m1_h, max_f16x2(d1a, d1b));
    }
    if constexpr (USE_ALIAS) { __syncthreads(); stage(false, true); }
#if __CUDA_ARCH__ >= 800
    unsigned pm = max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
    pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
    pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
    unsigned const mn0_u = __byte_perm(pm, 0u, 0x1010);
    unsigned const mn1_u = __byte_perm(pm, 0u, 0x3232);
#else
    float2 mf0 = __half22float2(*reinterpret_cast<__half2*>(&m0_h));
    float2 mf1 = __half22float2(*reinterpret_cast<__half2*>(&m1_h));
    float mn0 = fmaxf(mf0.x, mf0.y), mn1 = fmaxf(mf1.x, mf1.y);
    mn0 = fmaxf(mn0, __shfl_xor_sync(0xffffffffu, mn0, 1)); mn0 = fmaxf(mn0, __shfl_xor_sync(0xffffffffu, mn0, 2));
    mn1 = fmaxf(mn1, __shfl_xor_sync(0xffffffffu, mn1, 1)); mn1 = fmaxf(mn1, __shfl_xor_sync(0xffffffffu, mn1, 2));
    __half2 mn0_h2 = __float2half2_rn(mn0), mn1_h2 = __float2half2_rn(mn1);
    unsigned const mn0_u = *reinterpret_cast<unsigned*>(&mn0_h2);
    unsigned const mn1_u = *reinterpret_cast<unsigned*>(&mn1_h2);
#endif
    __half2 sum0_h = __float2half2_rn(0.f), sum1_h = __float2half2_rn(0.f);
    if constexpr (USE_ALIAS) { cp_async_wait<0>(); __syncthreads(); }
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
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
            int const vc8 = swz32_v2(vr, vj2 * 2 + (lane >> 4));
            ldmatrix_x4_trans(v0, v1, v2, v3, (USE_ALIAS ? &sm_k[lhead][vr][vc8 * 8] : &sm_v[lhead][vr][vc8 * 8]));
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
    int const t4 = lane & 3;
    uint4 u0 = V_PERM ? make_uint4(pv0[0], pv0[1], pv0[2], pv0[3]) : quad_transpose_4x4(pv0[0], pv0[1], pv0[2], pv0[3], t4);
    uint4 u1 = V_PERM ? make_uint4(pv1[0], pv1[1], pv1[2], pv1[3]) : quad_transpose_4x4(pv1[0], pv1[1], pv1[2], pv1[3], t4);

    int const r0_loc = m_base + (lane >> 2);
    int const r1_loc = r0_loc + 8;
    auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
        int const ry = origin_y + (r_loc >> 3), rx = origin_x + (r_loc & 7);
        if (logical < nwin && ry >= 0 && ry < H && rx >= 0 && rx < W) {
            int const mp = (ry - p0) * W + rx;
            uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                PACK_QK ? (qkvg + vg_off_packed(M_tot, mp, 320 + gh * 32 + t4 * 8))
                        : (qkvg + static_cast<size_t>(mp) * 448 + 320 + gh * 32 + t4 * 8)));
            __half2* yh = reinterpret_cast<__half2*>(&yq);
            __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
            }
            int const o_ry = (o_ring_mask >= 0) ? (ry & o_ring_mask) : ry;
            size_t const o_mp = static_cast<size_t>(o_ry) * W + rx;
            st_u4_cs(out + o_mp * 128 + gh * 32 + t4 * 8, yq);
        }
    };
    gate_store(r0_loc, u0);
    gate_store(r1_loc, u1);
}

}  // namespace fr_attn_near

namespace fr_attn_near_host {

template <bool PACK_QK, bool V_PERM>
static inline void launch_nc_any_impl(int n_near, int shift, const __half* qkvg, const __half* pq, const __half* pk, __half* out,
                                      int H, int W, int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask, cudaStream_t stream) {
    int const nh = (H + shift + 7) >> 3;
    int const nw = (W + shift + 7) >> 3;
    int const nwin = (nwin_band > 0) ? nwin_band : (nh * nw);
    if (n_near == 1) {
        int const g = (nwin + 1) >> 1;
        if (shift == 0) fr_attn_near::near_compact<1, 0, false, true,  PACK_QK, V_PERM><<<dim3(g, 1),    256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, nwin, p0, M_band, o_ring_mask);
        else            fr_attn_near::near_compact<1, 4, false, true,  PACK_QK, V_PERM><<<dim3(g, 1),    256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, nwin, p0, M_band, o_ring_mask);
    } else if (n_near == 2) {
        if (shift == 0) fr_attn_near::near_compact<2, 0, false, false, PACK_QK, V_PERM><<<dim3(nwin, 1), 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, nwin, p0, M_band, o_ring_mask);
        else            fr_attn_near::near_compact<2, 4, false, false, PACK_QK, V_PERM><<<dim3(nwin, 1), 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, nwin, p0, M_band, o_ring_mask);
    } else {
        if (shift == 0) fr_attn_near::near_compact<2, 0, false, false, PACK_QK, V_PERM><<<dim3(nwin, 2), 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, nwin, p0, M_band, o_ring_mask);
        else            fr_attn_near::near_compact<2, 4, false, false, PACK_QK, V_PERM><<<dim3(nwin, 2), 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, nwin, p0, M_band, o_ring_mask);
    }
}

void launch_near_band(int n_near, int shift, int pack_qk, int v_perm,
                          const __half* qkvg, const __half* pq, const __half* pk,
                          __half* out, int H, int W,
                          int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask, cudaStream_t stream) {
    if (pack_qk && v_perm)      launch_nc_any_impl<true,  true >(n_near, shift, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
    else if (pack_qk)           launch_nc_any_impl<true,  false>(n_near, shift, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
    else if (v_perm)            launch_nc_any_impl<false, true >(n_near, shift, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
    else                        launch_nc_any_impl<false, false>(n_near, shift, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
}

void launch_near_any(int n_near, int shift, int pack_qk, int v_perm,
                         const __half* qkvg, const __half* pq, const __half* pk,
                         __half* out, int H, int W, cudaStream_t stream) {
    launch_near_band(n_near, shift, pack_qk, v_perm, qkvg, pq, pk, out, H, W, 0, -1, 0, -1, -1, stream);
}

}  // namespace fr_attn_near_host
