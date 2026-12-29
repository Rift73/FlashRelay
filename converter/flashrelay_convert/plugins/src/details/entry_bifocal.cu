#include "fr_plugin_common.h"
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

// =========================================================================
// Unified All-Resolution Bifocal W8 + W32 Attention Plugin
// (Packed QK+V Layout, SM75..SM120 Zero-Spill — Full 2-CTA/SM Speed Everywhere)
// =========================================================================
namespace fr_attn_near_host {
void launch_near_any(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W, cudaStream_t stream);
}  // namespace fr_attn_near_host

namespace entry_attn_far_host {
void launch_w32_any(
    int nf, int shifted, int half_qk, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    const int4* desc, int ntiles, __half* out,
    int H, int W, cudaStream_t stream);
}  // namespace entry_attn_far_host

namespace entry_bifocal_attn {
using namespace nvinfer1;

void launch_near_fp32qk_band(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask, cudaStream_t stream);

static void make_w32_tiles(std::vector<int4>& dst, int H, int W, int shift) {
    dst.clear();
    int const sh = shift ? 16 : 0;
    for (int oy = -sh; oy < H; oy += 32) {
        for (int ox = -sh; ox < W; ox += 32) {
            int const y0 = oy < 0 ? -oy : 0;
            int const x0 = ox < 0 ? -ox : 0;
            int const y1 = (H - oy < 32) ? (H - oy) : 32;
            int const x1 = (W - ox < 32) ? (W - ox) : 32;
            int const vh = y1 - y0, vw = x1 - x0;
            int const valid = vh * vw;
            if (valid <= 0) continue;
            for (int first = 0; first < valid; first += 256) {
                int const cnt = (valid - first > 256) ? 256 : (valid - first);
                dst.push_back(int4{oy, ox, (y0 << 16) | x0, (first << 16) | (vw << 8) | (cnt - 1)});
            }
        }
    }
}

__device__ __forceinline__ int qk_off_packed(int r, int c) {
    return ((r >> 3) * 1536) + ((c >> 3) * 64) + ((r & 7) * 8) + (c & 7);
}
__device__ __forceinline__ size_t vg_off_packed(int M, int r, int c) {
    return static_cast<size_t>(M) * 192 + static_cast<size_t>(r) * 256 + (c - 192);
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

// 1-Barrier W8 Near Attention (serves n_near=4 fast path + arbitrary (H, W) FP32-QK fallback)
template <int H_PER_CTA, int SHIFT, bool HALF_QK, bool PACK_QK = false, bool V_PERM = false>
__global__ __launch_bounds__(H_PER_CTA * 128, (H_PER_CTA == 2) ? 3 : 4) void near_w8_4w_kernel(
    __half const* __restrict__ qkvg,
    __half const* __restrict__ pq,
    __half const* __restrict__ pk,
    __half* __restrict__ out,
    int H, int W,
    int wy_off = 0,
    int p0 = 0,
    int M_band = -1,
    int o_ring_mask = -1) {
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
    int const nh = (H + SHIFT + 7) >> 3;
    int const nw = (W + SHIFT + 7) >> 3;
    int const pb = nh * 8 - H - SHIFT;
    int const pr = nw * 8 - W - SHIFT;
    int const M_tot = (M_band > 0) ? M_band : (H * W);

    int const bid = blockIdx.x;
    int const h_base = blockIdx.y * H_PER_CTA;
    int const origin_y = ((bid / nw) + wy_off) * 8 - SHIFT;
    int const origin_x = (bid % nw) * 8 - SHIFT;

    int const tid = threadIdx.x;
    int const warp = tid >> 5, lane = tid & 31;
    int const lhead = warp >> 2;
    int const qtile = warp & 3;

    __shared__ __half sm_q[H_PER_CTA][64][32];
    __shared__ __half sm_k[H_PER_CTA][64][32];
    __shared__ __half sm_v[H_PER_CTA][64][32];

    {
        int const lh = tid >> 7;
        int const gh = h_base + lh;
        int const lt = tid & 127;
        int const r0 = lt >> 2;
        int const c = lt & 3;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int const r = p * 32 + r0;
            int const ry = fr_mirror_idx_pad(origin_y + (r >> 3), H, SHIFT, pb);
            int const rx = fr_mirror_idx_pad(origin_x + (r & 7), W, SHIFT, pr);
            int const mp = (ry - p0) * W + rx;
            int const sc = swz32_v2(r, c) * 8;
            if (c < 3) {
                cp_async_16_ca(&sm_q[lh][r][sc], PACK_QK ? (qkvg + qk_off_packed(mp, gh * 24 + c * 8)) : (qkvg + static_cast<size_t>(mp) * 448 + gh * 24 + c * 8));
                cp_async_16_ca(&sm_k[lh][r][sc], PACK_QK ? (qkvg + qk_off_packed(mp, 96 + gh * 24 + c * 8)) : (qkvg + static_cast<size_t>(mp) * 448 + 96 + gh * 24 + c * 8));
            } else {
                cp_async_16_ca(&sm_q[lh][r][sc], pq + (gh * 64 + r) * 8);
                cp_async_16_ca(&sm_k[lh][r][sc], pk + (gh * 64 + r) * 8);
            }
            cp_async_16_ca(&sm_v[lh][r][sc], PACK_QK ? (qkvg + vg_off_packed(M_tot, mp, 192 + gh * 32 + c * 8)) : (qkvg + static_cast<size_t>(mp) * 448 + 192 + gh * 32 + c * 8));
        }
    }
    cp_async_commit(); cp_async_wait<0>();
    __syncthreads();

    int const m_base = qtile * 16;
    unsigned q_reg[2][4];
    {
        int const r = m_base + (lane & 15);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int const c8 = swz32_v2(r, kh * 2 + (lane >> 4));
            ldmatrix_x4(q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], &sm_q[lhead][r][c8 * 8]);
        }
    }
    if constexpr (HALF_QK) {
        __half2 sc = __float2half2_rn(LOG2E_INV_SQRT24);
        unsigned sc_u = *reinterpret_cast<unsigned*>(&sc);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh)
            #pragma unroll
            for (int r = 0; r < 4; ++r) q_reg[kh][r] = mul_f16x2(q_reg[kh][r], sc_u);
    }

    unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
    float denom0 = 0.f, denom1 = 0.f;
    if constexpr (HALF_QK) {
        unsigned sh0[8], sh1[8];
        unsigned m0_h = 0xfbffu | (0xfbffu << 16), m1_h = m0_h;
        #pragma unroll
        for (int nj2 = 0; nj2 < 4; ++nj2) {
            unsigned d0a = 0u, d1a = 0u, d0b = 0u, d1b = 0u;
            int const kr = nj2 * 16 + (lane & 15);
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned k0, k1, k2, k3;
                int const kc8 = swz32_v2(kr, kh * 2 + (lane >> 4));
                ldmatrix_x4(k0, k1, k2, k3, &sm_k[lhead][kr][kc8 * 8]);
                mma_m16n8k16_f16(d0a, d1a, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k2, d0a, d1a);
                mma_m16n8k16_f16(d0b, d1b, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k1, k3, d0b, d1b);
            }
            sh0[nj2 * 2 + 0] = d0a; sh1[nj2 * 2 + 0] = d1a;
            sh0[nj2 * 2 + 1] = d0b; sh1[nj2 * 2 + 1] = d1b;
            m0_h = max_f16x2(m0_h, max_f16x2(d0a, d0b));
            m1_h = max_f16x2(m1_h, max_f16x2(d1a, d1b));
        }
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
                ldmatrix_x4_trans(v0, v1, v2, v3, &sm_v[lhead][vr][vc8 * 8]);
                mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
            }
        }
        float2 sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
        denom0 = sf0.x + sf0.y; denom1 = sf1.x + sf1.y;
    } else {
        float s_r0[16], s_r1[16];
        float mn0 = -1e30f, mn1 = -1e30f;
        #pragma unroll
        for (int nj2 = 0; nj2 < 4; ++nj2) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            int const kr = nj2 * 16 + (lane & 15);
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned k0, k1, k2, k3;
                int const kc8 = swz32_v2(kr, kh * 2 + (lane >> 4));
                ldmatrix_x4(k0, k1, k2, k3, &sm_k[lhead][kr][kc8 * 8]);
                mma_m16n8k16_f32(a0, a1, a2, a3, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k2, a0, a1, a2, a3);
                mma_m16n8k16_f32(b0, b1, b2, b3, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k1, k3, b0, b1, b2, b3);
            }
            s_r0[nj2 * 4 + 0] = a0 * LOG2E_INV_SQRT24; s_r0[nj2 * 4 + 1] = a1 * LOG2E_INV_SQRT24;
            s_r1[nj2 * 4 + 0] = a2 * LOG2E_INV_SQRT24; s_r1[nj2 * 4 + 1] = a3 * LOG2E_INV_SQRT24;
            s_r0[nj2 * 4 + 2] = b0 * LOG2E_INV_SQRT24; s_r0[nj2 * 4 + 3] = b1 * LOG2E_INV_SQRT24;
            s_r1[nj2 * 4 + 2] = b2 * LOG2E_INV_SQRT24; s_r1[nj2 * 4 + 3] = b3 * LOG2E_INV_SQRT24;
            mn0 = fmaxf(mn0, fmaxf(fmaxf(s_r0[nj2 * 4 + 0], s_r0[nj2 * 4 + 1]), fmaxf(s_r0[nj2 * 4 + 2], s_r0[nj2 * 4 + 3])));
            mn1 = fmaxf(mn1, fmaxf(fmaxf(s_r1[nj2 * 4 + 0], s_r1[nj2 * 4 + 1]), fmaxf(s_r1[nj2 * 4 + 2], s_r1[nj2 * 4 + 3])));
        }
        mn0 = fmaxf(mn0, __shfl_xor_sync(0xffffffffu, mn0, 1)); mn0 = fmaxf(mn0, __shfl_xor_sync(0xffffffffu, mn0, 2));
        mn1 = fmaxf(mn1, __shfl_xor_sync(0xffffffffu, mn1, 1)); mn1 = fmaxf(mn1, __shfl_xor_sync(0xffffffffu, mn1, 2));
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            float p00 = exp2f(s_r0[kk * 4 + 0] - mn0), p01 = exp2f(s_r0[kk * 4 + 1] - mn0);
            float p02 = exp2f(s_r0[kk * 4 + 2] - mn0), p03 = exp2f(s_r0[kk * 4 + 3] - mn0);
            float p10 = exp2f(s_r1[kk * 4 + 0] - mn1), p11 = exp2f(s_r1[kk * 4 + 1] - mn1);
            float p12 = exp2f(s_r1[kk * 4 + 2] - mn1), p13 = exp2f(s_r1[kk * 4 + 3] - mn1);
            denom0 += (p00 + p01) + (p02 + p03);
            denom1 += (p10 + p11) + (p12 + p13);
            __half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
            __half2 h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
            unsigned a0 = *reinterpret_cast<unsigned*>(&h0), a1 = *reinterpret_cast<unsigned*>(&h1);
            unsigned a2 = *reinterpret_cast<unsigned*>(&h2), a3 = *reinterpret_cast<unsigned*>(&h3);
            int const vr = kk * 16 + (lane & 15);
            #pragma unroll
            for (int vj2 = 0; vj2 < 2; ++vj2) {
                unsigned v0, v1, v2, v3;
                int const vc8 = swz32_v2(vr, vj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(v0, v1, v2, v3, &sm_v[lhead][vr][vc8 * 8]);
                mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
            }
        }
    }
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

    int const gh = h_base + lhead;
    int const r0_loc = m_base + (lane >> 2);
    int const r1_loc = r0_loc + 8;
    auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
        int const ry = origin_y + (r_loc >> 3), rx = origin_x + (r_loc & 7);
        if (ry >= 0 && ry < H && rx >= 0 && rx < W) {
            size_t const mp = static_cast<size_t>(ry - p0) * W + rx;
            uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                PACK_QK ? (qkvg + vg_off_packed(M_tot, static_cast<int>(mp), 320 + gh * 32 + t4 * 8))
                        : (qkvg + mp * 448 + 320 + gh * 32 + t4 * 8)));
            __half2* yh = reinterpret_cast<__half2*>(&yq);
            __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
            }
            int const o_ry = (o_ring_mask >= 0) ? (ry & o_ring_mask) : ry;
            size_t const o_mp = static_cast<size_t>(o_ry) * W + rx;
            *reinterpret_cast<uint4*>(out + o_mp * 128 + gh * 32 + t4 * 8) = yq;
        }
    };
    gate_store(r0_loc, u0);
    gate_store(r1_loc, u1);
}

class BifocalAttnPlugin final : public IPluginV3,
                               public IPluginV3OneCore,
                               public IPluginV3OneBuild,
                               public IPluginV3OneRuntime {
    int n_near_, near_shift_, far_shift_, half_qk_, far_ws_, pack_qk_{0}, v_perm_{0}, hwc8_{0};
    cudaStream_t aux_stream_{};
    cudaEvent_t ev_start_{};
    cudaEvent_t ev_done_{};
    int4* w32_desc_d_{};
    int w32_desc_cap_{0};
    int w32_ntiles_{0};
    int last_H_{0};
    int last_W_{0};
    PluginField f_[6];
    PluginFieldCollection fc_{6, f_};

    void init_fields() noexcept {
        f_[0] = {"n_near",     &n_near_,     PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift", &near_shift_, PluginFieldType::kINT32, 1};
        f_[2] = {"far_shift",  &far_shift_,  PluginFieldType::kINT32, 1};
        f_[3] = {"half_qk",    &half_qk_,    PluginFieldType::kINT32, 1};
        f_[4] = {"far_ws",     &far_ws_,     PluginFieldType::kINT32, 1};
        f_[5] = {"hwc8",       &hwc8_,       PluginFieldType::kINT32, 1};
    }
    int ni_req() const noexcept { return n_near_ == 4 ? 3 : 5; }

    void launch_near(__half const* q, __half const* pqn, __half const* pkn, __half* yo,
                     int H, int W, int eff_pack_qk, cudaStream_t stream) const noexcept {
        int const shift = near_shift_ ? 4 : 0;
        int const nh = (H + shift + 7) >> 3, nw = (W + shift + 7) >> 3;
        int const nwin = nh * nw;
        if (half_qk_) {
            fr_attn_near_host::launch_near_any(n_near_, shift, eff_pack_qk, v_perm_, q, pqn, pkn, yo, H, W, stream);
            return;
        }
        // FP32-QK fallback (supports PACK_QK and V_PERM)
        launch_near_fp32qk_band(n_near_, shift, eff_pack_qk, v_perm_, q, pqn, pkn, yo, H, W, 0, nwin, 0, H * W, -1, stream);
    }

public:
    BifocalAttnPlugin(int nn, int ns, int fs, int hq, int fws, int pqk = 0, int vp = 0, int hwc8 = 0)
        : n_near_(nn), near_shift_(ns), far_shift_(fs), half_qk_(hq), far_ws_(fws), pack_qk_(pqk), v_perm_(vp), hwc8_(hwc8) {
        init_fields();
    }
    ~BifocalAttnPlugin() override {
        if (ev_done_)    cudaEventDestroy(ev_done_);
        if (ev_start_)   cudaEventDestroy(ev_start_);
        if (aux_stream_) cudaStreamDestroy(aux_stream_);
        if (w32_desc_d_) cudaFree(w32_desc_d_);
    }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override {
        return new (std::nothrow) BifocalAttnPlugin(n_near_, near_shift_, far_shift_, half_qk_, far_ws_, pack_qk_, v_perm_, hwc8_);
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override {
        if (pack_qk_ && v_perm_) return "FR_BifocalAttnFast";
        if (pack_qk_)            return "FR_BifocalAttnQK";
        if (v_perm_)             return "FR_BifocalAttnV";
        return "FR_BifocalAttn";
    }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != ni_req()) return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != ni_req() || no != 1 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        out[0].d[hwc8_ ? 1 : 3] = b.constant(128);
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != ni_req() || no != 1 || p < 0 || p > ni) return false;
        bool const is_act = (p == 0 || p == ni);
        if (is_act ? !fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        return io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == ni_req() && no == 1 && far_ws_ == 32 && in[0].desc.dims.d[hwc8_ ? 1 : 3] == 448) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* inDesc, int32_t nbIn, PluginTensorDesc const*, int32_t) noexcept override {
        if (n_near_ < 4 && !aux_stream_) {
            cudaStream_t st = nullptr;
            cudaEvent_t es = nullptr, ed = nullptr;
            if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&es, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ed, cudaEventDisableTiming) != cudaSuccess) {
                if (ed) cudaEventDestroy(ed);
                if (es) cudaEventDestroy(es);
                if (st) cudaStreamDestroy(st);
                return 1;
            }
            aux_stream_ = st;
            ev_start_ = es;
            ev_done_ = ed;
        }
        if (n_near_ < 4 && inDesc && nbIn > 0) {
            int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]);
            int const W = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
            if (H > 0 && W > 0 && (H != last_H_ || W != last_W_ || !w32_desc_d_)) {
                std::vector<int4> h_desc;
                make_w32_tiles(h_desc, H, W, far_shift_);
                int const nt = static_cast<int>(h_desc.size());
                if (nt > w32_desc_cap_) {
                    if (w32_desc_d_) { cudaFree(w32_desc_d_); w32_desc_d_ = nullptr; w32_desc_cap_ = 0; }
                    if (cudaMalloc(&w32_desc_d_, static_cast<size_t>(nt) * sizeof(int4)) != cudaSuccess) return 1;
                    w32_desc_cap_ = nt;
                }
                if (nt > 0) {
                    if (cudaMemcpyAsync(w32_desc_d_, h_desc.data(), static_cast<size_t>(nt) * sizeof(int4),
                                        cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
                        cudaStreamSynchronize(aux_stream_) != cudaSuccess) {
                        return 1;
                    }
                }
                w32_ntiles_ = nt;
                last_H_ = H;
                last_W_ = W;
            }
        }
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]), W = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const M = H * W;
        int const eff_pack_qk = (pack_qk_ && ((M & 7) == 0)) ? 1 : 0;
        auto* q   = static_cast<__half const*>(in[0]);
        auto* pqn = static_cast<__half const*>(in[1]);
        auto* pkn = static_cast<__half const*>(in[2]);
        auto* yo  = static_cast<__half*>(out[0]);
        int const nf = 4 - n_near_;
        if (nf > 0) {
            if (!w32_desc_d_ || last_H_ != H || last_W_ != W || w32_ntiles_ <= 0) return 1;
            if (cudaEventRecord(ev_start_, stream) != cudaSuccess) return 1;
            if (cudaStreamWaitEvent(aux_stream_, ev_start_, 0) != cudaSuccess) return 1;
            auto* pqf = static_cast<__half const*>(in[3]);
            auto* pkf = static_cast<__half const*>(in[4]);
            entry_attn_far_host::launch_w32_any(
                nf, far_shift_ != 0 ? 1 : 0, half_qk_, eff_pack_qk, v_perm_,
                q, pqf, pkf, w32_desc_d_, w32_ntiles_, yo, H, W, aux_stream_);
            launch_near(q, pqn, pkn, yo, H, W, eff_pack_qk, stream);
            if (cudaEventRecord(ev_done_, aux_stream_) != cudaSuccess) return 1;
            if (cudaStreamWaitEvent(stream, ev_done_, 0) != cudaSuccess) return 1;
            return cudaGetLastError() == cudaSuccess ? 0 : 1;
        }
        launch_near(q, pqn, pkn, yo, H, W, eff_pack_qk, stream);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

template <int PQK, int VP>
class BifocalAttnCreator final : public IPluginCreatorV3One {
    PluginField f_[6];
    PluginFieldCollection fc_{6, f_};

public:
    BifocalAttnCreator() {
        f_[0] = {"n_near",     nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift", nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"far_shift",  nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"half_qk",    nullptr, PluginFieldType::kINT32, 1};
        f_[4] = {"far_ws",     nullptr, PluginFieldType::kINT32, 1};
        f_[5] = {"hwc8",       nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override {
        if constexpr (PQK && VP) return "FR_BifocalAttnFast";
        else if constexpr (PQK)  return "FR_BifocalAttnQK";
        else if constexpr (VP)   return "FR_BifocalAttnV";
        else                     return "FR_BifocalAttn";
    }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int nn = 2, ns = 0, fs = 0, hq = 1, fws = 32, hwc8 = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int v = *static_cast<int const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "n_near")) nn = v;
                else if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
                else if (!std::strcmp(fc->fields[i].name, "far_shift")) fs = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) hq = v;
                else if (!std::strcmp(fc->fields[i].name, "far_ws")) fws = v;
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) hwc8 = v;
            }
        }
        return new (std::nothrow) BifocalAttnPlugin(nn, ns, fs, hq, fws, PQK, VP, hwc8);
    }
};

static BifocalAttnCreator<0, 0> g_creator;
static BifocalAttnCreator<1, 0> g_creator_qk;
static BifocalAttnCreator<0, 1> g_creator_v;
static BifocalAttnCreator<1, 1> g_creator_fast;

template <int H_PER_CTA, int SHIFT>
static inline void launch_near_fp32qk_impl(
    int gy, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask, cudaStream_t stream) {
    dim3 const g(nwin_band, gy, 1);
    int const threads = H_PER_CTA * 128;
    if (pack_qk && v_perm) near_w8_4w_kernel<H_PER_CTA, SHIFT, false, true,  true ><<<g, threads, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
    else if (pack_qk)      near_w8_4w_kernel<H_PER_CTA, SHIFT, false, true,  false><<<g, threads, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
    else if (v_perm)       near_w8_4w_kernel<H_PER_CTA, SHIFT, false, false, true ><<<g, threads, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
    else                   near_w8_4w_kernel<H_PER_CTA, SHIFT, false, false, false><<<g, threads, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
}

void launch_near_fp32qk_band(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask, cudaStream_t stream) {
    if (n_near == 1) {
        if (shift == 0) launch_near_fp32qk_impl<1, 0>(1, pack_qk, v_perm, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
        else            launch_near_fp32qk_impl<1, 4>(1, pack_qk, v_perm, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
    } else if (n_near == 2) {
        if (shift == 0) launch_near_fp32qk_impl<2, 0>(1, pack_qk, v_perm, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
        else            launch_near_fp32qk_impl<2, 4>(1, pack_qk, v_perm, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
    } else {
        if (shift == 0) launch_near_fp32qk_impl<2, 0>(2, pack_qk, v_perm, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
        else            launch_near_fp32qk_impl<2, 4>(2, pack_qk, v_perm, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
    }
}

void launch_near4_band(
    int shift, int half_qk, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask, cudaStream_t stream) {
    dim3 const g(nwin_band, 2, 1);
    if (half_qk) {
        if (shift == 0) {
            if (pack_qk && v_perm) near_w8_4w_kernel<2, 0, true,  true,  true ><<<g, 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
            else if (pack_qk)      near_w8_4w_kernel<2, 0, true,  true,  false><<<g, 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
            else if (v_perm)       near_w8_4w_kernel<2, 0, true,  false, true ><<<g, 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
            else                   near_w8_4w_kernel<2, 0, true,  false, false><<<g, 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
        } else {
            if (pack_qk && v_perm) near_w8_4w_kernel<2, 4, true,  true,  true ><<<g, 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
            else if (pack_qk)      near_w8_4w_kernel<2, 4, true,  true,  false><<<g, 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
            else if (v_perm)       near_w8_4w_kernel<2, 4, true,  false, true ><<<g, 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
            else                   near_w8_4w_kernel<2, 4, true,  false, false><<<g, 256, 0, stream>>>(qkvg, pq, pk, out, H, W, wy_off, p0, M_band, o_ring_mask);
        }
    } else {
        launch_near_fp32qk_band(4, shift, pack_qk, v_perm, qkvg, pq, pk, out, H, W, wy_off, nwin_band, p0, M_band, o_ring_mask, stream);
    }
}

void collect_creators(nvinfer1::IPluginCreatorInterface** dst, int32_t& idx) noexcept {
    dst[idx++] = &g_creator;
    dst[idx++] = &g_creator_qk;
    dst[idx++] = &g_creator_v;
    dst[idx++] = &g_creator_fast;
}
}  // namespace entry_bifocal_attn

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    static nvinfer1::IPluginCreatorInterface* cs[4];
    int32_t idx = 0;
    entry_bifocal_attn::collect_creators(cs, idx);
    nb = idx;
    return cs;
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
