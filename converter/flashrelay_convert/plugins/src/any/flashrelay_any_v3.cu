#ifndef NOMINMAX
#define NOMINMAX
#endif
#if defined(_WIN32)
#define FR_ANY_EXPORT __declspec(dllexport)
#define FR_ANY_LAMBDA_INLINE
#else
#define FR_ANY_EXPORT __attribute__((visibility("default")))
#define FR_ANY_LAMBDA_INLINE __attribute__((always_inline))
#endif
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

using namespace nvinfer1;
using namespace nvcuda;

namespace fr_any_v3 {

// =========================================================================================
// Common Type, Math, and PTX MMA Helpers
// =========================================================================================

static inline size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }
static inline int next_pow2(int v) noexcept {
    int p = 16;
    while (p < v && p < (1 << 20)) p <<= 1;
    return p;
}
static inline int query_l2_bytes() noexcept {
    int dev = 0, l2 = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 64 * 1024 * 1024;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) return 64 * 1024 * 1024;
    return l2;
}

__device__ __forceinline__ int fr_mirror_idx_pad(int v, int side, int pad_lo, int pad_hi) {
    if (v < 0) return (side > pad_lo) ? -v : 0;
    if (v >= side) return (side > pad_hi) ? (2 * (side - 1) - v) : (side - 1);
    return v;
}
static inline int mirror_idx_pad_host(int v, int side, int pad_lo, int pad_hi) noexcept {
    if (v < 0) return (side > pad_lo) ? -v : 0;
    if (v >= side) return (side > pad_hi) ? (2 * (side - 1) - v) : (side - 1);
    return v;
}

__device__ __forceinline__ float exact_gelu(float x) {
    float const z = x * 0.7071067811865475f;
    float const az = fabsf(z);
    float const t = 1.0f / fmaf(0.3275911f, az, 1.0f);
    float const poly = t * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    float const e = fmaf(-poly, exp2f(-1.4426950408889634f * az * az), 1.0f);
    return 0.5f * x * (1.0f + copysignf(e, z));
}

template <typename T> __device__ __forceinline__ float act_to_f32(T v);
template <> __device__ __forceinline__ float act_to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float act_to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T f32_to_act(float v);
template <> __device__ __forceinline__ __half f32_to_act<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 f32_to_act<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T> __device__ __forceinline__ float2 u32_to_f2(unsigned u);
template <> __device__ __forceinline__ float2 u32_to_f2<__half>(unsigned u) {
    return __half22float2(*reinterpret_cast<__half2 const*>(&u));
}
template <> __device__ __forceinline__ float2 u32_to_f2<__nv_bfloat16>(unsigned u) {
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&u));
}

template <typename T> __device__ __forceinline__ unsigned f2_to_u32(float a, float b);
template <> __device__ __forceinline__ unsigned f2_to_u32<__half>(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned const*>(&h);
}
template <> __device__ __forceinline__ unsigned f2_to_u32<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned const*>(&h);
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
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
template <typename T>
__device__ __forceinline__ void mma_m16n8k16_act_f32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3);

template <>
__device__ __forceinline__ void mma_m16n8k16_act_f32<__half>(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3) {
    mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
template <>
__device__ __forceinline__ void mma_m16n8k16_act_f32<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, void const* gmem_ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ int swz32_v2(int r, int c8) { return c8 ^ ((r >> 1) & 3); }
__device__ __forceinline__ int swz128(int r, int c8) { return c8 ^ (r & 7); }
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
    return make_uint4((t & 2) ? r0 : a0, (t & 2) ? r1 : a1, (t & 2) ? b0 : r0, (t & 2) ? b1 : r1);
}
__device__ __forceinline__ unsigned ex2_f16x2(unsigned x) {
    unsigned y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ unsigned max_f16x2(unsigned a, unsigned b) {
    unsigned y; asm("max.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}
__device__ __forceinline__ unsigned sub_f16x2(unsigned a, unsigned b) {
    unsigned y; asm("sub.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}
__device__ __forceinline__ unsigned mul_f16x2(unsigned a, unsigned b) {
    unsigned y; asm("mul.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}

// =========================================================================================
// Block Sub-Kernels (Zero-Spill: STACK:0 LOCAL:0)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(256, 2)
void k1_ln_qkvg_band(
    ActT const* __restrict__ X_full,
    float const* __restrict__ ln_w,
    float const* __restrict__ ln_b,
    __half const* __restrict__ W_qkvg,
    float const* __restrict__ B_qkvg,
    __half* __restrict__ QKVG_band,
    int p0_tok, int M_band)
{
    extern __shared__ __half smem[];
    __half (*sm_x)[136] = reinterpret_cast<__half (*)[136]>(smem);
    __half (*sm_w)[72]  = reinterpret_cast<__half (*)[72]>(smem + 128 * 136);

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const m0 = blockIdx.x * 128;
    int const sub = lane >> 4, j = lane & 15, c0 = j * 8;

    float lw[8], lb[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { lw[k] = ln_w[c0 + k]; lb[k] = ln_b[c0 + k]; }

    for (int r_it = 0; r_it < 8; ++r_it) {
        int const r = warp * 16 + r_it * 2 + sub;
        int const lr = m0 + r;
        float v[8];
        if (lr < M_band) {
            uint4 u = *reinterpret_cast<uint4 const*>(X_full + static_cast<size_t>(p0_tok + lr) * 128 + c0);
            unsigned const* up = reinterpret_cast<unsigned const*>(&u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = u32_to_f2<ActT>(up[k]);
                v[2 * k] = f.x; v[2 * k + 1] = f.y;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = 0.f;
        }
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += v[k];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
        float const mean = sum * (1.f / 128.f);
        float sq = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { v[k] -= mean; sq += v[k] * v[k]; }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
        float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
        __half h_out[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) h_out[k] = __float2half_rn(v[k] * inv * lw[k] + lb[k]);
        *reinterpret_cast<uint4*>(&sm_x[r][c0]) = *reinterpret_cast<uint4 const*>(h_out);
    }
    __syncthreads();

    int const wm = warp >> 1, wn = warp & 1;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki)
            wmma::load_matrix_sync(a_frag[mi][ki], &sm_x[wm * 32 + mi * 16][ki * 16], 136);
    __syncthreads();

    #pragma unroll
    for (int nb = 0; nb < 7; ++nb) {
        int const col0 = nb * 64;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256;
            *reinterpret_cast<uint4*>(&sm_w[u >> 3][(u & 7) * 8]) =
                *reinterpret_cast<uint4 const*>(W_qkvg + (u >> 3) * 448 + col0 + (u & 7) * 8);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                wmma::fill_fragment(acc[mi][ni], __float2half(0.f));

        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
            wmma::load_matrix_sync(b0, &sm_w[ki * 16][wn * 32 + 0], 72);
            wmma::load_matrix_sync(b1, &sm_w[ki * 16][wn * 32 + 16], 72);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                wmma::mma_sync(acc[mi][0], a_frag[mi][ki], b0, acc[mi][0]);
                wmma::mma_sync(acc[mi][1], a_frag[mi][ki], b1, acc[mi][1]);
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            wmma::store_matrix_sync(&sm_x[wm * 32 + mi * 16][wn * 32 + 0],  acc[mi][0], 136, wmma::mem_row_major);
            wmma::store_matrix_sync(&sm_x[wm * 32 + mi * 16][wn * 32 + 16], acc[mi][1], 136, wmma::mem_row_major);
        }
        __syncthreads();

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256, r = u >> 3, nc = (u & 7) * 8;
            if (m0 + r < M_band) {
                __half h8[8];
                *reinterpret_cast<uint4*>(h8) = *reinterpret_cast<uint4 const*>(&sm_x[r][nc]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) h8[k] = __float2half_rn(__half2float(h8[k]) + B_qkvg[col0 + nc + k]);
                *reinterpret_cast<uint4*>(QKVG_band + static_cast<size_t>(m0 + r) * 448 + col0 + nc) =
                    *reinterpret_cast<uint4 const*>(h8);
            }
        }
        __syncthreads();
    }
}

template <int NNEAR, int SHIFT, bool PAIR>
__global__ __launch_bounds__(256, 4)
void k2a_near_compact_gated(
    __half const* __restrict__ qkvg,
    __half const* __restrict__ pq,
    __half const* __restrict__ pk,
    __half* __restrict__ out,
    int H, int W, int wy_off, int nwin_band, int p0, int o_ring_mask)
{
    constexpr int UNITS = 2;
    int const nh = (H + SHIFT + 7) >> 3;
    int const nw = (W + SHIFT + 7) >> 3;
    int const nwin = (nwin_band > 0) ? nwin_band : (nh * nw);
    int const pb = nh * 8 - H - SHIFT;
    int const pr = nw * 8 - W - SHIFT;
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;

    int const t = threadIdx.x, warp = t >> 5, lane = t & 31, lhead = warp >> 2, qtile = warp & 3;
    int const lt = t & 127;
    int const logical = (NNEAR == 1 && PAIR) ? (static_cast<int>(blockIdx.x) * 2 + lhead) : static_cast<int>(blockIdx.x);
    int const bid = (logical < nwin) ? logical : (nwin - 1);
    int const gh = (NNEAR == 1) ? 0 : (static_cast<int>(blockIdx.y) * 2 + lhead);
    int const origin_y = ((bid / nw) + wy_off) * 8 - SHIFT;
    int const origin_x = (bid % nw) * 8 - SHIFT;

    __shared__ __align__(16) __half sm_k[UNITS][64][32];
    __shared__ __align__(16) __half sm_v[UNITS][64][32];
    __shared__ int sm_py[UNITS][8];
    __shared__ int sm_px[UNITS][8];

    if (lt < 8) {
        sm_py[lhead][lt] = (fr_mirror_idx_pad(origin_y + lt, H, SHIFT, pb) - p0) * W;
        sm_px[lhead][lt] = fr_mirror_idx_pad(origin_x + lt, W, SHIFT, pr);
    }
    __syncthreads();

    auto phys = [&](int r) { return sm_py[lhead][r >> 3] + sm_px[lhead][r & 7]; };

    {
        int const c = lt & 3;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int const r = (lt >> 2) + p * 32, mp = phys(r), sc = 8 * swz32_v2(r, c);
            auto ksrc = (c == 3)
                ? (pk + (gh * 64 + r) * 8)
                : (qkvg + static_cast<size_t>(mp) * 448 + 96 + gh * 24 + c * 8);
            cp_async_16(&sm_k[lhead][r][sc], ksrc);
            cp_async_16(&sm_v[lhead][r][sc], qkvg + static_cast<size_t>(mp) * 448 + 192 + gh * 32 + c * 8);
        }
        cp_async_commit();
    }

    int const m_base = qtile * 16;
    unsigned q_reg[2][4];
    int const rr = m_base + (lane >> 2);
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int const p = rr + 8 * r, mp = phys(p);
        __half const* q = qkvg + static_cast<size_t>(mp) * 448 + gh * 24 + (lane & 3) * 2;
        q_reg[0][r]     = __ldg(reinterpret_cast<unsigned const*>(q));
        q_reg[0][2 + r] = __ldg(reinterpret_cast<unsigned const*>(q + 8));
        q_reg[1][r]     = __ldg(reinterpret_cast<unsigned const*>(q + 16));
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
    unsigned pm = max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
    pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
    pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
    unsigned const mn0_u = __byte_perm(pm, 0u, 0x1010);
    unsigned const mn1_u = __byte_perm(pm, 0u, 0x3232);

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
    uint4 u0 = quad_transpose_4x4(pv0[0], pv0[1], pv0[2], pv0[3], t4);
    uint4 u1 = quad_transpose_4x4(pv1[0], pv1[1], pv1[2], pv1[3], t4);

    int const r0_loc = m_base + (lane >> 2);
    int const r1_loc = r0_loc + 8;
    auto gate_store = [&](int r_loc, uint4 yq) {
        int const ry = origin_y + (r_loc >> 3), rx = origin_x + (r_loc & 7);
        if (logical < nwin && ry >= 0 && ry < H && rx >= 0 && rx < W) {
            int const mp = (ry - p0) * W + rx;
            uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                qkvg + static_cast<size_t>(mp) * 448 + 320 + gh * 32 + t4 * 8));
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

template <int NF, int SHIFT, bool HALF_QK>
__global__ __launch_bounds__(HALF_QK ? 256 : 512, HALF_QK ? 2 : 1)
void k2b_far_w32_gated(
    __half const* __restrict__ qkvg,
    __half const* __restrict__ pq,
    __half const* __restrict__ pk,
    int4 const* __restrict__ desc,
    __half* __restrict__ out,
    int H, int W, int pb, int pr, int p0, int o_ring_mask)
{
    constexpr int BM = 256, BN = 64, N = 1024;
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t4 = lane & 3;
    int const fhead = static_cast<int>(blockIdx.y), ghead = 4 - NF + fhead;

    __shared__ __align__(16) __half kv[2][2][BN][32];
    __shared__ __align__(16) __half qs[BM][32];
    __shared__ int sm_py[32];
    __shared__ int sm_px[32];
    __shared__ uint16_t sm_qpos[BM];
    __shared__ volatile float od[HALF_QK ? 1 : 4][HALF_QK ? 1 : BM * 2];

    if constexpr (!HALF_QK) {
        od[0][tid] = -1e30f; od[1][tid] = -1e30f; od[2][tid] = 0.f; od[3][tid] = 0.f;
    }

    int4 const d = __ldg(desc + blockIdx.x);
    if (tid < 32) {
        sm_py[tid] = (fr_mirror_idx_pad(d.x + tid, H, SHIFT, pb) - p0) * W;
        sm_px[tid] = fr_mirror_idx_pad(d.y + tid, W, SHIFT, pr);
    }
    if (tid < BM) {
        int const y0 = d.z >> 16, x0 = d.z & 0xffff;
        int const first = d.w >> 16, vw = (d.w >> 8) & 0xff, cnt = (d.w & 0xff) + 1;
        int const idx = first + (tid < cnt ? tid : (cnt - 1));
        int const qy = (vw == 32) ? (y0 + (idx >> 5)) : (y0 + idx / vw);
        int const qx = (vw == 32) ? (x0 + (idx & 31)) : (x0 + idx % vw);
        sm_qpos[tid] = static_cast<uint16_t>((qy << 5) | qx);
    }
    __syncthreads();

    constexpr int NTHREADS = HALF_QK ? 256 : 512;
    #pragma unroll
    for (int i = tid; i < BM * 4; i += NTHREADS) {
        int const rr = i >> 2, c = i & 3;
        int const pos = static_cast<int>(sm_qpos[rr]);
        int const mp = sm_py[pos >> 5] + sm_px[pos & 31];
        uint4 x = (c == 3)
            ? __ldg(reinterpret_cast<uint4 const*>(pq + (fhead * N + pos) * 8))
            : __ldg(reinterpret_cast<uint4 const*>(qkvg + static_cast<size_t>(mp) * 448 + ghead * 24 + c * 8));
        if constexpr (HALF_QK) {
            __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
            unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
            x.x = mul_f16x2(x.x, sc_u); x.y = mul_f16x2(x.y, sc_u);
            x.z = mul_f16x2(x.z, sc_u); x.w = mul_f16x2(x.w, sc_u);
        }
        *reinterpret_cast<uint4*>(&qs[rr][swz32_v2(rr, c) * 8]) = x;
    }

    auto stage = [&](int iter_idx, int slot) {
        int const base = iter_idx * BN;
        if constexpr (HALF_QK) {
            {
                int const u = tid, r = u >> 2, c = u & 3, j = base + r;
                int const mp = sm_py[j >> 5] + sm_px[j & 31];
                cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8], qkvg + static_cast<size_t>(mp) * 448 + 192 + ghead * 32 + c * 8);
            }
            if (tid < 192) {
                int const c = tid >> 6, r = tid & 63, j = base + r;
                int const mp = sm_py[j >> 5] + sm_px[j & 31];
                cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8], qkvg + static_cast<size_t>(mp) * 448 + 96 + ghead * 24 + c * 8);
            } else {
                int const r = tid - 192, j = base + r;
                cp_async_16(&kv[slot][0][r][swz32_v2(r, 3) * 8], pk + (fhead * N + j) * 8);
            }
        } else {
            if (tid >= 256) {
                int const u = tid - 256, r = u >> 2, c = u & 3, j = base + r;
                int const mp = sm_py[j >> 5] + sm_px[j & 31];
                cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8], qkvg + static_cast<size_t>(mp) * 448 + 192 + ghead * 32 + c * 8);
            } else if (tid < 192) {
                int const c = tid >> 6, r = tid & 63, j = base + r;
                int const mp = sm_py[j >> 5] + sm_px[j & 31];
                cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8], qkvg + static_cast<size_t>(mp) * 448 + 96 + ghead * 24 + c * 8);
            } else {
                int const r = tid - 192, j = base + r;
                cp_async_16(&kv[slot][0][r][swz32_v2(r, 3) * 8], pk + (fhead * N + j) * 8);
            }
        }
        cp_async_commit();
    };

    constexpr int NKK = BN / 16;
    stage(0, 0); cp_async_wait<0>(); __syncthreads();

    if constexpr (HALF_QK) {
        constexpr int NJ = BN / 8;
        unsigned maxlog_h[2] = {0xfbfffbffu, 0xfbfffbffu};
        float denom0[2] = {}, denom1[2] = {}, acc[2][4][4] = {};

        #pragma unroll 1
        for (int iter = 0; iter < N / BN; ++iter) {
            int const cur_st = iter & 1;
            unsigned sh0[2][NJ] = {}, sh1[2][NJ] = {};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                #pragma unroll
                for (int num = 0; num < 2; ++num) {
                    unsigned q0, q1, q2, q3;
                    int const qrr = (warp + 8 * num) * 16 + (lane & 15);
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
                if (kh == 0 && iter + 1 < N / BN) stage(iter + 1, cur_st ^ 1);
            }
            #pragma unroll
            for (int num = 0; num < 2; ++num) {
                unsigned m0_h = 0xfbfffbffu, m1_h = m0_h;
                #pragma unroll
                for (int nj = 0; nj < NJ; ++nj) {
                    m0_h = max_f16x2(m0_h, sh0[num][nj]);
                    m1_h = max_f16x2(m1_h, sh1[num][nj]);
                }
                unsigned pm = max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
                pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
                pm = max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
                unsigned const new_m = max_f16x2(maxlog_h[num], pm);
                if (!__all_sync(0xffffffffu, new_m == maxlog_h[num])) {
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

        int4 const d_ep = __ldg(desc + blockIdx.x);
        int const cnt = (d_ep.w & 0xff) + 1;
        auto gate_store = [&](int r_loc, uint4 yq) {
            if (r_loc >= cnt) return;
            int const pos = static_cast<int>(sm_qpos[r_loc]);
            int const gy = d_ep.x + (pos >> 5), gx = d_ep.y + (pos & 31);
            int const mp = (gy - p0) * W + gx;
            uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                qkvg + static_cast<size_t>(mp) * 448 + 320 + ghead * 32 + t4 * 8));
            __half2* yh = reinterpret_cast<__half2*>(&yq);
            __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
            }
            int const o_gy = (o_ring_mask >= 0) ? (gy & o_ring_mask) : gy;
            size_t const o_mp = static_cast<size_t>(o_gy) * W + gx;
            *reinterpret_cast<uint4*>(out + o_mp * 128 + ghead * 32 + t4 * 8) = yq;
        };

        #pragma unroll
        for (int num = 0; num < 2; ++num) {
            int const r0 = (warp + 8 * num) * 16 + (lane >> 2);
            int const r1 = r0 + 8;
            float const inv0 = 1.0f / denom0[num], inv1 = 1.0f / denom1[num];
            unsigned o0[4], o1[4];
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                __half2 h0 = __floats2half2_rn(acc[num][vj][0] * inv0, acc[num][vj][1] * inv0);
                __half2 h1 = __floats2half2_rn(acc[num][vj][2] * inv1, acc[num][vj][3] * inv1);
                o0[vj] = *reinterpret_cast<unsigned*>(&h0);
                o1[vj] = *reinterpret_cast<unsigned*>(&h1);
            }
            gate_store(r0, quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4));
            gate_store(r1, quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4));
        }
    } else {
        float acc[4][4] = {};
        #pragma unroll 1
        for (int iter = 0; iter < N / BN; ++iter) {
            int const cur_st = iter & 1;
            if (iter + 1 < N / BN) stage(iter + 1, cur_st ^ 1);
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
            if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
        }
        int const r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
        float const inv0 = 1.0f / od[2][tid], inv1 = 1.0f / od[3][tid];
        int4 const d_ep = __ldg(desc + blockIdx.x);
        int const cnt = (d_ep.w & 0xff) + 1;
        auto gate_store = [&](int r_loc, uint4 yq) {
            if (r_loc >= cnt) return;
            int const pos = static_cast<int>(sm_qpos[r_loc]);
            int const gy = d_ep.x + (pos >> 5), gx = d_ep.y + (pos & 31);
            int const mp = (gy - p0) * W + gx;
            uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                qkvg + static_cast<size_t>(mp) * 448 + 320 + ghead * 32 + t4 * 8));
            __half2* yh = reinterpret_cast<__half2*>(&yq);
            __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
            }
            int const o_gy = (o_ring_mask >= 0) ? (gy & o_ring_mask) : gy;
            size_t const o_mp = static_cast<size_t>(o_gy) * W + gx;
            *reinterpret_cast<uint4*>(out + o_mp * 128 + ghead * 32 + t4 * 8) = yq;
        };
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

template <typename ActT, bool HAS_IET_FAR>
__global__ __launch_bounds__(256, 2)
void k3_proj_ln2_fc1_ring(
    __half const* __restrict__ O_ring,
    __half const* __restrict__ O_far_iet,
    __half const* __restrict__ QKVG_full,
    ActT const* __restrict__ X_full,
    __half const* __restrict__ W_proj,
    float const* __restrict__ B_proj,
    float const* __restrict__ ln2_w,
    float const* __restrict__ ln2_b,
    __half const* __restrict__ W_fc1,
    float const* __restrict__ B_fc1,
    float const* __restrict__ lng_w,
    float const* __restrict__ lng_b,
    ActT* __restrict__ Z_inner,
    __half* __restrict__ A_inner,
    __half* __restrict__ GN_proj,
    int H, int W, int proj_r0, int M_proj, int inner_off_tok, int M_ffn, int o_ring_mask, int n_near)
{
    extern __shared__ __half smem[];
    __half (*sm_zn)[136] = reinterpret_cast<__half (*)[136]>(smem);
    __half (*sm_w)[72]   = reinterpret_cast<__half (*)[72]>(smem + 64 * 136);
    __half (*sm_out)[72] = reinterpret_cast<__half (*)[72]>(smem + 64 * 136 + 128 * 72);

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const m0 = blockIdx.x * 64;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const u = tid + it * 256, r = u >> 4, c8 = (u & 15) * 8;
        int const lr = m0 + r;
        if (lr < M_proj) {
            int const dr = lr / W, gx = lr - dr * W;
            int const gy = proj_r0 + dr;
            if constexpr (HAS_IET_FAR) {
                int const tw_iet = (W + 15) >> 4;
                int const nt_iet = ((H + 15) >> 4) * tw_iet;
                int const near_ch = n_near * 32;
                if (c8 < near_ch) {
                    *reinterpret_cast<uint4*>(&sm_zn[r][c8]) =
                        *reinterpret_cast<uint4 const*>(O_ring + (static_cast<size_t>(gy) * W + gx) * 128 + c8);
                } else {
                    int const h_loc = (c8 - near_ch) >> 5;
                    int const d_off = c8 & 31;
                    int const f_win = (gy >> 4) * tw_iet + (gx >> 4);
                    int const f_tok = ((gy & 15) << 4) | (gx & 15);
                    uint4 yq = __ldg(reinterpret_cast<uint4 const*>(
                        O_far_iet + ((static_cast<size_t>(h_loc * nt_iet + f_win) * 256 + f_tok) * 32 + d_off)));
                    uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                        QKVG_full + (static_cast<size_t>(gy) * W + gx) * 448 + 320 + c8));
                    __half2* yh = reinterpret_cast<__half2*>(&yq);
                    __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                        yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
                    }
                    *reinterpret_cast<uint4*>(&sm_zn[r][c8]) = yq;
                }
            } else {
                int const o_gy = (o_ring_mask >= 0) ? (gy & o_ring_mask) : gy;
                *reinterpret_cast<uint4*>(&sm_zn[r][c8]) =
                    *reinterpret_cast<uint4 const*>(O_ring + (static_cast<size_t>(o_gy) * W + gx) * 128 + c8);
            }
        } else {
            *reinterpret_cast<uint4*>(&sm_zn[r][c8]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> o_frag[8];
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki)
        wmma::load_matrix_sync(o_frag[ki], &sm_zn[wm * 16][ki * 16], 136);
    __syncthreads();

    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
        int const col0 = nb * 64;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256;
            *reinterpret_cast<uint4*>(&sm_w[u >> 3][(u & 7) * 8]) =
                *reinterpret_cast<uint4 const*>(W_proj + (u >> 3) * 128 + col0 + (u & 7) * 8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc0, acc1;
        wmma::fill_fragment(acc0, __float2half(0.f));
        wmma::fill_fragment(acc1, __float2half(0.f));
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
            wmma::load_matrix_sync(b0, &sm_w[ki * 16][wn * 32 + 0], 72);
            wmma::load_matrix_sync(b1, &sm_w[ki * 16][wn * 32 + 16], 72);
            wmma::mma_sync(acc0, o_frag[ki], b0, acc0);
            wmma::mma_sync(acc1, o_frag[ki], b1, acc1);
        }
        wmma::store_matrix_sync(&sm_zn[wm * 16][col0 + wn * 32 + 0],  acc0, 136, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm_zn[wm * 16][col0 + wn * 32 + 16], acc1, 136, wmma::mem_row_major);
        __syncthreads();
    }

    int const sub = lane >> 4, j = lane & 15, c0 = j * 8;
    int const proj_r0_tok = proj_r0 * W;
    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int const r = warp * 8 + r_it * 2 + sub;
        int const lr = m0 + r;
        float zf[8];
        if (lr < M_proj) {
            __half p8[8];
            *reinterpret_cast<uint4*>(p8) = *reinterpret_cast<uint4 const*>(&sm_zn[r][c0]);
            uint4 ux = *reinterpret_cast<uint4 const*>(X_full + static_cast<size_t>(proj_r0_tok + lr) * 128 + c0);
            unsigned const* uxp = reinterpret_cast<unsigned const*>(&ux);
            ActT zb[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = u32_to_f2<ActT>(uxp[k]);
                zb[2*k]   = f32_to_act<ActT>(xf.x + __half2float(p8[2*k])   + B_proj[c0 + 2*k]);
                zb[2*k+1] = f32_to_act<ActT>(xf.y + __half2float(p8[2*k+1]) + B_proj[c0 + 2*k + 1]);
                zf[2*k]   = act_to_f32<ActT>(zb[2*k]);
                zf[2*k+1] = act_to_f32<ActT>(zb[2*k+1]);
            }
            int const ir = lr - inner_off_tok;
            if (ir >= 0 && ir < M_ffn)
                *reinterpret_cast<uint4*>(Z_inner + static_cast<size_t>(ir) * 128 + c0) = *reinterpret_cast<uint4 const*>(zb);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) zf[k] = 0.f;
        }
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += zf[k];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
        float const mean = sum * (1.f / 128.f);
        float sq = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { zf[k] -= mean; sq += zf[k] * zf[k]; }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
        float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
        __half zn8[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) zn8[k] = __float2half_rn(zf[k] * inv * ln2_w[c0 + k] + ln2_b[c0 + k]);
        *reinterpret_cast<uint4*>(&sm_zn[r][c0]) = *reinterpret_cast<uint4 const*>(zn8);
    }
    __syncthreads();

    #pragma unroll
    for (int ki = 0; ki < 8; ++ki)
        wmma::load_matrix_sync(o_frag[ki], &sm_zn[wm * 16][ki * 16], 136);
    __syncthreads();

    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        int const col0 = nb * 64;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256;
            *reinterpret_cast<uint4*>(&sm_w[u >> 3][(u & 7) * 8]) =
                *reinterpret_cast<uint4 const*>(W_fc1 + (u >> 3) * 256 + col0 + (u & 7) * 8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc0, acc1;
        wmma::fill_fragment(acc0, __float2half(0.f));
        wmma::fill_fragment(acc1, __float2half(0.f));
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
            wmma::load_matrix_sync(b0, &sm_w[ki * 16][wn * 32 + 0], 72);
            wmma::load_matrix_sync(b1, &sm_w[ki * 16][wn * 32 + 16], 72);
            wmma::mma_sync(acc0, o_frag[ki], b0, acc0);
            wmma::mma_sync(acc1, o_frag[ki], b1, acc1);
        }
        if (nb < 2) {
            wmma::store_matrix_sync(&sm_out[wm * 16][wn * 32 + 0],  acc0, 72, wmma::mem_row_major);
            wmma::store_matrix_sync(&sm_out[wm * 16][wn * 32 + 16], acc1, 72, wmma::mem_row_major);
            __syncthreads();
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int const u = tid + it * 256, r = u >> 3, nc = (u & 7) * 8;
                int const ir = (m0 + r) - inner_off_tok;
                if (ir >= 0 && ir < M_ffn) {
                    __half h8[8];
                    *reinterpret_cast<uint4*>(h8) = *reinterpret_cast<uint4 const*>(&sm_out[r][nc]);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) h8[k] = __float2half_rn(exact_gelu(__half2float(h8[k]) + B_fc1[col0 + nc + k]));
                    *reinterpret_cast<uint4*>(A_inner + static_cast<size_t>(ir) * 128 + col0 + nc) = *reinterpret_cast<uint4 const*>(h8);
                }
            }
        } else {
            int const g_col = (nb - 2) * 64;
            wmma::store_matrix_sync(&sm_zn[wm * 16][g_col + wn * 32 + 0],  acc0, 136, wmma::mem_row_major);
            wmma::store_matrix_sync(&sm_zn[wm * 16][g_col + wn * 32 + 16], acc1, 136, wmma::mem_row_major);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int const r = warp * 8 + r_it * 2 + sub;
        int const lr = m0 + r;
        if (lr < M_proj) {
            __half h8[8];
            *reinterpret_cast<uint4*>(h8) = *reinterpret_cast<uint4 const*>(&sm_zn[r][c0]);
            float gf[8], sum = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                gf[k] = exact_gelu(__half2float(h8[k]) + B_fc1[128 + c0 + k]);
                sum += gf[k];
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.f / 128.f);
            float sq = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { gf[k] -= mean; sq += gf[k] * gf[k]; }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) h8[k] = __float2half_rn(gf[k] * inv * lng_w[c0 + k] + lng_b[c0 + k]);
            *reinterpret_cast<uint4*>(GN_proj + static_cast<size_t>(lr) * 128 + c0) = *reinterpret_cast<uint4 const*>(h8);
        }
    }
}

// Standalone LN + FC1 + GELU + LN_g (for side_ffn_g4)
template <typename ActT>
__global__ __launch_bounds__(256, 2)
void k_standalone_ln_fc1_band(
    ActT const* __restrict__ X_full,
    float const* __restrict__ ln_w,
    float const* __restrict__ ln_b,
    __half const* __restrict__ W_fc1,
    float const* __restrict__ B_fc1,
    float const* __restrict__ lng_w,
    float const* __restrict__ lng_b,
    __half* __restrict__ A_inner,
    __half* __restrict__ GN_proj,
    int proj_r0_tok, int M_proj, int inner_off_tok, int M_ffn)
{
    extern __shared__ __half smem[];
    __half (*sm_zn)[136] = reinterpret_cast<__half (*)[136]>(smem);
    __half (*sm_w)[72]   = reinterpret_cast<__half (*)[72]>(smem + 64 * 136);
    __half (*sm_out)[72] = reinterpret_cast<__half (*)[72]>(smem + 64 * 136 + 128 * 72);

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const m0 = blockIdx.x * 64;
    int const sub = lane >> 4, j = lane & 15, c0 = j * 8;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int const r = warp * 8 + r_it * 2 + sub;
        int const lr = m0 + r;
        float zf[8];
        if (lr < M_proj) {
            uint4 ux = *reinterpret_cast<uint4 const*>(X_full + static_cast<size_t>(proj_r0_tok + lr) * 128 + c0);
            unsigned const* uxp = reinterpret_cast<unsigned const*>(&ux);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = u32_to_f2<ActT>(uxp[k]);
                zf[2*k] = xf.x; zf[2*k+1] = xf.y;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) zf[k] = 0.f;
        }
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += zf[k];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
        float const mean = sum * (1.f / 128.f);
        float sq = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { zf[k] -= mean; sq += zf[k] * zf[k]; }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
        float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
        __half zn8[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) zn8[k] = __float2half_rn(zf[k] * inv * ln_w[c0 + k] + ln_b[c0 + k]);
        *reinterpret_cast<uint4*>(&sm_zn[r][c0]) = *reinterpret_cast<uint4 const*>(zn8);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> o_frag[8];
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki)
        wmma::load_matrix_sync(o_frag[ki], &sm_zn[wm * 16][ki * 16], 136);
    __syncthreads();

    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        int const col0 = nb * 64;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256;
            *reinterpret_cast<uint4*>(&sm_w[u >> 3][(u & 7) * 8]) =
                *reinterpret_cast<uint4 const*>(W_fc1 + (u >> 3) * 256 + col0 + (u & 7) * 8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc0, acc1;
        wmma::fill_fragment(acc0, __float2half(0.f));
        wmma::fill_fragment(acc1, __float2half(0.f));
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
            wmma::load_matrix_sync(b0, &sm_w[ki * 16][wn * 32 + 0], 72);
            wmma::load_matrix_sync(b1, &sm_w[ki * 16][wn * 32 + 16], 72);
            wmma::mma_sync(acc0, o_frag[ki], b0, acc0);
            wmma::mma_sync(acc1, o_frag[ki], b1, acc1);
        }
        if (nb < 2) {
            wmma::store_matrix_sync(&sm_out[wm * 16][wn * 32 + 0],  acc0, 72, wmma::mem_row_major);
            wmma::store_matrix_sync(&sm_out[wm * 16][wn * 32 + 16], acc1, 72, wmma::mem_row_major);
            __syncthreads();
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int const u = tid + it * 256, r = u >> 3, nc = (u & 7) * 8;
                int const ir = (m0 + r) - inner_off_tok;
                if (ir >= 0 && ir < M_ffn) {
                    __half h8[8];
                    *reinterpret_cast<uint4*>(h8) = *reinterpret_cast<uint4 const*>(&sm_out[r][nc]);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) h8[k] = __float2half_rn(exact_gelu(__half2float(h8[k]) + B_fc1[col0 + nc + k]));
                    *reinterpret_cast<uint4*>(A_inner + static_cast<size_t>(ir) * 128 + col0 + nc) = *reinterpret_cast<uint4 const*>(h8);
                }
            }
        } else {
            int const g_col = (nb - 2) * 64;
            wmma::store_matrix_sync(&sm_zn[wm * 16][g_col + wn * 32 + 0],  acc0, 136, wmma::mem_row_major);
            wmma::store_matrix_sync(&sm_zn[wm * 16][g_col + wn * 32 + 16], acc1, 136, wmma::mem_row_major);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int const r = warp * 8 + r_it * 2 + sub;
        int const lr = m0 + r;
        if (lr < M_proj) {
            __half h8[8];
            *reinterpret_cast<uint4*>(h8) = *reinterpret_cast<uint4 const*>(&sm_zn[r][c0]);
            float gf[8], sum = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                gf[k] = exact_gelu(__half2float(h8[k]) + B_fc1[128 + c0 + k]);
                sum += gf[k];
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.f / 128.f);
            float sq = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { gf[k] -= mean; sq += gf[k] * gf[k]; }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) h8[k] = __float2half_rn(gf[k] * inv * lng_w[c0 + k] + lng_b[c0 + k]);
            *reinterpret_cast<uint4*>(GN_proj + static_cast<size_t>(lr) * 128 + c0) = *reinterpret_cast<uint4 const*>(h8);
        }
    }
}

template <typename ActT>
__global__ __launch_bounds__(256, 1)
void k4_spatial_dw_fc2_res_band(
    __half const* __restrict__ A_inner,
    __half const* __restrict__ GN_proj,
    ActT const* __restrict__ Z_inner,
    float const* __restrict__ dw_w,
    float const* __restrict__ dw_b,
    __half const* __restrict__ W_fc2,
    float const* __restrict__ B_fc2,
    ActT* __restrict__ Y_full,
    int H, int W, int ffn_r0, int ffn_r1, int proj_r0)
{
    extern __shared__ __half smem[];
    __half (*sm_gn)[18][128] = reinterpret_cast<__half (*)[18][128]>(smem);
    __half (*sm_h)[136]      = reinterpret_cast<__half (*)[136]>(smem);
    __half (*sm_w)[136]      = reinterpret_cast<__half (*)[136]>(smem + 10 * 18 * 128);

    int const tid = threadIdx.x, warp = tid >> 5;
    int const wm = warp >> 1, wn = warp & 1;
    int const x0 = blockIdx.x * 16;
    int const y0 = ffn_r0 + blockIdx.y * 8;

    for (int u = tid; u < 180 * 16; u += 256) {
        int const p = u >> 4, c8 = (u & 15) * 8;
        int const hy = p / 18, hx = p % 18;
        int const gy = y0 + hy - 1, gx = x0 + hx - 1;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W)
            *reinterpret_cast<uint4*>(&sm_gn[hy][hx][c8]) =
                *reinterpret_cast<uint4 const*>(GN_proj + static_cast<size_t>((gy - proj_r0) * W + gx) * 128 + c8);
        else
            *reinterpret_cast<uint4*>(&sm_gn[hy][hx][c8]) = make_uint4(0, 0, 0, 0);
    }
    for (int it = 0; it < 8; ++it) {
        int const u = tid + it * 256, r = u >> 4, c8 = (u & 15) * 8;
        *reinterpret_cast<uint4*>(&sm_w[r][c8]) = *reinterpret_cast<uint4 const*>(W_fc2 + r * 128 + c8);
    }
    __syncthreads();

    __half h_buf[8][8];
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int const u = tid + it * 256, pix = u >> 4, c8 = (u & 15) * 8;
        int const ly = pix >> 4, lx = pix & 15;
        int const gy = y0 + ly, gx = x0 + lx;
        if (gy < ffn_r1 && gx < W) {
            float acc[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = dw_b[c8 + k];
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    __half g8[8];
                    *reinterpret_cast<uint4*>(g8) = *reinterpret_cast<uint4 const*>(&sm_gn[ly + ky][lx + kx][c8]);
                    float const* wk = dw_w + (ky * 3 + kx) * 128 + c8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += __half2float(g8[k]) * wk[k];
                }
            }
            __half a8[8];
            *reinterpret_cast<uint4*>(a8) = *reinterpret_cast<uint4 const*>(A_inner + static_cast<size_t>((gy - ffn_r0) * W + gx) * 128 + c8);
            #pragma unroll
            for (int k = 0; k < 8; ++k) h_buf[it][k] = __float2half_rn(__half2float(a8[k]) * acc[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) h_buf[it][k] = __float2half(0.f);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int const u = tid + it * 256;
        *reinterpret_cast<uint4*>(&sm_h[u >> 4][(u & 15) * 8]) = *reinterpret_cast<uint4 const*>(h_buf[it]);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            wmma::fill_fragment(acc[mi][ni], __float2half(0.f));
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
        wmma::load_matrix_sync(af[0], &sm_h[wm * 32 + 0][ki * 16], 136);
        wmma::load_matrix_sync(af[1], &sm_h[wm * 32 + 16][ki * 16], 136);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
            wmma::load_matrix_sync(bf, &sm_w[ki * 16][wn * 64 + ni * 16], 136);
            wmma::mma_sync(acc[0][ni], af[0], bf, acc[0][ni]);
            wmma::mma_sync(acc[1][ni], af[1], bf, acc[1][ni]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            wmma::store_matrix_sync(&sm_h[wm * 32 + mi * 16][wn * 64 + ni * 16], acc[mi][ni], 136, wmma::mem_row_major);
    __syncthreads();

    for (int it = 0; it < 8; ++it) {
        int const u = tid + it * 256, pix = u >> 4, c8 = (u & 15) * 8;
        int const gy = y0 + (pix >> 4), gx = x0 + (pix & 15);
        if (gy < ffn_r1 && gx < W) {
            __half f8[8];
            *reinterpret_cast<uint4*>(f8) = *reinterpret_cast<uint4 const*>(&sm_h[pix][c8]);
            uint4 uz = *reinterpret_cast<uint4 const*>(Z_inner + static_cast<size_t>((gy - ffn_r0) * W + gx) * 128 + c8);
            unsigned const* uzp = reinterpret_cast<unsigned const*>(&uz);
            ActT yb[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 zf = u32_to_f2<ActT>(uzp[k]);
                yb[2*k]   = f32_to_act<ActT>(zf.x + __half2float(f8[2*k])   + B_fc2[c8 + 2*k]);
                yb[2*k+1] = f32_to_act<ActT>(zf.y + __half2float(f8[2*k+1]) + B_fc2[c8 + 2*k + 1]);
            }
            *reinterpret_cast<uint4*>(Y_full + static_cast<size_t>(gy * W + gx) * 128 + c8) = *reinterpret_cast<uint4 const*>(yb);
        }
    }
}

static void init_block_smem_attrs() noexcept {
    // Set per loaded CUDA image (avoid process-global static guards on Linux multi-engine loads).
    int constexpr sm1 = (128 * 136 + 128 * 72) * 2;
    int constexpr sm3 = (64 * 136 + 128 * 72 + 64 * 72) * 2;
    int constexpr sm4 = (10 * 18 * 128 + 128 * 136) * 2;
    cudaFuncSetAttribute(k1_ln_qkvg_band<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm1);
    cudaFuncSetAttribute(k1_ln_qkvg_band<__half>,        cudaFuncAttributeMaxDynamicSharedMemorySize, sm1);
    cudaFuncSetAttribute(k3_proj_ln2_fc1_ring<__nv_bfloat16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm3);
    cudaFuncSetAttribute(k3_proj_ln2_fc1_ring<__half,        false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm3);
    cudaFuncSetAttribute(k3_proj_ln2_fc1_ring<__nv_bfloat16, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, sm3);
    cudaFuncSetAttribute(k3_proj_ln2_fc1_ring<__half,        true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, sm3);
    cudaFuncSetAttribute(k_standalone_ln_fc1_band<__nv_bfloat16>,    cudaFuncAttributeMaxDynamicSharedMemorySize, sm3);
    cudaFuncSetAttribute(k_standalone_ln_fc1_band<__half>,           cudaFuncAttributeMaxDynamicSharedMemorySize, sm3);
    cudaFuncSetAttribute(k4_spatial_dw_fc2_res_band<__nv_bfloat16>,  cudaFuncAttributeMaxDynamicSharedMemorySize, sm4);
    cudaFuncSetAttribute(k4_spatial_dw_fc2_res_band<__half>,         cudaFuncAttributeMaxDynamicSharedMemorySize, sm4);
    cudaFuncSetAttribute(k2b_far_w32_gated<2, 0,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(k2b_far_w32_gated<2, 16, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(k2b_far_w32_gated<3, 0,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(k2b_far_w32_gated<3, 16, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

static void launch_near_disp(int n_near, int nsh, __half const* qkvg, __half const* pq, __half const* pk,
                             __half* out, int H, int W, int wy0, int nwin, int p0, int o_mask, cudaStream_t s) {
    if (n_near == 1) {
        int const g = (nwin + 1) >> 1;
        if (nsh == 0) k2a_near_compact_gated<1, 0, true><<<dim3(g, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        else          k2a_near_compact_gated<1, 4, true><<<dim3(g, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
    } else if (n_near == 2) {
        if (nsh == 0) k2a_near_compact_gated<2, 0, false><<<dim3(nwin, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        else          k2a_near_compact_gated<2, 4, false><<<dim3(nwin, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
    } else {
        if (nsh == 0) k2a_near_compact_gated<2, 0, false><<<dim3(nwin, 2), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        else          k2a_near_compact_gated<2, 4, false><<<dim3(nwin, 2), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
    }
}

static void launch_far_disp(int nf, int fsh, int half_qk, __half const* qkvg, __half const* pq, __half const* pk,
                            int4 const* desc, int ntiles, __half* out, int H, int W, int p0, int o_mask, cudaStream_t s) {
    int const nh_w = (H + fsh + 31) >> 5, nw_w = (W + fsh + 31) >> 5;
    int const pb = nh_w * 32 - H - fsh, pr = nw_w * 32 - W - fsh;
    if (half_qk) {
        if (fsh) {
            if (nf == 2) k2b_far_w32_gated<2, 16, true><<<dim3(ntiles, 2), 256, 0, s>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, o_mask);
            else         k2b_far_w32_gated<3, 16, true><<<dim3(ntiles, 3), 256, 0, s>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, o_mask);
        } else {
            if (nf == 2) k2b_far_w32_gated<2, 0,  true><<<dim3(ntiles, 2), 256, 0, s>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, o_mask);
            else         k2b_far_w32_gated<3, 0,  true><<<dim3(ntiles, 3), 256, 0, s>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, o_mask);
        }
    } else {
        if (fsh) {
            if (nf == 2) k2b_far_w32_gated<2, 16, false><<<dim3(ntiles, 2), 512, 0, s>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, o_mask);
            else         k2b_far_w32_gated<3, 16, false><<<dim3(ntiles, 3), 512, 0, s>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, o_mask);
        } else {
            if (nf == 2) k2b_far_w32_gated<2, 0,  false><<<dim3(ntiles, 2), 512, 0, s>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, o_mask);
            else         k2b_far_w32_gated<3, 0,  false><<<dim3(ntiles, 3), 512, 0, s>>>(qkvg, pq, pk, desc, out, H, W, pb, pr, p0, o_mask);
        }
    }
}

// =========================================================================================
// L2 Horizontal Band Scheduler
// =========================================================================================

struct BandSpec {
    int r0{0}, r1{0}, p0{0}, p1{0}, wy0{0}, wy1{0}, far_off{0}, far_cnt{0}, ffn_r0{0}, ffn_r1{0}, proj_r0{0}, proj_r1{0};
};
struct BlockPlan {
    std::vector<BandSpec> bands;
    std::vector<int4> far_descs;
    int ring_H{0}, o_ring_mask{-1};
    size_t ws_shared{0}, ws_o{0}, ws_total{0};
};

static void build_plan(
    BlockPlan& plan, int H, int W, int n_near, int near_shift, int far_shift,
    int l2_bytes, int budget_pct, bool reverse_order) {
    plan.bands.clear(); plan.far_descs.clear();
    plan.ring_H = 0; plan.o_ring_mask = -1;
    plan.ws_shared = plan.ws_o = plan.ws_total = 0;
    if (H <= 0 || W <= 0) return;

    int const nf = 4 - n_near;
    int const nsh = near_shift ? 4 : 0;
    int const fsh = far_shift ? 16 : 0;
    size_t const row_qkvg = static_cast<size_t>(W) * 448u * sizeof(__half);
    size_t const full_qkvg = static_cast<size_t>(H) * row_qkvg;

    bool single_band = false;
    int target_h = 128;
    if (l2_bytes < 16 * 1024 * 1024 || H <= 64 ||
        full_qkvg <= (static_cast<size_t>(l2_bytes) * 85u) / 100u) {
        single_band = true;
    } else {
        size_t const budget = (static_cast<size_t>(l2_bytes) * static_cast<size_t>(budget_pct)) / 100u;
        int est = static_cast<int>(budget / row_qkvg);
        target_h = (nf > 0) ? std::max(64, (est / 32) * 32) : std::max(32, (est / 8) * 8);
        if (target_h >= H) single_band = true;
    }

    std::vector<int> bounds;
    bounds.push_back(0);
    if (!single_band) {
        if (nf > 0) {
            std::vector<int> fcuts;
            for (int oy = -fsh + 32; oy < H; oy += 32) if (oy > 0) fcuts.push_back(oy);
            int cur = 0;
            while (H - cur > target_h + 16) {
                int best = -1, best_err = 1 << 30, goal = cur + target_h;
                for (int c : fcuts) {
                    if (c <= cur + 31 || H - c < 32) continue;
                    int err = std::abs(c - goal);
                    if (err < best_err || (err == best_err && c > best)) { best_err = err; best = c; }
                }
                if (best <= cur) break;
                bounds.push_back(best);
                cur = best;
            }
        } else {
            int cur = 0;
            while (H - cur > target_h + 16) {
                int nxt = cur + ((target_h / 8) * 8);
                if (nxt <= cur || H - nxt < 16) break;
                bounds.push_back(nxt);
                cur = nxt;
            }
        }
    }
    bounds.push_back(H);

    int const B = static_cast<int>(bounds.size()) - 1;
    bool const rev = (B > 1) && reverse_order;
    std::vector<BandSpec> pband(B);
    for (int pb = 0; pb < B; ++pb) {
        pband[pb].r0 = bounds[pb]; pband[pb].r1 = bounds[pb + 1];
        pband[pb].wy0 = 1 << 30;   pband[pb].wy1 = 0;
    }

    int const nh_far = (H + fsh + 31) >> 5;
    int const pb_far = nh_far * 32 - H - fsh;
    std::vector<std::vector<int>> band_far_oys(B);
    std::vector<std::vector<int4>> band_descs(B);
    if (nf > 0) {
        for (int oy = -fsh; oy < H; oy += 32) {
            int const y_first = std::max(0, oy), y_end = std::min(H, oy + 32);
            if (y_end <= y_first) continue;
            int owner = B - 1;
            for (int pb = 0; pb < B; ++pb) if (y_first >= bounds[pb] && y_first < bounds[pb + 1]) { owner = pb; break; }
            band_far_oys[owner].push_back(oy);
            for (int ox = -fsh; ox < W; ox += 32) {
                int const y0 = oy < 0 ? -oy : 0, x0 = ox < 0 ? -ox : 0;
                int const y1 = (H - oy < 32) ? (H - oy) : 32, x1 = (W - ox < 32) ? (W - ox) : 32;
                int const vh = y1 - y0, vw = x1 - x0, valid = vh * vw;
                if (valid <= 0) continue;
                for (int first = 0; first < valid; first += 256) {
                    int const cnt = (valid - first > 256) ? 256 : (valid - first);
                    band_descs[owner].push_back(int4{oy, ox, (y0 << 16) | x0, (first << 16) | (vw << 8) | (cnt - 1)});
                }
            }
        }
    }

    int const nh_near = (H + nsh + 7) >> 3;
    int const pb_near = nh_near * 8 - H - nsh;
    for (int wy = 0; wy < nh_near; ++wy) {
        int const oy = wy * 8 - nsh;
        int const y_first = std::max(0, oy), y_last = std::min(H, oy + 8) - 1;
        if (y_last < y_first) continue;
        int const key_y = rev ? y_first : y_last;
        int owner = B - 1;
        for (int pb = 0; pb < B; ++pb) if (key_y >= bounds[pb] && key_y < bounds[pb + 1]) { owner = pb; break; }
        pband[owner].wy0 = std::min(pband[owner].wy0, wy);
        pband[owner].wy1 = std::max(pband[owner].wy1, wy + 1);
    }
    for (int pb = 0; pb < B; ++pb) if (pband[pb].wy0 > pband[pb].wy1) { pband[pb].wy0 = pband[pb].wy1 = 0; }

    plan.bands.resize(B);
    size_t max_qkvg = 0, max_ffn = 0;
    int max_live_span = 0;

    if (!rev) {
        int prev_o_done = 0, prev_ffn_end = 0;
        for (int bi = 0; bi < B; ++bi) {
            int const pb = bi;
            auto& bs = plan.bands[bi];
            bs = pband[pb];
            bs.far_off = static_cast<int>(plan.far_descs.size());
            bs.far_cnt = static_cast<int>(band_descs[pb].size());
            plan.far_descs.insert(plan.far_descs.end(), band_descs[pb].begin(), band_descs[pb].end());

            int min_ry = H, max_ry = -1;
            for (int oy : band_far_oys[pb])
                for (int dy = 0; dy < 32; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, fsh, pb_far);
                    min_ry = std::min(min_ry, ry); max_ry = std::max(max_ry, ry);
                }
            for (int wy = bs.wy0; wy < bs.wy1; ++wy) {
                int const oy = wy * 8 - nsh;
                for (int dy = 0; dy < 8; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, nsh, pb_near);
                    min_ry = std::min(min_ry, ry); max_ry = std::max(max_ry, ry);
                }
            }
            if (min_ry > max_ry) { min_ry = bs.r0; max_ry = bs.r1 - 1; }
            bs.p0 = min_ry; bs.p1 = max_ry + 1;
            max_qkvg = std::max(max_qkvg, static_cast<size_t>(bs.p1 - bs.p0) * row_qkvg);

            int next_near_min_y = H;
            for (int pb2 = pb + 1; pb2 < B; ++pb2)
                if (pband[pb2].wy1 > pband[pb2].wy0)
                    next_near_min_y = std::min(next_near_min_y, std::max(0, pband[pb2].wy0 * 8 - nsh));
            int const o_done = (bi + 1 == B) ? H : std::min(bs.r1, next_near_min_y);

            bs.ffn_r0 = prev_ffn_end;
            bs.ffn_r1 = (bi + 1 == B) ? H : std::max(bs.ffn_r0, o_done - 1);
            if (bs.ffn_r1 > bs.ffn_r0) {
                bs.proj_r0 = std::max(0, bs.ffn_r0 - 1);
                bs.proj_r1 = std::min(H, bs.ffn_r1 + 1);
                size_t const fr_in = static_cast<size_t>(bs.ffn_r1 - bs.ffn_r0);
                size_t const fr_pr = static_cast<size_t>(bs.proj_r1 - bs.proj_r0);
                max_ffn = std::max(max_ffn,
                    align256(fr_in * W * 128u * 2u) + align256(fr_in * W * 128u * 2u) + align256(fr_pr * W * 128u * 2u));
            } else {
                bs.proj_r0 = bs.proj_r1 = bs.ffn_r0;
            }
            int const live_lo = std::min(bs.ffn_r1 > bs.ffn_r0 ? bs.proj_r0 : prev_o_done, prev_o_done);
            int const live_hi = bs.r1 - 1;
            if (live_hi >= live_lo) max_live_span = std::max(max_live_span, live_hi - live_lo + 1);
            prev_o_done = o_done; prev_ffn_end = bs.ffn_r1;
        }
    } else {
        int prev_o_done_lo = H, prev_ffn_r0 = H;
        for (int bi = 0; bi < B; ++bi) {
            int const pb = B - 1 - bi;
            auto& bs = plan.bands[bi];
            bs = pband[pb];
            bs.far_off = static_cast<int>(plan.far_descs.size());
            bs.far_cnt = static_cast<int>(band_descs[pb].size());
            plan.far_descs.insert(plan.far_descs.end(), band_descs[pb].begin(), band_descs[pb].end());

            int min_ry = H, max_ry = -1;
            for (int oy : band_far_oys[pb])
                for (int dy = 0; dy < 32; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, fsh, pb_far);
                    min_ry = std::min(min_ry, ry); max_ry = std::max(max_ry, ry);
                }
            for (int wy = bs.wy0; wy < bs.wy1; ++wy) {
                int const oy = wy * 8 - nsh;
                for (int dy = 0; dy < 8; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, nsh, pb_near);
                    min_ry = std::min(min_ry, ry); max_ry = std::max(max_ry, ry);
                }
            }
            if (min_ry > max_ry) { min_ry = bs.r0; max_ry = bs.r1 - 1; }
            bs.p0 = min_ry; bs.p1 = max_ry + 1;
            max_qkvg = std::max(max_qkvg, static_cast<size_t>(bs.p1 - bs.p0) * row_qkvg);

            int later_near_max_end = 0;
            for (int pb2 = 0; pb2 < pb; ++pb2)
                if (pband[pb2].wy1 > pband[pb2].wy0)
                    later_near_max_end = std::max(later_near_max_end, std::min(H, (pband[pb2].wy1 - 1) * 8 - nsh + 8));
            int const o_done_lo = (bi + 1 == B) ? 0 : std::max(bs.r0, later_near_max_end);

            bs.ffn_r1 = prev_ffn_r0;
            bs.ffn_r0 = (bi + 1 == B) ? 0 : std::min(bs.ffn_r1, o_done_lo + 1);
            if (bs.ffn_r1 > bs.ffn_r0) {
                bs.proj_r0 = std::max(0, bs.ffn_r0 - 1);
                bs.proj_r1 = std::min(H, bs.ffn_r1 + 1);
                size_t const fr_in = static_cast<size_t>(bs.ffn_r1 - bs.ffn_r0);
                size_t const fr_pr = static_cast<size_t>(bs.proj_r1 - bs.proj_r0);
                max_ffn = std::max(max_ffn,
                    align256(fr_in * W * 128u * 2u) + align256(fr_in * W * 128u * 2u) + align256(fr_pr * W * 128u * 2u));
            } else {
                bs.proj_r0 = bs.proj_r1 = bs.ffn_r1;
            }
            int const near_hi = (bs.wy1 > bs.wy0) ? std::min(H, (bs.wy1 - 1) * 8 - nsh + 8) : bs.r1;
            int const live_lo = bs.r0;
            int const live_hi = std::max({bs.r1 - 1, near_hi - 1, (bs.ffn_r1 > bs.ffn_r0 ? bs.proj_r1 - 1 : prev_o_done_lo - 1), prev_o_done_lo - 1});
            if (live_hi >= live_lo) max_live_span = std::max(max_live_span, live_hi - live_lo + 1);
            prev_o_done_lo = o_done_lo; prev_ffn_r0 = bs.ffn_r0;
        }
    }

    if (B == 1) {
        plan.ring_H = 0; plan.o_ring_mask = -1;
        plan.ws_o = align256(static_cast<size_t>(H) * W * 128u * sizeof(__half));
    } else {
        int const rh = next_pow2(max_live_span + 4);
        if (rh >= H) {
            plan.ring_H = 0; plan.o_ring_mask = -1;
            plan.ws_o = align256(static_cast<size_t>(H) * W * 128u * sizeof(__half));
        } else {
            plan.ring_H = rh; plan.o_ring_mask = rh - 1;
            plan.ws_o = align256(static_cast<size_t>(rh) * W * 128u * sizeof(__half));
        }
    }
    plan.ws_shared = align256(std::max(max_qkvg, max_ffn));
    plan.ws_total = plan.ws_shared + plan.ws_o;
}

// =========================================================================================
// PLUGIN 1: FR_AnyStdBlock (21 inputs -> 1 output)
// =========================================================================================

class StdBlockPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_near_{2}, near_shift_{0}, far_shift_{0}, half_qk_{1}, rev_{0};
    PluginField f_[5];
    PluginFieldCollection fc_{5, f_};
    int l2_bytes_{64 * 1024 * 1024};
    int4* d_desc_{nullptr};
    int d_desc_cap_{0};
    int last_H_{0}, last_W_{0};
    BlockPlan plan_;

    void init_f() noexcept {
        f_[0] = {"n_near",     &n_near_,     PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift", &near_shift_, PluginFieldType::kINT32, 1};
        f_[2] = {"far_shift",  &far_shift_,  PluginFieldType::kINT32, 1};
        f_[3] = {"half_qk",    &half_qk_,    PluginFieldType::kINT32, 1};
        f_[4] = {"rev",        &rev_,        PluginFieldType::kINT32, 1};
    }

    template <typename ActT>
    void run_typed(void const* const* in, void* const* out, void* workspace, int H, int W, cudaStream_t stream) noexcept {
        int constexpr sm1 = (128 * 136 + 128 * 72) * 2;
        int constexpr sm3 = (64 * 136 + 128 * 72 + 64 * 72) * 2;
        int constexpr sm4 = (10 * 18 * 128 + 128 * 136) * 2;
        int const nf = 4 - n_near_;
        int const nsh = near_shift_ ? 4 : 0;
        int const fsh = far_shift_ ? 16 : 0;
        int const nw_near = (W + nsh + 7) >> 3;

        auto* ws_raw = static_cast<char*>(workspace);
        auto* ws_shared = reinterpret_cast<__half*>(ws_raw);
        auto* ws_o      = reinterpret_cast<__half*>(ws_raw + plan_.ws_shared);

        auto const* X      = static_cast<ActT const*>(in[0]);
        auto const* ln1_w  = static_cast<float const*>(in[1]);
        auto const* ln1_b  = static_cast<float const*>(in[2]);
        auto const* W_qkvg = static_cast<__half const*>(in[3]);
        auto const* B_qkvg = static_cast<float const*>(in[4]);
        auto const* pq_n   = static_cast<__half const*>(in[5]);
        auto const* pk_n   = static_cast<__half const*>(in[6]);
        auto const* pq_f   = static_cast<__half const*>(in[7]);
        auto const* pk_f   = static_cast<__half const*>(in[8]);
        auto const* W_proj = static_cast<__half const*>(in[9]);
        auto const* B_proj = static_cast<float const*>(in[10]);
        auto const* ln2_w  = static_cast<float const*>(in[11]);
        auto const* ln2_b  = static_cast<float const*>(in[12]);
        auto const* W_fc1  = static_cast<__half const*>(in[13]);
        auto const* B_fc1  = static_cast<float const*>(in[14]);
        auto const* lng_w  = static_cast<float const*>(in[15]);
        auto const* lng_b  = static_cast<float const*>(in[16]);
        auto const* dw_w   = static_cast<float const*>(in[17]);
        auto const* dw_b   = static_cast<float const*>(in[18]);
        auto const* W_fc2  = static_cast<__half const*>(in[19]);
        auto const* B_fc2  = static_cast<float const*>(in[20]);
        auto* Y            = static_cast<ActT*>(out[0]);

        for (size_t bi = 0; bi < plan_.bands.size(); ++bi) {
            auto const& bs = plan_.bands[bi];
            int const M_band = (bs.p1 - bs.p0) * W;
            k1_ln_qkvg_band<ActT><<<(M_band + 127) / 128, 256, sm1, stream>>>(
                X, ln1_w, ln1_b, W_qkvg, B_qkvg, ws_shared, bs.p0 * W, M_band);

            if (nf > 0 && bs.far_cnt > 0) {
                launch_far_disp(nf, fsh, half_qk_, ws_shared, pq_f, pk_f,
                                d_desc_ + bs.far_off, bs.far_cnt, ws_o, H, W, bs.p0, plan_.o_ring_mask, stream);
            }
            int const nwin_band = (bs.wy1 - bs.wy0) * nw_near;
            if (nwin_band > 0) {
                launch_near_disp(n_near_, nsh, ws_shared, pq_n, pk_n, ws_o, H, W,
                                 bs.wy0, nwin_band, bs.p0, plan_.o_ring_mask, stream);
            }
            if (bs.ffn_r1 > bs.ffn_r0) {
                int const M_proj = (bs.proj_r1 - bs.proj_r0) * W;
                int const M_ffn  = (bs.ffn_r1 - bs.ffn_r0) * W;
                size_t const off_a  = align256(static_cast<size_t>(M_ffn) * 128u * sizeof(ActT));
                size_t const off_gn = off_a + align256(static_cast<size_t>(M_ffn) * 128u * sizeof(__half));
                auto* z_in  = reinterpret_cast<ActT*>(ws_raw);
                auto* a_in  = reinterpret_cast<__half*>(ws_raw + off_a);
                auto* gn_pr = reinterpret_cast<__half*>(ws_raw + off_gn);

                k3_proj_ln2_fc1_ring<ActT, false><<<(M_proj + 63) / 64, 256, sm3, stream>>>(
                    ws_o, nullptr, nullptr, X, W_proj, B_proj, ln2_w, ln2_b, W_fc1, B_fc1, lng_w, lng_b,
                    z_in, a_in, gn_pr, H, W, bs.proj_r0, M_proj, (bs.ffn_r0 - bs.proj_r0) * W, M_ffn, plan_.o_ring_mask, n_near_);

                k4_spatial_dw_fc2_res_band<ActT><<<dim3((W + 15) / 16, ((bs.ffn_r1 - bs.ffn_r0) + 7) / 8), 256, sm4, stream>>>(
                    a_in, gn_pr, z_in, dw_w, dw_b, W_fc2, B_fc2, Y, H, W, bs.ffn_r0, bs.ffn_r1, bs.proj_r0);
            }
        }
    }

public:
    StdBlockPlugin(int32_t nn = 2, int32_t ns = 0, int32_t fs = 0, int32_t hq = 1, int32_t rv = 0)
        : n_near_(nn), near_shift_(ns), far_shift_(fs), half_qk_(hq), rev_(rv) { init_f(); }
    ~StdBlockPlugin() override { if (d_desc_) cudaFree(d_desc_); }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) StdBlockPlugin(n_near_, near_shift_, far_shift_, half_qk_, rev_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyStdBlock"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 21) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 21 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 21 || no != 1 || p < 0 || p >= 22) return false;
        if (io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 21) return dt == io[0].desc.type;
        bool const is_f16_w = (p == 3 || p == 5 || p == 6 || p == 7 || p == 8 || p == 9 || p == 13 || p == 19);
        return dt == (is_f16_w ? DataType::kHALF : DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (!in || ni != 21 || no != 1 || in[0].desc.dims.nbDims != 4 || in[0].desc.dims.d[3] != 128) ? 1 : 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const minH = static_cast<int>(in[0].min.d[1] > 0 ? in[0].min.d[1] : in[0].desc.dims.d[1]);
        int const minW = static_cast<int>(in[0].min.d[2] > 0 ? in[0].min.d[2] : in[0].desc.dims.d[2]);
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        if (minH == maxH && minW == maxW) {
            BlockPlan p;
            build_plan(p, maxH, maxW, n_near_, near_shift_, far_shift_, query_l2_bytes(), 62, rev_ != 0);
            return p.ws_total;
        }
        size_t const mt = static_cast<size_t>(maxH) * maxW;
        return align256(mt * 448u * 2u) + align256(mt * 128u * 2u);
    }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni, PluginTensorDesc const*, int32_t) noexcept override {
        if (!in || ni != 21) return 1;
        init_block_smem_attrs();
        l2_bytes_ = query_l2_bytes();
        int const H = static_cast<int>(in[0].dims.d[1]), W = static_cast<int>(in[0].dims.d[2]);
        if (H > 0 && W > 0 && (H != last_H_ || W != last_W_ || (n_near_ < 4 && !d_desc_))) {
            build_plan(plan_, H, W, n_near_, near_shift_, far_shift_, l2_bytes_, 62, rev_ != 0);
            int const nt = static_cast<int>(plan_.far_descs.size());
            if (n_near_ < 4 && nt > 0) {
                if (nt > d_desc_cap_) {
                    if (d_desc_) { cudaFree(d_desc_); d_desc_ = nullptr; d_desc_cap_ = 0; }
                    if (cudaMalloc(&d_desc_, static_cast<size_t>(nt) * sizeof(int4)) != cudaSuccess) return 1;
                    d_desc_cap_ = nt;
                }
                if (cudaMemcpy(d_desc_, plan_.far_descs.data(), static_cast<size_t>(nt) * sizeof(int4), cudaMemcpyHostToDevice) != cudaSuccess)
                    return 1;
            }
            last_H_ = H; last_W_ = W;
        }
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace || plan_.bands.empty()) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]), W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) run_typed<__nv_bfloat16>(in, out, workspace, H, W, stream);
        else                                   run_typed<__half>(in, out, workspace, H, W, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class StdBlockCreator final : public IPluginCreatorV3One {
    PluginField f_[5];
    PluginFieldCollection fc_{5, f_};
public:
    StdBlockCreator() {
        f_[0] = {"n_near",     nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift", nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"far_shift",  nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"half_qk",    nullptr, PluginFieldType::kINT32, 1};
        f_[4] = {"rev",        nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_AnyStdBlock"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t nn = 2, ns = 0, fs = 0, hq = 1, rv = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t const v = *static_cast<int32_t const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "n_near")) nn = v;
                else if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
                else if (!std::strcmp(fc->fields[i].name, "far_shift")) fs = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) hq = v;
                else if (!std::strcmp(fc->fields[i].name, "rev")) rv = v;
            }
        }
        return new (std::nothrow) StdBlockPlugin(nn, ns, fs, hq, rv);
    }
};

// =========================================================================================
// PLUGIN 2: FR_AnyLnQkvg (5 inputs -> 1 FP16 output, used on the 9 IET blocks)
// =========================================================================================

class LnQkvgPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) LnQkvgPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyLnQkvg"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 5) return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 5 || no != 1) return 1;
        out[0] = in[0];
        out[0].d[3] = b.constant(448);
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 5 || no != 1 || p < 0 || p >= 6 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 3 || p == 5) return dt == DataType::kHALF;
        return dt == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 5 && no == 1) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        init_block_smem_attrs();
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int constexpr sm1 = (128 * 136 + 128 * 72) * 2;
        int const M = static_cast<int>(inDesc[0].dims.d[1]) * static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) {
            k1_ln_qkvg_band<__nv_bfloat16><<<(M + 127) / 128, 256, sm1, stream>>>(
                static_cast<__nv_bfloat16 const*>(in[0]), static_cast<float const*>(in[1]), static_cast<float const*>(in[2]),
                static_cast<__half const*>(in[3]), static_cast<float const*>(in[4]), static_cast<__half*>(out[0]), 0, M);
        } else {
            k1_ln_qkvg_band<__half><<<(M + 127) / 128, 256, sm1, stream>>>(
                static_cast<__half const*>(in[0]), static_cast<float const*>(in[1]), static_cast<float const*>(in[2]),
                static_cast<__half const*>(in[3]), static_cast<float const*>(in[4]), static_cast<__half*>(out[0]), 0, M);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class LnQkvgCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyLnQkvg"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) LnQkvgPlugin();
    }
};

// =========================================================================================
// PLUGIN 3: FR_AnyIetPostFFN (17 inputs -> 1 output, fuses W8 + IET-unpack + Proj + FFN)
// =========================================================================================

class IetPostFFNPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_near_{2}, near_shift_{0};
    PluginField f_[2];
    PluginFieldCollection fc_{2, f_};
    int l2_bytes_{64 * 1024 * 1024};

    void init_f() noexcept {
        f_[0] = {"n_near",     &n_near_,     PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift", &near_shift_, PluginFieldType::kINT32, 1};
    }

    static int pick_strip(int H, int W, int l2) noexcept {
        size_t const row_b = static_cast<size_t>(W) * 384u * 2u;
        if (static_cast<size_t>(H) * row_b <= (static_cast<size_t>(l2) * 40u) / 100u) return H;
        int s = static_cast<int>(((static_cast<size_t>(l2) * 35u) / 100u) / row_b);
        s = std::max(32, ((s - 2) / 8) * 8);
        return (s >= H) ? H : s;
    }

    template <typename ActT>
    void run_typed(void const* const* in, void* const* out, void* workspace, int H, int W, cudaStream_t stream) noexcept {
        int constexpr sm3 = (64 * 136 + 128 * 72 + 64 * 72) * 2;
        int constexpr sm4 = (10 * 18 * 128 + 128 * 136) * 2;
        int const nsh = near_shift_ ? 4 : 0;
        int const nh_n = (H + nsh + 7) >> 3, nw_n = (W + nsh + 7) >> 3;

        size_t const ws_o_bytes = align256(static_cast<size_t>(H) * W * 128u * sizeof(__half));
        auto* ws_raw = static_cast<char*>(workspace);
        auto* ws_o   = reinterpret_cast<__half*>(ws_raw);
        auto* ws_ffn = ws_raw + ws_o_bytes;

        auto const* X      = static_cast<ActT const*>(in[0]);
        auto const* qkvg   = static_cast<__half const*>(in[1]);
        auto const* pq_n   = static_cast<__half const*>(in[2]);
        auto const* pk_n   = static_cast<__half const*>(in[3]);
        auto const* o_far  = static_cast<__half const*>(in[4]);
        auto const* W_proj = static_cast<__half const*>(in[5]);
        auto const* B_proj = static_cast<float const*>(in[6]);
        auto const* ln2_w  = static_cast<float const*>(in[7]);
        auto const* ln2_b  = static_cast<float const*>(in[8]);
        auto const* W_fc1  = static_cast<__half const*>(in[9]);
        auto const* B_fc1  = static_cast<float const*>(in[10]);
        auto const* lng_w  = static_cast<float const*>(in[11]);
        auto const* lng_b  = static_cast<float const*>(in[12]);
        auto const* dw_w   = static_cast<float const*>(in[13]);
        auto const* dw_b   = static_cast<float const*>(in[14]);
        auto const* W_fc2  = static_cast<__half const*>(in[15]);
        auto const* B_fc2  = static_cast<float const*>(in[16]);
        auto* Y            = static_cast<ActT*>(out[0]);

        launch_near_disp(n_near_, nsh, qkvg, pq_n, pk_n, ws_o, H, W, 0, nh_n * nw_n, 0, -1, stream);

        int const sh = pick_strip(H, W, l2_bytes_);
        for (int ffn_r0 = 0; ffn_r0 < H; ffn_r0 += sh) {
            int const ffn_r1  = std::min(H, ffn_r0 + sh);
            int const proj_r0 = std::max(0, ffn_r0 - 1);
            int const proj_r1 = std::min(H, ffn_r1 + 1);
            int const M_proj  = (proj_r1 - proj_r0) * W;
            int const M_ffn   = (ffn_r1 - ffn_r0) * W;
            size_t const off_a  = align256(static_cast<size_t>(M_ffn) * 128u * sizeof(ActT));
            size_t const off_gn = off_a + align256(static_cast<size_t>(M_ffn) * 128u * sizeof(__half));
            auto* z_in  = reinterpret_cast<ActT*>(ws_ffn);
            auto* a_in  = reinterpret_cast<__half*>(ws_ffn + off_a);
            auto* gn_pr = reinterpret_cast<__half*>(ws_ffn + off_gn);

            k3_proj_ln2_fc1_ring<ActT, true><<<(M_proj + 63) / 64, 256, sm3, stream>>>(
                ws_o, o_far, qkvg, X, W_proj, B_proj, ln2_w, ln2_b, W_fc1, B_fc1, lng_w, lng_b,
                z_in, a_in, gn_pr, H, W, proj_r0, M_proj, (ffn_r0 - proj_r0) * W, M_ffn, -1, n_near_);

            k4_spatial_dw_fc2_res_band<ActT><<<dim3((W + 15) / 16, ((ffn_r1 - ffn_r0) + 7) / 8), 256, sm4, stream>>>(
                a_in, gn_pr, z_in, dw_w, dw_b, W_fc2, B_fc2, Y, H, W, ffn_r0, ffn_r1, proj_r0);
        }
    }

public:
    IetPostFFNPlugin(int32_t nn = 2, int32_t ns = 0) : n_near_(nn), near_shift_(ns) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) IetPostFFNPlugin(n_near_, near_shift_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyIetPostFFN"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 17) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 17 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 17 || no != 1 || p < 0 || p >= 18 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 17) return dt == io[0].desc.type;
        bool const is_f16 = (p == 1 || p == 2 || p == 3 || p == 4 || p == 5 || p == 9 || p == 15);
        return dt == (is_f16 ? DataType::kHALF : DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 17 && no == 1) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const mt = static_cast<size_t>(maxH) * maxW;
        return align256(mt * 128u * 2u) + 3u * align256(mt * 128u * 2u);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        init_block_smem_attrs();
        l2_bytes_ = query_l2_bytes();
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]), W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) run_typed<__nv_bfloat16>(in, out, workspace, H, W, stream);
        else                                   run_typed<__half>(in, out, workspace, H, W, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class IetPostFFNCreator final : public IPluginCreatorV3One {
    PluginField f_[2];
    PluginFieldCollection fc_{2, f_};
public:
    IetPostFFNCreator() {
        f_[0] = {"n_near",     nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_AnyIetPostFFN"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t nn = 2, ns = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t const v = *static_cast<int32_t const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "n_near")) nn = v;
                else if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
            }
        }
        return new (std::nothrow) IetPostFFNPlugin(nn, ns);
    }
};

// =========================================================================================
// PLUGIN 4: FR_AnyStandaloneFFN (11 inputs -> 1 output, fuses X + FFN(LN(X)))
// =========================================================================================

class StandaloneFFNPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
    int l2_bytes_{64 * 1024 * 1024};

    template <typename ActT>
    void run_typed(void const* const* in, void* const* out, void* workspace, int H, int W, cudaStream_t stream) noexcept {
        int constexpr sm3 = (64 * 136 + 128 * 72 + 64 * 72) * 2;
        int constexpr sm4 = (10 * 18 * 128 + 128 * 136) * 2;
        auto const* X     = static_cast<ActT const*>(in[0]);
        auto const* ln_w  = static_cast<float const*>(in[1]);
        auto const* ln_b  = static_cast<float const*>(in[2]);
        auto const* W_fc1 = static_cast<__half const*>(in[3]);
        auto const* B_fc1 = static_cast<float const*>(in[4]);
        auto const* lng_w = static_cast<float const*>(in[5]);
        auto const* lng_b = static_cast<float const*>(in[6]);
        auto const* dw_w  = static_cast<float const*>(in[7]);
        auto const* dw_b  = static_cast<float const*>(in[8]);
        auto const* W_fc2 = static_cast<__half const*>(in[9]);
        auto const* B_fc2 = static_cast<float const*>(in[10]);
        auto* Y           = static_cast<ActT*>(out[0]);

        auto* ws_raw = static_cast<char*>(workspace);
        size_t const row_b = static_cast<size_t>(W) * 256u * 2u;
        int sh = static_cast<int>(((static_cast<size_t>(l2_bytes_) * 45u) / 100u) / row_b);
        sh = std::max(32, ((sh - 2) / 8) * 8);
        if (sh >= H) sh = H;

        for (int ffn_r0 = 0; ffn_r0 < H; ffn_r0 += sh) {
            int const ffn_r1  = std::min(H, ffn_r0 + sh);
            int const proj_r0 = std::max(0, ffn_r0 - 1);
            int const proj_r1 = std::min(H, ffn_r1 + 1);
            int const M_proj  = (proj_r1 - proj_r0) * W;
            int const M_ffn   = (ffn_r1 - ffn_r0) * W;
            size_t const off_gn = align256(static_cast<size_t>(M_ffn) * 128u * sizeof(__half));
            auto* a_in  = reinterpret_cast<__half*>(ws_raw);
            auto* gn_pr = reinterpret_cast<__half*>(ws_raw + off_gn);

            k_standalone_ln_fc1_band<ActT><<<(M_proj + 63) / 64, 256, sm3, stream>>>(
                X, ln_w, ln_b, W_fc1, B_fc1, lng_w, lng_b, a_in, gn_pr,
                proj_r0 * W, M_proj, (ffn_r0 - proj_r0) * W, M_ffn);

            k4_spatial_dw_fc2_res_band<ActT><<<dim3((W + 15) / 16, ((ffn_r1 - ffn_r0) + 7) / 8), 256, sm4, stream>>>(
                a_in, gn_pr, X + static_cast<size_t>(ffn_r0) * W * 128u,
                dw_w, dw_b, W_fc2, B_fc2, Y, H, W, ffn_r0, ffn_r1, proj_r0);
        }
    }

public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) StandaloneFFNPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyStandaloneFFN"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 11) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 11 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 11 || no != 1 || p < 0 || p >= 12 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 11) return dt == io[0].desc.type;
        return dt == ((p == 3 || p == 9) ? DataType::kHALF : DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 11 && no == 1) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const mt = static_cast<size_t>(maxH) * maxW;
        return 2u * align256(mt * 128u * 2u);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        init_block_smem_attrs();
        l2_bytes_ = query_l2_bytes();
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]), W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) run_typed<__nv_bfloat16>(in, out, workspace, H, W, stream);
        else                                   run_typed<__half>(in, out, workspace, H, W, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class StandaloneFFNCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyStandaloneFFN"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) StandaloneFFNPlugin();
    }
};

// =========================================================================================
// PLUGIN 5: FR_AnyRegionalATD (6 inputs -> 1 output, BF16 & FP16 Overflow-Proof TensorCore)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(512, 1)
void atd_pool_tile_kernel(
    ActT const* __restrict__ x_in,
    ActT const* __restrict__ dk_hat,
    float const* __restrict__ s_pool_ptr,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int H, int W, int th, int tw)
{
    int const pb = th * 32 - H, pr = tw * 32 - W;
    int const tile = blockIdx.x, shalf = blockIdx.y;
    int const slot_base = shalf * 32;
    int const ty = tile / tw, tx = tile - ty * tw;
    int const org_y = ty * 32, org_x = tx * 32;

    constexpr int P = 2, NJ = 4 / P;
    int const t = threadIdx.x & 255, q = threadIdx.x >> 8;
    int const tid = threadIdx.x, warp = t >> 5, lane = tid & 31;
    int const g = lane >> 2, t4 = lane & 3;
    int const w_s = warp >> 2, w_c = warp & 3;
    float const s_pool = __ldg(s_pool_ptr);

    __shared__ __align__(16) ActT sm_dk[32][128];
    extern __shared__ __align__(16) uint8_t atd_raw[];
    auto sm_x = reinterpret_cast<ActT (*)[32][128]>(atd_raw);
    __shared__ __align__(16) ActT sm_wT[P][32][32];
    __shared__ float sm_invn[P][32];
    __shared__ float2 parts[P][256];

    #pragma unroll
    for (int i = tid; i < 32 * 16; i += 256 * P) {
        int const r = i >> 4, c8 = i & 15;
        uint4 v = __ldg(reinterpret_cast<uint4 const*>(dk_hat + (slot_base + r) * 128 + c8 * 8));
        *reinterpret_cast<uint4*>(&sm_dk[r][swz128(r, c8) * 8]) = v;
    }
    __syncthreads();

    float acc[NJ][4] = {};
    float den_r0 = 0.f, den_r1 = 0.f;

    #pragma unroll 1
    for (int base = 0; base < 32; base += P) {
        int const panel = base + q;
        int const tok_base = panel * 32;
        int const tr = t >> 3, tc = t & 7;
        int const ry = org_y + ((tok_base + tr) >> 5), rx = org_x + ((tok_base + tr) & 31);
        int const py = fr_mirror_idx_pad(ry, H, 0, pb), px = fr_mirror_idx_pad(rx, W, 0, pr);
        ActT const* xp = x_in + (static_cast<size_t>(py) * W + px) * 128;
        float sq = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int const c8 = tc * 2 + p;
            uint4 v = __ldg(reinterpret_cast<uint4 const*>(xp + c8 * 8));
            *reinterpret_cast<uint4*>(&sm_x[q][tr][swz128(tr, c8) * 8]) = v;
            unsigned const* vp = reinterpret_cast<unsigned const*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = u32_to_f2<ActT>(vp[k]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        if (tc == 0) sm_invn[q][tr] = 1.0f / fmaxf(sqrtf(sq), 1e-6f);
        __syncthreads();

        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        int const s_off = w_s * 16, t_off = w_c * 8;
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            unsigned a0, a1, a2, a3, b0, b1, b2, b3;
            int const ar = s_off + (lane & 15), ac8 = swz128(ar, k16 * 2 + (lane >> 4));
            ldmatrix_x4(a0, a1, a2, a3, &sm_dk[ar][ac8 * 8]);
            int const br = (t_off & ~15) + (lane & 15), bc8 = swz128(br, k16 * 2 + (lane >> 4));
            ldmatrix_x4(b0, b1, b2, b3, &sm_x[q][br][bc8 * 8]);
            if ((t_off & 8) == 0)
                mma_m16n8k16_act_f32<ActT>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b2, c0, c1, c2, c3);
            else
                mma_m16n8k16_act_f32<ActT>(c0, c1, c2, c3, a0, a1, a2, a3, b1, b3, c0, c1, c2, c3);
        }
        float const in0 = sm_invn[q][t_off + 2 * t4 + 0];
        float const in1 = sm_invn[q][t_off + 2 * t4 + 1];
        float const w00 = __expf(s_pool * (c0 * in0 - 1.0f));
        float const w01 = __expf(s_pool * (c1 * in1 - 1.0f));
        float const w10 = __expf(s_pool * (c2 * in0 - 1.0f));
        float const w11 = __expf(s_pool * (c3 * in1 - 1.0f));
        parts[q][t] = make_float2(w00 + w01, w10 + w11);

        int const r_w0 = s_off + g, r_w1 = s_off + g + 8, lc_w = t_off + 2 * t4;
        *reinterpret_cast<unsigned*>(&sm_wT[q][r_w0][lc_w ^ (((r_w0 >> 1) & 3) << 3)]) = f2_to_u32<ActT>(w00, w01);
        *reinterpret_cast<unsigned*>(&sm_wT[q][r_w1][lc_w ^ (((r_w1 >> 1) & 3) << 3)]) = f2_to_u32<ActT>(w10, w11);
        __syncthreads();

        #pragma unroll
        for (int panelId = 0; panelId < P; ++panelId) {
            if (q == 0) { float2 v = parts[panelId][t]; den_r0 += v.x; den_r1 += v.y; }
            unsigned a[2][4];
            #pragma unroll
            for (int k = 0; k < 2; k++) {
                int row = s_off + (lane & 15), col = (k * 16 + ((lane >> 4) << 3)) ^ (((row >> 1) & 3) << 3);
                ldmatrix_x4(a[k][0], a[k][1], a[k][2], a[k][3], &sm_wT[panelId][row][col]);
            }
            #pragma unroll
            for (int n = 0; n < NJ; n++) {
                unsigned v0, v1, v2, v3;
                int vc8 = swz128(lane, w_c * 4 + q * NJ + n);
                ldmatrix_x4_trans(v0, v1, v2, v3, &sm_x[panelId][lane][vc8 * 8]);
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    auto& r = acc[n];
                    mma_m16n8k16_act_f32<ActT>(r[0], r[1], r[2], r[3], a[k][0], a[k][1], a[k][2], a[k][3], k ? v2 : v0, k ? v3 : v1, r[0], r[1], r[2], r[3]);
                }
            }
        }
        __syncthreads();
    }

    int const s_off = w_s * 16, c_off = w_c * 32;
    #pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
        size_t const b0 = (static_cast<size_t>(tile) * 64 + (slot_base + s_off + g)) * 128 + c_off + (nj + q * NJ) * 8 + 2 * t4;
        size_t const b1 = b0 + 8 * 128;
        num_out[b0 + 0] = acc[nj][0]; num_out[b0 + 1] = acc[nj][1];
        num_out[b1 + 0] = acc[nj][2]; num_out[b1 + 1] = acc[nj][3];
    }

    den_r0 += __shfl_xor_sync(0xffffffffu, den_r0, 1); den_r0 += __shfl_xor_sync(0xffffffffu, den_r0, 2);
    den_r1 += __shfl_xor_sync(0xffffffffu, den_r1, 1); den_r1 += __shfl_xor_sync(0xffffffffu, den_r1, 2);
    __shared__ float sm_den_w[4][32];
    if (q == 0 && t4 == 0) {
        sm_den_w[w_c][s_off + g]     = den_r0;
        sm_den_w[w_c][s_off + g + 8] = den_r1;
    }
    __syncthreads();
    if (tid < 32) {
        float dtot = sm_den_w[0][tid] + sm_den_w[1][tid] + sm_den_w[2][tid] + sm_den_w[3][tid];
        den_out[static_cast<size_t>(tile) * 64 + slot_base + tid] = dtot;
    }
}

template <typename ActT>
__global__ __launch_bounds__(128, 4)
void atd_merge3x3_kernel(
    float const* __restrict__ num_in,
    float const* __restrict__ den_in,
    float const* __restrict__ dv_in,
    ActT* __restrict__ vtab_out,
    int th, int tw)
{
    int const tile = blockIdx.x, slot = blockIdx.y, ch = threadIdx.x;
    int const ty = tile / tw, tx = tile - ty * tw;
    float nsum = 0.f, dsum = 0.f;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int const ny = ty + dy;
        if (ny < 0 || ny >= th) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            int const nx = tx + dx;
            if (nx < 0 || nx >= tw) continue;
            int const nt = ny * tw + nx;
            nsum += __ldg(num_in + (static_cast<size_t>(nt) * 64 + slot) * 128 + ch);
            dsum += __ldg(den_in + static_cast<size_t>(nt) * 64 + slot);
        }
    }
    float val = nsum / fmaxf(dsum, 1e-6f) + __ldg(dv_in + slot * 128 + ch);
    vtab_out[(static_cast<size_t>(tile) * 64 + slot) * 128 + ch] = f32_to_act<ActT>(val);
}

template <typename ActT>
__global__ __launch_bounds__(128, 2)
void atd_broadcast_kernel(
    ActT const* __restrict__ x_in,
    ActT const* __restrict__ dk_hat,
    ActT const* __restrict__ vtab_in,
    float const* __restrict__ gate_in,
    float const* __restrict__ s_read_ptr,
    ActT* __restrict__ y_out,
    int H, int W, int th, int tw)
{
    int const pb = th * 32 - H, pr = tw * 32 - W;
    int const bid = blockIdx.x, tile = bid >> 4, slab = bid & 15;
    int const ty = tile / tw, tx = tile - ty * tw;
    int const org_y = ty * 32 + slab * 2, org_x = tx * 32;

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const g = lane >> 2, t4 = lane & 3;
    float const s_read = __ldg(s_read_ptr);

    __shared__ __align__(16) ActT sm_x[64][128];
    __shared__ __align__(16) ActT sm_tab[64][128];
    __shared__ float sm_invn[64];
    __shared__ float sm_gate[128];

    sm_gate[tid] = __ldg(gate_in + tid);
    {
        int const tr = tid >> 1, th_lane = tid & 1;
        int const ry = org_y + (tr >> 5), rx = org_x + (tr & 31);
        int const py = fr_mirror_idx_pad(ry, H, 0, pb), px = fr_mirror_idx_pad(rx, W, 0, pr);
        ActT const* xp = x_in + (static_cast<size_t>(py) * W + px) * 128;
        float sq = 0.f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int const c8 = th_lane * 8 + p;
            uint4 v = __ldg(reinterpret_cast<uint4 const*>(xp + c8 * 8));
            *reinterpret_cast<uint4*>(&sm_x[tr][swz128(tr, c8) * 8]) = v;
            unsigned const* vp = reinterpret_cast<unsigned const*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = u32_to_f2<ActT>(vp[k]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        if (th_lane == 0) sm_invn[tr] = 1.0f / fmaxf(sqrtf(sq), 1e-6f);
    }

    #pragma unroll
    for (int i = tid; i < 64 * 16; i += 128) {
        int const r = i >> 4, c8 = i & 15;
        uint4 v = __ldg(reinterpret_cast<uint4 const*>(dk_hat + r * 128 + c8 * 8));
        *reinterpret_cast<uint4*>(&sm_tab[r][swz128(r, c8) * 8]) = v;
    }
    __syncthreads();

    int const tok0 = warp * 16;
    float const sc0 = s_read * sm_invn[tok0 + g];
    float const sc1 = s_read * sm_invn[tok0 + g + 8];
    float l0[16], l1[16];
    float m0 = -1e30f, m1 = -1e30f;

    #pragma unroll
    for (int m16 = 0; m16 < 4; ++m16) {
        float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
        float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            unsigned a0, a1, a2, a3, b0, b1, b2, b3;
            int const ar = tok0 + (lane & 15), br = m16 * 16 + (lane & 15);
            ldmatrix_x4(a0, a1, a2, a3, &sm_x[ar][swz128(ar, k16 * 2 + (lane >> 4)) * 8]);
            ldmatrix_x4(b0, b1, b2, b3, &sm_tab[br][swz128(br, k16 * 2 + (lane >> 4)) * 8]);
            mma_m16n8k16_act_f32<ActT>(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b2, d0a, d1a, d2a, d3a);
            mma_m16n8k16_act_f32<ActT>(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b1, b3, d0b, d1b, d2b, d3b);
        }
        d0a *= sc0; d1a *= sc0; d0b *= sc0; d1b *= sc0;
        d2a *= sc1; d3a *= sc1; d2b *= sc1; d3b *= sc1;
        l0[m16 * 4 + 0] = d0a; l0[m16 * 4 + 1] = d1a; l0[m16 * 4 + 2] = d0b; l0[m16 * 4 + 3] = d1b;
        l1[m16 * 4 + 0] = d2a; l1[m16 * 4 + 1] = d3a; l1[m16 * 4 + 2] = d2b; l1[m16 * 4 + 3] = d3b;
        m0 = fmaxf(m0, fmaxf(fmaxf(d0a, d1a), fmaxf(d0b, d1b)));
        m1 = fmaxf(m1, fmaxf(fmaxf(d2a, d3a), fmaxf(d2b, d3b)));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    float sum0 = 0.f, sum1 = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        l0[i] = __expf(l0[i] - m0); l1[i] = __expf(l1[i] - m1);
        sum0 += l0[i]; sum1 += l1[i];
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    float const inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;

    unsigned r_reg[4][4];
    #pragma unroll
    for (int m16 = 0; m16 < 4; ++m16) {
        r_reg[m16][0] = f2_to_u32<ActT>(l0[m16 * 4 + 0] * inv0, l0[m16 * 4 + 1] * inv0);
        r_reg[m16][1] = f2_to_u32<ActT>(l1[m16 * 4 + 0] * inv1, l1[m16 * 4 + 1] * inv1);
        r_reg[m16][2] = f2_to_u32<ActT>(l0[m16 * 4 + 2] * inv0, l0[m16 * 4 + 3] * inv0);
        r_reg[m16][3] = f2_to_u32<ActT>(l1[m16 * 4 + 2] * inv1, l1[m16 * 4 + 3] * inv1);
    }

    __syncthreads();
    ActT const* vt_base = vtab_in + static_cast<size_t>(tile) * 64 * 128;
    #pragma unroll
    for (int i = tid; i < 64 * 16; i += 128) {
        int const r = i >> 4, c8 = i & 15;
        uint4 v = __ldg(reinterpret_cast<uint4 const*>(vt_base + r * 128 + c8 * 8));
        *reinterpret_cast<uint4*>(&sm_tab[r][swz128(r, c8) * 8]) = v;
    }
    __syncthreads();

    int const tr0 = tok0 + g, tr1 = tr0 + 8;
    #pragma unroll
    for (int cj = 0; cj < 8; ++cj) {
        float o0a = 0.f, o1a = 0.f, o2a = 0.f, o3a = 0.f;
        float o0b = 0.f, o1b = 0.f, o2b = 0.f, o3b = 0.f;
        #pragma unroll
        for (int m16 = 0; m16 < 4; ++m16) {
            unsigned v0, v1, v2, v3;
            int const vr = m16 * 16 + (lane & 15), vc8 = swz128(vr, cj * 2 + (lane >> 4));
            ldmatrix_x4_trans(v0, v1, v2, v3, &sm_tab[vr][vc8 * 8]);
            mma_m16n8k16_act_f32<ActT>(o0a, o1a, o2a, o3a, r_reg[m16][0], r_reg[m16][1], r_reg[m16][2], r_reg[m16][3], v0, v1, o0a, o1a, o2a, o3a);
            mma_m16n8k16_act_f32<ActT>(o0b, o1b, o2b, o3b, r_reg[m16][0], r_reg[m16][1], r_reg[m16][2], r_reg[m16][3], v2, v3, o0b, o1b, o2b, o3b);
        }
        int const c_a = cj * 16 + 2 * t4, c_b = c_a + 8;
        int const s0a = swz128(tr0, cj * 2 + 0) * 8 + 2 * t4;
        int const s1a = swz128(tr1, cj * 2 + 0) * 8 + 2 * t4;
        int const s0b = swz128(tr0, cj * 2 + 1) * 8 + 2 * t4;
        int const s1b = swz128(tr1, cj * 2 + 1) * 8 + 2 * t4;
        float2 const fx0a = u32_to_f2<ActT>(*reinterpret_cast<unsigned const*>(&sm_x[tr0][s0a]));
        float2 const fx1a = u32_to_f2<ActT>(*reinterpret_cast<unsigned const*>(&sm_x[tr1][s1a]));
        float2 const fx0b = u32_to_f2<ActT>(*reinterpret_cast<unsigned const*>(&sm_x[tr0][s0b]));
        float2 const fx1b = u32_to_f2<ActT>(*reinterpret_cast<unsigned const*>(&sm_x[tr1][s1b]));
        float const ga0 = sm_gate[c_a + 0], ga1 = sm_gate[c_a + 1];
        float const gb0 = sm_gate[c_b + 0], gb1 = sm_gate[c_b + 1];
        *reinterpret_cast<unsigned*>(&sm_x[tr0][s0a]) = f2_to_u32<ActT>(fmaf(ga0, o0a, fx0a.x), fmaf(ga1, o1a, fx0a.y));
        *reinterpret_cast<unsigned*>(&sm_x[tr0][s0b]) = f2_to_u32<ActT>(fmaf(gb0, o0b, fx0b.x), fmaf(gb1, o1b, fx0b.y));
        *reinterpret_cast<unsigned*>(&sm_x[tr1][s1a]) = f2_to_u32<ActT>(fmaf(ga0, o2a, fx1a.x), fmaf(ga1, o3a, fx1a.y));
        *reinterpret_cast<unsigned*>(&sm_x[tr1][s1b]) = f2_to_u32<ActT>(fmaf(gb0, o2b, fx1b.x), fmaf(gb1, o3b, fx1b.y));
    }
    __syncwarp();
    {
        int const lane16 = lane & 15, hw = lane >> 4;
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            int const tr = tok0 + it * 2 + hw;
            int const oy = org_y + (tr >> 5), ox = org_x + (tr & 31);
            if (oy >= H || ox >= W) continue;
            uint4 const q = *reinterpret_cast<uint4 const*>(&sm_x[tr][swz128(tr, lane16) * 8]);
            *reinterpret_cast<uint4*>(y_out + (static_cast<size_t>(oy) * W + ox) * 128 + lane16 * 8) = q;
        }
    }
}

class RegionalATDPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};

    template <typename ActT>
    void run_typed(void const* const* in, void* const* out, void* workspace, int H, int W, cudaStream_t stream) noexcept {
        int const th = (H + 31) / 32, tw = (W + 31) / 32, nt = th * tw;
        auto* ws_bytes = static_cast<uint8_t*>(workspace);
        size_t const num_bytes = align256(static_cast<size_t>(nt) * 64 * 128 * sizeof(float));
        size_t const den_bytes = align256(static_cast<size_t>(nt) * 64 * sizeof(float));
        float* num_buf = reinterpret_cast<float*>(ws_bytes);
        float* den_buf = reinterpret_cast<float*>(ws_bytes + num_bytes);
        ActT*  vtab    = reinterpret_cast<ActT*>(ws_bytes + num_bytes + den_bytes);

        atd_pool_tile_kernel<ActT><<<dim3(nt, 2, 1), 512, 16384, stream>>>(
            static_cast<ActT const*>(in[0]), static_cast<ActT const*>(in[1]), static_cast<float const*>(in[4]),
            num_buf, den_buf, H, W, th, tw);
        atd_merge3x3_kernel<ActT><<<dim3(nt, 64, 1), 128, 0, stream>>>(
            num_buf, den_buf, static_cast<float const*>(in[2]), vtab, th, tw);
        atd_broadcast_kernel<ActT><<<dim3(nt * 16, 1, 1), 128, 0, stream>>>(
            static_cast<ActT const*>(in[0]), static_cast<ActT const*>(in[1]), vtab,
            static_cast<float const*>(in[3]), static_cast<float const*>(in[5]),
            static_cast<ActT*>(out[0]), H, W, th, tw);
    }

public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) RegionalATDPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyRegionalATD"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 6) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 6 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 6 || no != 1 || p < 0 || p >= 7 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 1 || p == 6) return dt == io[0].desc.type;
        return dt == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 6 && no == 1) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const nt = static_cast<size_t>((maxH + 31) / 32) * static_cast<size_t>((maxW + 31) / 32);
        return align256(nt * 64 * 128 * 4u) + align256(nt * 64 * 4u) + align256(nt * 64 * 128 * 2u);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]), W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) run_typed<__nv_bfloat16>(in, out, workspace, H, W, stream);
        else                                   run_typed<__half>(in, out, workspace, H, W, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class RegionalATDCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyRegionalATD"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) RegionalATDPlugin();
    }
};

// =========================================================================================
// PLUGIN 6: FR_AnyHaar32 (6 inputs -> 1 output, fuses 22-layer Haar prep tower)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(128, 4)
void haar32_prep_kernel(
    ActT const* __restrict__ g_state,
    ActT const* __restrict__ t_act,
    ActT const* __restrict__ p_bar,
    ActT const* __restrict__ full,
    int32_t const* __restrict__ perm_idx,
    float const* __restrict__ perm_sgn,
    ActT* __restrict__ src_out,
    int ht, int wt)
{
    int const pix = blockIdx.x;
    int const ty = pix / wt, tx = pix - ty * wt;
    int const c = threadIdx.x; // 0..127
    int const warp = c >> 5, lane = c & 31;

    __shared__ float sm_red[4];
    __shared__ float sm_nh[128];

    // 1. LN_noaffine_fp32(g_state)
    float gv = act_to_f32<ActT>(g_state[static_cast<size_t>(pix) * 128 + c]);
    float gsum = gv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
    if (lane == 0) sm_red[warp] = gsum;
    __syncthreads();
    float const gmean = (sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.f / 128.f);
    float const gd = gv - gmean;
    float gsq = gd * gd;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gsq += __shfl_xor_sync(0xffffffffu, gsq, off);
    __syncthreads();
    if (lane == 0) sm_red[warp] = gsq;
    __syncthreads();
    float const ng = gd * rsqrtf((sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.f / 128.f) + 1e-5f);

    // 2. 2x2 Haar transform on [t_act[:16], p_bar[:8], full[:8]]
    int const hp = ht * 2, wp = wt * 2;
    size_t const plane_hw = static_cast<size_t>(hp) * wp;
    int const sub = c >> 5, ch32 = c & 31;
    ActT const* plane = (ch32 < 16) ? (t_act + ch32 * plane_hw)
                      : ((ch32 < 24) ? (p_bar + (ch32 - 16) * plane_hw)
                                     : (full  + (ch32 - 24) * plane_hw));
    size_t const r0 = static_cast<size_t>(2 * ty) * wp + 2 * tx;
    float const k00 = act_to_f32<ActT>(plane[r0]);
    float const k01 = act_to_f32<ActT>(plane[r0 + 1]);
    float const k10 = act_to_f32<ActT>(plane[r0 + wp]);
    float const k11 = act_to_f32<ActT>(plane[r0 + wp + 1]);
    float hv = 0.f;
    if (sub == 0)      hv = 0.5f * ((k00 + k01) + (k10 + k11));
    else if (sub == 1) hv = 0.5f * ((k00 - k01) + (k10 - k11));
    else if (sub == 2) hv = 0.5f * ((k00 + k01) - (k10 + k11));
    else               hv = 0.5f * ((k00 - k01) + (k11 - k10));
    hv = act_to_f32<ActT>(f32_to_act<ActT>(hv));

    float hsum = hv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xffffffffu, hsum, off);
    __syncthreads();
    if (lane == 0) sm_red[warp] = hsum;
    __syncthreads();
    float const hmean = (sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.f / 128.f);
    float const hd = hv - hmean;
    float hsq = hd * hd;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hsq += __shfl_xor_sync(0xffffffffu, hsq, off);
    __syncthreads();
    if (lane == 0) sm_red[warp] = hsq;
    __syncthreads();
    sm_nh[c] = hd * rsqrtf((sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.f / 128.f) + 1e-5f);
    __syncthreads();

    float const pi_nh = sm_nh[perm_idx[c]] * perm_sgn[c];
    float const src_f = 0.9354143466934853f * ng + 0.3535533905932738f * pi_nh;
    src_out[static_cast<size_t>(pix) * 128 + c] = f32_to_act<ActT>(src_f);
}

class Haar32Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Haar32Plugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyHaar32"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 6) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 6 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 6 || no != 1 || p < 0 || p >= 7 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 1 || p == 2 || p == 3 || p == 6) return dt == io[0].desc.type;
        if (p == 4) return dt == DataType::kINT32;
        return dt == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 6 && no == 1) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const ht = static_cast<int>(inDesc[0].dims.d[1]), wt = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) {
            haar32_prep_kernel<__nv_bfloat16><<<ht * wt, 128, 0, stream>>>(
                static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                static_cast<__nv_bfloat16 const*>(in[2]), static_cast<__nv_bfloat16 const*>(in[3]),
                static_cast<int32_t const*>(in[4]), static_cast<float const*>(in[5]),
                static_cast<__nv_bfloat16*>(out[0]), ht, wt);
        } else {
            haar32_prep_kernel<__half><<<ht * wt, 128, 0, stream>>>(
                static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                static_cast<__half const*>(in[2]), static_cast<__half const*>(in[3]),
                static_cast<int32_t const*>(in[4]), static_cast<float const*>(in[5]),
                static_cast<__half*>(out[0]), ht, wt);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class Haar32Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyHaar32"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) Haar32Plugin();
    }
};

// =========================================================================================
// PLUGIN 7: FR_AnyPlusFuse59 (6 inputs -> 1 or 2 outputs, Dynamic (H_in, W_in), BF16 & FP16)
// =========================================================================================

namespace plus59 {

constexpr int TW = 16, TH = 8, Threads = TW * TH;
constexpr int Pitch = TW + 2, Cells = Pitch * (TH + 2);
constexpr int Rows = 48, Padded = Rows * (Threads / 32);

struct Frag { float x, y, z, w; };

template <typename ActT>
__device__ __forceinline__ void mma_frag(uint4 a, unsigned b0, unsigned b1, Frag& v) {
    mma_m16n8k16_act_f32<ActT>(v.x, v.y, v.z, v.w, a.x, a.y, a.z, a.w, b0, b1, v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ float mul_ftz(float a, float b) {
    float z; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(a), "f"(b)); return z;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float z; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(a), "f"(b)); return z;
}
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
    float z; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(z) : "f"(a), "f"(b), "f"(c)); return z;
}
__device__ __forceinline__ float2 phases(float v0, float v1, float v2, float v3, float v4) {
    constexpr float W0 = -9.f / 256.f, W1 = 67.f / 256.f, W2 = 225.f / 256.f, W3 = -27.f / 256.f;
    float const first = mul_ftz(v0, -W0);
    float const center = mul_ftz(v2, W2);
    float even = fma_ftz(v1, W1, -first);
    float odd  = fma_ftz(v1, W3, center);
    even = add_ftz(even, center);
    odd  = fma_ftz(v3, W1, odd);
    return make_float2(fma_ftz(v3, W3, even), fma_ftz(v4, W0, odd));
}

struct Partial { float value[3][4][Padded][4]; };
struct Cubic { float lr[3][TH + 4][TW + 4]; float2 horiz[3][TH + 4][TW]; };
union Scratch { Partial partial; Cubic cubic; };

template <typename ActT, int Groups, int First>
__device__ __forceinline__ void accumulate(
    Frag (&acc)[3][6], uint2 const* __restrict__ src, int const (&pixel)[6],
    uint2 const* __restrict__ weights) {
    int const lane = threadIdx.x & 31;
    int const ch = lane & 3;
    #pragma unroll
    for (int k = 0; k < Groups; ++k) {
        uint2 a[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            if constexpr (First == 0) {
                a[i] = (ch < 3) ? src[pixel[i] * 3 + ch] : make_uint2(0, 0);
            } else {
                a[i] = src[pixel[i] * (4 * Groups) + k * 4 + ch];
            }
        }
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            uint2 b = weights[((First + k) * 6 + j) * 32 + lane];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                uint2 lo = a[2 * i], hi = a[2 * i + 1];
                mma_frag<ActT>(make_uint4(lo.x, hi.x, lo.y, hi.y), b.x, b.y, acc[i][j]);
            }
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void project(
    Partial& sm, int bx, int by, int H_in, int W_in, int W_pad,
    uint2 const* rgb, uint2 const* t, uint2 const* proj,
    uint2 const* up, uint2 const* weights)
{
    int const lane = threadIdx.x & 31;
    int const row = (threadIdx.x >> 5) * Rows + (lane >> 2);
    int const phase = lane & 3;
    int pixel[6];
    bool valid[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int const r = row + 8 * i;
        int const x = bx + r % Pitch - 1, y = by + r / Pitch - 1;
        valid[i] = (r < Cells) && (static_cast<unsigned>(x) < static_cast<unsigned>(W_in))
                               && (static_cast<unsigned>(y) < static_cast<unsigned>(H_in));
        pixel[i] = valid[i] ? (y * W_pad + x) : 0;
    }
    Frag acc[3][6]{};
    accumulate<ActT, 1, 0>(acc, rgb,  pixel, weights);
    accumulate<ActT, 2, 1>(acc, t,    pixel, weights);
    accumulate<ActT, 4, 3>(acc, proj, pixel, weights);
    accumulate<ActT, 8, 7>(acc, up,   pixel, weights);

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            Frag f = acc[i][j];
            int const s = row + 16 * i, mask = 2 * (j & 1);
            auto& dst = sm.value[j >> 1];
            dst[mask    ][s    ][phase] = valid[2 * i    ] ? f.x : 0.f;
            dst[mask + 1][s    ][phase] = valid[2 * i    ] ? f.y : 0.f;
            dst[mask    ][s + 8][phase] = valid[2 * i + 1] ? f.z : 0.f;
            dst[mask + 1][s + 8][phase] = valid[2 * i + 1] ? f.w : 0.f;
        }
    }
}

template <typename ActT, bool EMIT_BASE>
__global__ __launch_bounds__(Threads, 2)
void plus_fuse59_any(
    float const* __restrict__ input,
    uint2 const* __restrict__ rgb,
    uint2 const* __restrict__ t,
    uint2 const* __restrict__ proj,
    uint2 const* __restrict__ up,
    uint2 const* __restrict__ weights,
    float* __restrict__ output,
    float* __restrict__ base_out,
    int H_in, int W_in, int W_pad)
{
    __shared__ Scratch buf;
    __shared__ float corr[3][Threads][4];
    int const tid = threadIdx.x;
    int const bx = blockIdx.x * TW, by = blockIdx.y * TH;
    project<ActT>(buf.partial, bx, by, H_in, W_in, W_pad, rgb, t, proj, up, weights);
    __syncthreads();

    int const ph = tid & 3;
    int const dx = (ph & 1) ? 1 : -1;
    int const dy = (ph & 2) ? Pitch : -Pitch;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int const p = (tid >> 2) + i * (Threads / 4);
        int const r = (1 + p / TW) * Pitch + 1 + p % TW;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            auto& v = buf.partial.value[c];
            corr[c][p][ph] = (v[0][r][ph] + v[1][r + dx][ph]) + (v[2][r + dy][ph] + v[3][r + dy + dx][ph]);
        }
    }
    __syncthreads();

    Cubic& sm = buf.cubic;
    size_t const lr_plane = static_cast<size_t>(H_in) * W_in;
    #pragma unroll
    for (int i = tid; i < (TH + 4) * (TW + 4); i += Threads) {
        int const ly = i / (TW + 4), lx = i % (TW + 4);
        int const gy = min(H_in - 1, max(0, by + ly - 2));
        int const gx = min(W_in - 1, max(0, bx + lx - 2));
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            sm.lr[c][ly][lx] = input[c * lr_plane + static_cast<size_t>(gy) * W_in + gx];
    }
    __syncthreads();

    #pragma unroll
    for (int i = tid; i < (TH + 4) * TW; i += Threads) {
        int const ly = i / TW, lx = i % TW;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float const* v = &sm.lr[c][ly][lx];
            sm.horiz[c][ly][lx] = phases(v[0], v[1], v[2], v[3], v[4]);
        }
    }
    __syncthreads();

    int const tx = tid % TW, ty = tid / TW, gx = bx + tx, gy = by + ty;
    if (gx >= W_in || gy >= H_in) return;

    int const HR_H = 2 * H_in, HR_W = 2 * W_in;
    size_t const hr_plane = static_cast<size_t>(HR_H) * HR_W;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        uint2 residual = rgb[(static_cast<size_t>(gy) * W_pad + gx) * 3 + c];
        float2 r0 = u32_to_f2<ActT>(residual.x);
        float2 r1 = u32_to_f2<ActT>(residual.y);
        auto& d = corr[c][tid];
        float2 v0 = sm.horiz[c][ty    ][tx], v1 = sm.horiz[c][ty + 1][tx];
        float2 v2 = sm.horiz[c][ty + 2][tx], v3 = sm.horiz[c][ty + 3][tx];
        float2 v4 = sm.horiz[c][ty + 4][tx];
        float2 l = phases(v0.x, v1.x, v2.x, v3.x, v4.x);
        float2 r = phases(v0.y, v1.y, v2.y, v3.y, v4.y);

        size_t const dst_off = c * hr_plane + static_cast<size_t>(2 * gy) * HR_W + 2 * gx;
        float* dst = output + dst_off;
        *reinterpret_cast<float2*>(dst)        = make_float2(__fadd_rn(__fadd_rn(r0.x, d[0]), l.x),
                                                             __fadd_rn(__fadd_rn(r0.y, d[1]), r.x));
        *reinterpret_cast<float2*>(dst + HR_W) = make_float2(__fadd_rn(__fadd_rn(r1.x, d[2]), l.y),
                                                             __fadd_rn(__fadd_rn(r1.y, d[3]), r.y));
        if constexpr (EMIT_BASE) {
            float* bdst = base_out + dst_off;
            *reinterpret_cast<float2*>(bdst)        = make_float2(l.x, r.x);
            *reinterpret_cast<float2*>(bdst + HR_W) = make_float2(l.y, r.y);
        }
    }
}

}  // namespace plus59

class PlusFuse59Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t emit_base_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};

    void init_f() noexcept {
        f_[0] = {"emit_base", &emit_base_, PluginFieldType::kINT32, 1};
    }
    int nb_out() const noexcept { return emit_base_ ? 2 : 1; }

public:
    explicit PlusFuse59Plugin(int32_t eb = 0) : emit_base_(eb) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) PlusFuse59Plugin(emit_base_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyPlusFuse59"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return nb_out(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != nb_out() || ni != 6) return 1;
        out[0] = DataType::kFLOAT;
        if (no == 2) out[1] = DataType::kFLOAT;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 6 || no != nb_out()) return 1;
        out[0].nbDims = 4;
        out[0].d[0] = in[0].d[0];
        out[0].d[1] = b.constant(3);
        out[0].d[2] = b.operation(DimensionOperation::kPROD, *in[0].d[2], *b.constant(2));
        out[0].d[3] = b.operation(DimensionOperation::kPROD, *in[0].d[3], *b.constant(2));
        if (no == 2) out[1] = out[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 6 || no != nb_out() || p < 0 || p >= 6 + no || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0 || p >= 6) return dt == DataType::kFLOAT;
        if (p == 1) return dt == DataType::kBF16 || dt == DataType::kHALF;
        return dt == io[1].desc.type;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 6 && no == nb_out()) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H_in  = static_cast<int>(inDesc[0].dims.d[2]);
        int const W_in  = static_cast<int>(inDesc[0].dims.d[3]);
        int const W_pad = static_cast<int>(inDesc[1].dims.d[2]);
        dim3 const grid((W_in + plus59::TW - 1) / plus59::TW, (H_in + plus59::TH - 1) / plus59::TH);
        float* base_ptr = emit_base_ ? static_cast<float*>(out[1]) : nullptr;
        if (inDesc[1].type == DataType::kBF16) {
            if (emit_base_) {
                plus59::plus_fuse59_any<__nv_bfloat16, true><<<grid, plus59::Threads, 0, stream>>>(
                    static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]), static_cast<uint2 const*>(in[2]),
                    static_cast<uint2 const*>(in[3]), static_cast<uint2 const*>(in[4]), static_cast<uint2 const*>(in[5]),
                    static_cast<float*>(out[0]), base_ptr, H_in, W_in, W_pad);
            } else {
                plus59::plus_fuse59_any<__nv_bfloat16, false><<<grid, plus59::Threads, 0, stream>>>(
                    static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]), static_cast<uint2 const*>(in[2]),
                    static_cast<uint2 const*>(in[3]), static_cast<uint2 const*>(in[4]), static_cast<uint2 const*>(in[5]),
                    static_cast<float*>(out[0]), nullptr, H_in, W_in, W_pad);
            }
        } else {
            if (emit_base_) {
                plus59::plus_fuse59_any<__half, true><<<grid, plus59::Threads, 0, stream>>>(
                    static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]), static_cast<uint2 const*>(in[2]),
                    static_cast<uint2 const*>(in[3]), static_cast<uint2 const*>(in[4]), static_cast<uint2 const*>(in[5]),
                    static_cast<float*>(out[0]), base_ptr, H_in, W_in, W_pad);
            } else {
                plus59::plus_fuse59_any<__half, false><<<grid, plus59::Threads, 0, stream>>>(
                    static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]), static_cast<uint2 const*>(in[2]),
                    static_cast<uint2 const*>(in[3]), static_cast<uint2 const*>(in[4]), static_cast<uint2 const*>(in[5]),
                    static_cast<float*>(out[0]), nullptr, H_in, W_in, W_pad);
            }
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class PlusFuse59Creator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    PlusFuse59Creator() {
        f_[0] = {"emit_base", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_AnyPlusFuse59"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t eb = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                if (!std::strcmp(fc->fields[i].name, "emit_base"))
                    eb = *static_cast<int32_t const*>(fc->fields[i].data);
            }
        }
        return new (std::nothrow) PlusFuse59Plugin(eb);
    }
};

// =========================================================================================
// PLUGIN 8: FR_AnyOriginShift (100% Coalesced 32x32 Shared-Memory Transpose Tile)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void origin_shift_mode0_kernel(
    ActT const* __restrict__ s_in,
    ActT const* __restrict__ j_in,
    ActT* __restrict__ bs_nhwc,
    ActT* __restrict__ gs_nchw,
    int ht, int wt)
{
    __shared__ ActT sm_g[32][33];
    int const n_pix = ht * wt;
    int const p0 = static_cast<int>(blockIdx.x) * 32;
    int const c_base = static_cast<int>(blockIdx.y) * 32;
    int const ty = threadIdx.x >> 5;   // 0..7
    int const tx = threadIdx.x & 31;   // 0..31

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const lp = ty + it * 8;
        int const pix = p0 + lp;
        int const c = c_base + tx;
        if (pix < n_pix) {
            int const y = pix / wt, x = pix - y * wt;
            int const oc = c >> 2, qy = (c >> 1) & 1, qx = c & 1;
            int const ny = (qy == 0) ? y : ((y + 1 < ht) ? (y + 1) : (ht - 1));
            int const py = (qy == 0) ? 1 : 0;
            int const nx = (qx == 0) ? x : ((x + 1 < wt) ? (x + 1) : (wt - 1));
            int const px = (qx == 0) ? 1 : 0;
            int const src_c = (oc << 2) | (py << 1) | px;

            float const sv = act_to_f32<ActT>(s_in[static_cast<size_t>(pix) * 128 + c]);
            float const jv = act_to_f32<ActT>(j_in[(static_cast<size_t>(ny) * wt + nx) * 128 + src_c]);
            ActT const b_act = f32_to_act<ActT>(sv + jv);
            bs_nhwc[static_cast<size_t>(pix) * 128 + c] = b_act;
            sm_g[tx][lp] = f32_to_act<ActT>(exact_gelu(act_to_f32<ActT>(b_act)));
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const lc = ty + it * 8;
        int const pix = p0 + tx;
        if (pix < n_pix) {
            gs_nchw[static_cast<size_t>(c_base + lc) * n_pix + pix] = sm_g[lc][tx];
        }
    }
}

template <typename ActT>
__global__ __launch_bounds__(128, 4)
void origin_shift_mode1_kernel(
    ActT const* __restrict__ s_in,
    ActT* __restrict__ s00_nhwc,
    int ht, int wt)
{
    int const pix = blockIdx.x;
    int const y = pix / wt, x = pix - y * wt;
    int const c = threadIdx.x; // 0..127
    int const oc = c >> 2, qy = (c >> 1) & 1, qx = c & 1;

    bool const vy = (qy == 1) || (y > 0);
    bool const vx = (qx == 1) || (x > 0);
    ActT val = f32_to_act<ActT>(0.f);
    if (vy && vx) {
        int const ny = (qy == 1) ? y : (y - 1);
        int const py = 1 - qy;
        int const nx = (qx == 1) ? x : (x - 1);
        int const px = 1 - qx;
        val = s_in[(static_cast<size_t>(ny) * wt + nx) * 128 + ((oc << 2) | (py << 1) | px)];
    }
    s00_nhwc[static_cast<size_t>(pix) * 128 + c] = val;
}

class OriginShiftPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t mode_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"mode", &mode_, PluginFieldType::kINT32, 1}; }
    int nb_in() const noexcept { return mode_ == 0 ? 2 : 1; }
    int nb_out() const noexcept { return mode_ == 0 ? 2 : 1; }
public:
    explicit OriginShiftPlugin(int32_t m = 0) : mode_(m) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) OriginShiftPlugin(mode_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyOriginShift"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return nb_out(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != nb_out() || ni != nb_in()) return 1;
        out[0] = in[0];
        if (no == 2) out[1] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != nb_in() || no != nb_out()) return 1;
        out[0] = in[0];
        if (no == 2) {
            out[1].nbDims = 4;
            out[1].d[0] = in[0].d[0];
            out[1].d[1] = in[0].d[3];
            out[1].d[2] = in[0].d[1];
            out[1].d[3] = in[0].d[2];
        }
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != nb_in() || no != nb_out() || p < 0 || p >= ni + no || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        return io[p].desc.type == io[0].desc.type;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == nb_in() && no == nb_out()) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const ht = static_cast<int>(inDesc[0].dims.d[1]), wt = static_cast<int>(inDesc[0].dims.d[2]);
        if (mode_ == 0) {
            dim3 const grid((ht * wt + 31) / 32, 4);
            if (inDesc[0].type == DataType::kBF16) {
                origin_shift_mode0_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
                    static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                    static_cast<__nv_bfloat16*>(out[0]), static_cast<__nv_bfloat16*>(out[1]), ht, wt);
            } else {
                origin_shift_mode0_kernel<__half><<<grid, 256, 0, stream>>>(
                    static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                    static_cast<__half*>(out[0]), static_cast<__half*>(out[1]), ht, wt);
            }
        } else {
            if (inDesc[0].type == DataType::kBF16) {
                origin_shift_mode1_kernel<__nv_bfloat16><<<ht * wt, 128, 0, stream>>>(
                    static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16*>(out[0]), ht, wt);
            } else {
                origin_shift_mode1_kernel<__half><<<ht * wt, 128, 0, stream>>>(
                    static_cast<__half const*>(in[0]), static_cast<__half*>(out[0]), ht, wt);
            }
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class OriginShiftCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    OriginShiftCreator() { f_[0] = {"mode", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnyOriginShift"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t m = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i)
            if (!std::strcmp(fc->fields[i].name, "mode")) m = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) OriginShiftPlugin(m);
    }
};

// =========================================================================================
// PLUGIN 9: FR_AnyPaNchwToNhwc (3 CTAs/SM High-Occupancy 16-Col Sliced PA + NCHW->NHWC)
// =========================================================================================

template <typename ActT, int C, int C_PAD>
__global__ __launch_bounds__(128, 3)
void pa_nchw_to_nhwc_kernel(
    ActT const* __restrict__ x_nchw,
    ActT const* __restrict__ w_pa,
    float const* __restrict__ b_pa,
    ActT* __restrict__ y_nhwc,
    int HW, float scale)
{
    constexpr int SX_STRIDE = C_PAD + 8;
    __shared__ ActT sm_x[64][SX_STRIDE];
    __shared__ ActT sm_w[C_PAD][24];
    __shared__ float sm_o[64][20];

    int const tid = threadIdx.x, warp = tid >> 5;
    int const p0 = blockIdx.x * 64;

    for (int idx = tid; idx < C * 64; idx += 128) {
        int const c = idx >> 6, lp = idx & 63;
        int const gp = p0 + lp;
        sm_x[lp][c] = (gp < HW) ? x_nchw[static_cast<size_t>(c) * HW + gp] : f32_to_act<ActT>(0.f);
    }
    if constexpr (C < C_PAD) {
        for (int idx = tid; idx < (C_PAD - C) * 64; idx += 128) {
            sm_x[idx & 63][C + (idx >> 6)] = f32_to_act<ActT>(0.f);
        }
    }
    __syncthreads();

    constexpr int KTILES = C_PAD / 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, ActT, wmma::row_major> af[KTILES];
    #pragma unroll
    for (int ki = 0; ki < KTILES; ++ki)
        wmma::load_matrix_sync(af[ki], &sm_x[warp * 16][ki * 16], SX_STRIDE);
    __syncthreads();

    #pragma unroll
    for (int nb = 0; nb < KTILES; ++nb) {
        int const col0 = nb * 16;
        for (int idx = tid; idx < C_PAD * 16; idx += 128) {
            int const r = idx >> 4, c = idx & 15;
            sm_w[r][c] = w_pa[r * C_PAD + col0 + c];
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        #pragma unroll
        for (int ki = 0; ki < KTILES; ++ki) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, ActT, wmma::row_major> bf;
            wmma::load_matrix_sync(bf, &sm_w[ki * 16][0], 24);
            wmma::mma_sync(acc, af[ki], bf, acc);
        }
        wmma::store_matrix_sync(&sm_o[warp * 16][0], acc, 20, wmma::mem_row_major);
        __syncwarp();

        int const lane = tid & 31;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int const u = lane + it * 32;
            int const lr = warp * 16 + (u >> 4), lc = u & 15;
            int const col = col0 + lc;
            if (col < C) {
                float const xv = act_to_f32<ActT>(sm_x[lr][col]);
                float const gv = sm_o[lr][lc] + b_pa[col];
                sm_x[lr][col] = f32_to_act<ActT>(xv * (scale / (1.0f + __expf(-gv))));
            }
        }
        __syncthreads();
    }

    if constexpr (C == 12) {
        for (int idx = tid; idx < 64 * 3; idx += 128) {
            int const lp = idx / 3, g4 = idx % 3;
            int const gp = p0 + lp;
            if (gp < HW) {
                *reinterpret_cast<uint2*>(y_nhwc + static_cast<size_t>(gp) * 12 + g4 * 4) =
                    *reinterpret_cast<uint2 const*>(&sm_x[lp][g4 * 4]);
            }
        }
    } else {
        constexpr int VECS = C / 8;
        for (int idx = tid; idx < 64 * VECS; idx += 128) {
            int const lp = idx / VECS, v8 = idx % VECS;
            int const gp = p0 + lp;
            if (gp < HW) {
                *reinterpret_cast<uint4*>(y_nhwc + static_cast<size_t>(gp) * C + v8 * 8) =
                    *reinterpret_cast<uint4 const*>(&sm_x[lp][v8 * 8]);
            }
        }
    }
}

class PaNchwToNhwcPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t scale2_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"scale2", &scale2_, PluginFieldType::kINT32, 1}; }
public:
    explicit PaNchwToNhwcPlugin(int32_t s2 = 0) : scale2_(s2) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) PaNchwToNhwcPlugin(scale2_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyPaNchwToNhwc"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 3) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != 1) return 1;
        out[0].nbDims = 4;
        out[0].d[0] = in[0].d[0];
        out[0].d[1] = in[0].d[2];
        out[0].d[2] = in[0].d[3];
        out[0].d[3] = in[0].d[1];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 3 || no != 1 || p < 0 || p >= 4 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        if (p == 1 || p == 3) return io[p].desc.type == io[0].desc.type;
        return io[p].desc.type == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 3 || no != 1) return 1;
        int const c = static_cast<int>(in[0].desc.dims.d[1]);
        return (c == 12 || c == 64 || c == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const C  = static_cast<int>(inDesc[0].dims.d[1]);
        int const HW = static_cast<int>(inDesc[0].dims.d[2]) * static_cast<int>(inDesc[0].dims.d[3]);
        int const grid = (HW + 63) / 64;
        float const sc = scale2_ ? 2.0f : 1.0f;
        if (inDesc[0].type == DataType::kBF16) {
            auto const* x = static_cast<__nv_bfloat16 const*>(in[0]);
            auto const* w = static_cast<__nv_bfloat16 const*>(in[1]);
            auto const* b = static_cast<float const*>(in[2]);
            auto* y       = static_cast<__nv_bfloat16*>(out[0]);
            if (C == 12)       pa_nchw_to_nhwc_kernel<__nv_bfloat16, 12,  16><<<grid, 128, 0, stream>>>(x, w, b, y, HW, sc);
            else if (C == 64)  pa_nchw_to_nhwc_kernel<__nv_bfloat16, 64,  64><<<grid, 128, 0, stream>>>(x, w, b, y, HW, sc);
            else               pa_nchw_to_nhwc_kernel<__nv_bfloat16, 128, 128><<<grid, 128, 0, stream>>>(x, w, b, y, HW, sc);
        } else {
            auto const* x = static_cast<__half const*>(in[0]);
            auto const* w = static_cast<__half const*>(in[1]);
            auto const* b = static_cast<float const*>(in[2]);
            auto* y       = static_cast<__half*>(out[0]);
            if (C == 12)       pa_nchw_to_nhwc_kernel<__half, 12,  16><<<grid, 128, 0, stream>>>(x, w, b, y, HW, sc);
            else if (C == 64)  pa_nchw_to_nhwc_kernel<__half, 64,  64><<<grid, 128, 0, stream>>>(x, w, b, y, HW, sc);
            else               pa_nchw_to_nhwc_kernel<__half, 128, 128><<<grid, 128, 0, stream>>>(x, w, b, y, HW, sc);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class PaNchwToNhwcCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    PaNchwToNhwcCreator() { f_[0] = {"scale2", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnyPaNchwToNhwc"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t s2 = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i)
            if (!std::strcmp(fc->fields[i].name, "scale2")) s2 = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) PaNchwToNhwcPlugin(s2);
    }
};

// =========================================================================================
// PLUGIN 10: FR_AnyEcaAdd (100% Bit-Deterministic 2-Kernel Fused NHWC ECA + Residual Add)
// =========================================================================================

constexpr int ECA_BLOCKS = 64;

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void eca_reduce_det_kernel(ActT const* __restrict__ z_nhwc, float* __restrict__ part_buf, int M) {
    int const tid = threadIdx.x;
    int const c8  = (tid & 15) * 8;
    int const row_in_blk = (tid >> 4); // 0..15

    float acc[8] = {};
    for (int p = blockIdx.x * 16 + row_in_blk; p < M; p += ECA_BLOCKS * 16) {
        uint4 u = __ldg(reinterpret_cast<uint4 const*>(z_nhwc + static_cast<size_t>(p) * 128 + c8));
        unsigned const* up = reinterpret_cast<unsigned const*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = u32_to_f2<ActT>(up[k]);
            acc[2 * k]     += f.x;
            acc[2 * k + 1] += f.y;
        }
    }
    int const lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 16);
    }
    __shared__ float sm_w[8][128];
    if ((lane & 16) == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) sm_w[warp][c8 + k] = acc[k];
    }
    __syncthreads();
    if (tid < 128) {
        float tot = (sm_w[0][tid] + sm_w[1][tid]) + (sm_w[2][tid] + sm_w[3][tid])
                  + (sm_w[4][tid] + sm_w[5][tid]) + (sm_w[6][tid] + sm_w[7][tid]);
        part_buf[blockIdx.x * 128 + tid] = tot;
    }
}

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void eca_gate_scale_add_kernel(
    ActT const* __restrict__ base_nhwc,
    ActT const* __restrict__ z_nhwc,
    float const* __restrict__ part_buf,
    float const* __restrict__ w3,
    ActT* __restrict__ out_nhwc,
    int M, float inv_M)
{
    __shared__ float sm_part[4][128];
    __shared__ float sm_mean[130];
    __shared__ float sm_gate[128];
    int const tid = threadIdx.x;
    int const q = tid >> 7, c = tid & 127;
    if (q < 2) {
        // 2 groups x 32 blocks = 64 blocks reduced deterministically in fixed order
        float s = 0.f;
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            s += part_buf[(q * 32 + b) * 128 + c];
        }
        sm_part[q][c] = s;
    }
    __syncthreads();
    if (tid < 128) {
        sm_mean[tid + 1] = (sm_part[0][tid] + sm_part[1][tid]) * inv_M;
    }
    if (tid == 0) {
        sm_mean[0] = 0.f;
        sm_mean[129] = 0.f;
    }
    __syncthreads();
    if (tid < 128) {
        float const v = sm_mean[tid] * w3[0] + sm_mean[tid + 1] * w3[1] + sm_mean[tid + 2] * w3[2];
        sm_gate[tid] = 2.0f / (1.0f + __expf(-v));
    }
    __syncthreads();

    int const c8 = (tid & 15) * 8;
    float g8[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) g8[k] = sm_gate[c8 + k];

    int const p = blockIdx.x * 16 + (tid >> 4);
    if (p < M) {
        size_t const off = static_cast<size_t>(p) * 128 + c8;
        uint4 ub = __ldg(reinterpret_cast<uint4 const*>(base_nhwc + off));
        uint4 uz = __ldg(reinterpret_cast<uint4 const*>(z_nhwc + off));
        unsigned const* ubp = reinterpret_cast<unsigned const*>(&ub);
        unsigned const* uzp = reinterpret_cast<unsigned const*>(&uz);
        ActT yo[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 bf = u32_to_f2<ActT>(ubp[k]);
            float2 zf = u32_to_f2<ActT>(uzp[k]);
            yo[2 * k]     = f32_to_act<ActT>(fmaf(zf.x, g8[2 * k],     bf.x));
            yo[2 * k + 1] = f32_to_act<ActT>(fmaf(zf.y, g8[2 * k + 1], bf.y));
        }
        *reinterpret_cast<uint4*>(out_nhwc + off) = *reinterpret_cast<uint4 const*>(yo);
    }
}

class EcaAddPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) EcaAddPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyEcaAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 3) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 3 || no != 1 || p < 0 || p >= 4 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        if (p == 1 || p == 3) return io[p].desc.type == io[0].desc.type;
        return io[p].desc.type == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 3 && no == 1) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        return ECA_BLOCKS * 128 * sizeof(float);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const M = static_cast<int>(inDesc[0].dims.d[1]) * static_cast<int>(inDesc[0].dims.d[2]);
        float* part_buf = static_cast<float*>(workspace);
        float const inv_M = 1.0f / static_cast<float>(M);
        int const add_grid = (M + 15) / 16;
        if (inDesc[0].type == DataType::kBF16) {
            eca_reduce_det_kernel<__nv_bfloat16><<<ECA_BLOCKS, 256, 0, stream>>>(
                static_cast<__nv_bfloat16 const*>(in[1]), part_buf, M);
            eca_gate_scale_add_kernel<__nv_bfloat16><<<add_grid, 256, 0, stream>>>(
                static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                part_buf, static_cast<float const*>(in[2]), static_cast<__nv_bfloat16*>(out[0]), M, inv_M);
        } else {
            eca_reduce_det_kernel<__half><<<ECA_BLOCKS, 256, 0, stream>>>(
                static_cast<__half const*>(in[1]), part_buf, M);
            eca_gate_scale_add_kernel<__half><<<add_grid, 256, 0, stream>>>(
                static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                part_buf, static_cast<float const*>(in[2]), static_cast<__half*>(out[0]), M, inv_M);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class EcaAddCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyEcaAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) EcaAddPlugin();
    }
};

// =========================================================================================
// PLUGIN 11: FR_AnyLayerNorm (Exact FP32 Channel LayerNorm for BF16 & FP16 NHWC tensors)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void layernorm_128_kernel(
    ActT const* __restrict__ x,
    float const* __restrict__ w,
    float const* __restrict__ b,
    ActT* __restrict__ y,
    int M)
{
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int const c0 = lane * 4;
    size_t const off = static_cast<size_t>(row) * 128u + c0;
    uint2 const u = __ldg(reinterpret_cast<uint2 const*>(x + off));
    float2 const f0 = u32_to_f2<ActT>(u.x);
    float2 const f1 = u32_to_f2<ActT>(u.y);
    float sum = (f0.x + f0.y) + (f1.x + f1.y);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    float const mean = sum * (1.0f / 128.0f);
    float const d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float sq = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
    float4 const lw = __ldg(reinterpret_cast<float4 const*>(w + c0));
    float4 const lb = __ldg(reinterpret_cast<float4 const*>(b + c0));
    uint2 yo;
    yo.x = f2_to_u32<ActT>(fmaf(d0 * inv, lw.x, lb.x), fmaf(d1 * inv, lw.y, lb.y));
    yo.y = f2_to_u32<ActT>(fmaf(d2 * inv, lw.z, lb.z), fmaf(d3 * inv, lw.w, lb.w));
    *reinterpret_cast<uint2*>(y + off) = yo;
}

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void layernorm_48_kernel(
    ActT const* __restrict__ x,
    float const* __restrict__ w,
    float const* __restrict__ b,
    ActT* __restrict__ y,
    int M)
{
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int const c0 = lane * 2;
    size_t const off = static_cast<size_t>(row) * 48u + c0;
    float2 f = make_float2(0.f, 0.f);
    if (lane < 24) {
        unsigned const u = __ldg(reinterpret_cast<unsigned const*>(x + off));
        f = u32_to_f2<ActT>(u);
    }
    float sum = f.x + f.y;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    float const mean = sum * (1.0f / 48.0f);
    float d0 = 0.f, d1 = 0.f, sq = 0.f;
    if (lane < 24) {
        d0 = f.x - mean;
        d1 = f.y - mean;
        sq = d0 * d0 + d1 * d1;
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    float const inv = rsqrtf(sq * (1.0f / 48.0f) + 1e-5f);
    if (lane < 24) {
        float2 const lw = __ldg(reinterpret_cast<float2 const*>(w + c0));
        float2 const lb = __ldg(reinterpret_cast<float2 const*>(b + c0));
        unsigned const yo = f2_to_u32<ActT>(fmaf(d0 * inv, lw.x, lb.x), fmaf(d1 * inv, lw.y, lb.y));
        *reinterpret_cast<unsigned*>(y + off) = yo;
    }
}

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void layernorm_gen_kernel(
    ActT const* __restrict__ x,
    float const* __restrict__ w,
    float const* __restrict__ b,
    ActT* __restrict__ y,
    int M, int C, float inv_C)
{
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    size_t const base = static_cast<size_t>(row) * static_cast<size_t>(C);
    float sum = 0.f;
    for (int c = lane; c < C; c += 32) sum += act_to_f32<ActT>(x[base + c]);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    float const mean = sum * inv_C;
    float sq = 0.f;
    for (int c = lane; c < C; c += 32) {
        float const d = act_to_f32<ActT>(x[base + c]) - mean;
        sq = fmaf(d, d, sq);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    float const inv = rsqrtf(sq * inv_C + 1e-5f);
    for (int c = lane; c < C; c += 32) {
        float const d = act_to_f32<ActT>(x[base + c]) - mean;
        y[base + c] = f32_to_act<ActT>(fmaf(d * inv, w[c], b[c]));
    }
}

class LayerNormPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) LayerNormPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyLayerNorm"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 3) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 3 || no != 1 || p < 0 || p >= 4 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        if (p == 3) return io[3].desc.type == io[0].desc.type;
        return io[p].desc.type == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (!in || ni != 3 || no != 1 || in[0].desc.dims.nbDims < 2) ? 1 : 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const nd = inDesc[0].dims.nbDims;
        int const C = static_cast<int>(inDesc[0].dims.d[nd - 1]);
        int M = 1;
        for (int i = 0; i < nd - 1; ++i) M *= static_cast<int>(inDesc[0].dims.d[i]);
        int const grid = (M + 7) / 8;
        auto const* w = static_cast<float const*>(in[1]);
        auto const* b = static_cast<float const*>(in[2]);
        if (inDesc[0].type == DataType::kBF16) {
            auto const* x = static_cast<__nv_bfloat16 const*>(in[0]);
            auto* y = static_cast<__nv_bfloat16*>(out[0]);
            if (C == 128)     layernorm_128_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(x, w, b, y, M);
            else if (C == 48) layernorm_48_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(x, w, b, y, M);
            else              layernorm_gen_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(x, w, b, y, M, C, 1.0f / static_cast<float>(C));
        } else {
            auto const* x = static_cast<__half const*>(in[0]);
            auto* y = static_cast<__half*>(out[0]);
            if (C == 128)     layernorm_128_kernel<__half><<<grid, 256, 0, stream>>>(x, w, b, y, M);
            else if (C == 48) layernorm_48_kernel<__half><<<grid, 256, 0, stream>>>(x, w, b, y, M);
            else              layernorm_gen_kernel<__half><<<grid, 256, 0, stream>>>(x, w, b, y, M, C, 1.0f / static_cast<float>(C));
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class LayerNormCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyLayerNorm"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) LayerNormPlugin();
    }
};

// =========================================================================================
// PLUGIN 12: FR_AnySixDenseAdd (Fused 6/7-Tap History Projection + Residual Add, Zero Concat)
// =========================================================================================

template <typename ActT, int DEPTH>
__global__ __launch_bounds__(256, 2)
void six_dense_add_kernel(
    ActT const* __restrict__ t0,
    ActT const* __restrict__ t1,
    ActT const* __restrict__ t2,
    ActT const* __restrict__ t3,
    ActT const* __restrict__ t4,
    ActT const* __restrict__ t5,
    ActT const* __restrict__ t6,
    ActT const* __restrict__ x_res,
    ActT const* __restrict__ W_dense,
    float const* __restrict__ B_dense,
    ActT* __restrict__ out,
    int M)
{
    __shared__ __align__(16) ActT sm_a[64][136];
    __shared__ __align__(16) ActT sm_b[128][72];

    int const tid = threadIdx.x, warp = tid >> 5;
    int const wm = warp >> 1, wn = warp & 1;
    int const m0 = blockIdx.x * 64;
    int const col0 = blockIdx.y * 64;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.f);
    wmma::fill_fragment(acc1, 0.f);

    #pragma unroll 1
    for (int d = 0; d < DEPTH; ++d) {
        ActT const* tap = (d == 0) ? t0 : (d == 1) ? t1 : (d == 2) ? t2 : (d == 3) ? t3 : (d == 4) ? t4 : (d == 5) ? t5 : t6;
        ActT const* wd  = W_dense + static_cast<size_t>(d) * 16384u;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 4, c8 = (u & 15) * 8;
            if (m0 + r < M) {
                *reinterpret_cast<uint4*>(&sm_a[r][c8]) =
                    __ldg(reinterpret_cast<uint4 const*>(tap + static_cast<size_t>(m0 + r) * 128u + c8));
            } else {
                *reinterpret_cast<uint4*>(&sm_a[r][c8]) = make_uint4(0, 0, 0, 0);
            }
            int const wr = u >> 3, wc8 = (u & 7) * 8;
            *reinterpret_cast<uint4*>(&sm_b[wr][wc8]) =
                __ldg(reinterpret_cast<uint4 const*>(wd + wr * 128 + col0 + wc8));
        }
        __syncthreads();

        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, ActT, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, ActT, wmma::row_major> b0, b1;
            wmma::load_matrix_sync(af, &sm_a[wm * 16][ki * 16], 136);
            wmma::load_matrix_sync(b0, &sm_b[ki * 16][wn * 32 + 0], 72);
            wmma::load_matrix_sync(b1, &sm_b[ki * 16][wn * 32 + 16], 72);
            wmma::mma_sync(acc0, af, b0, acc0);
            wmma::mma_sync(acc1, af, b1, acc1);
        }
        __syncthreads();
    }

    float (*sm_out)[68] = reinterpret_cast<float (*)[68]>(sm_b);
    wmma::store_matrix_sync(&sm_out[wm * 16][wn * 32 + 0],  acc0, 68, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm_out[wm * 16][wn * 32 + 16], acc1, 68, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int const u = tid + it * 256;
        int const r = u >> 3, c8 = (u & 7) * 8;
        int const gr = m0 + r;
        if (gr < M) {
            size_t const off = static_cast<size_t>(gr) * 128u + col0 + c8;
            uint4 const ux = __ldg(reinterpret_cast<uint4 const*>(x_res + off));
            unsigned const* uxp = reinterpret_cast<unsigned const*>(&ux);
            ActT yo[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 const xf = u32_to_f2<ActT>(uxp[k]);
                yo[2 * k]     = f32_to_act<ActT>(xf.x + sm_out[r][c8 + 2 * k]     + B_dense[col0 + c8 + 2 * k]);
                yo[2 * k + 1] = f32_to_act<ActT>(xf.y + sm_out[r][c8 + 2 * k + 1] + B_dense[col0 + c8 + 2 * k + 1]);
            }
            *reinterpret_cast<uint4*>(out + off) = *reinterpret_cast<uint4 const*>(yo);
        }
    }
}

class SixDenseAddPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t depth_{6};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"depth", &depth_, PluginFieldType::kINT32, 1}; }
public:
    explicit SixDenseAddPlugin(int32_t depth = 6) : depth_(depth) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) SixDenseAddPlugin(depth_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnySixDenseAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != depth_ + 3) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != depth_ + 3 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != depth_ + 3 || no != 1 || p < 0 || p >= ni + 1 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        if (p == depth_ + 2) return io[p].desc.type == DataType::kFLOAT;
        return io[p].desc.type == io[0].desc.type;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || (depth_ != 6 && depth_ != 7) || ni != depth_ + 3 || no != 1) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        cudaFuncSetAttribute(six_dense_add_kernel<__nv_bfloat16, 6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(six_dense_add_kernel<__nv_bfloat16, 7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(six_dense_add_kernel<__half, 6>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(six_dense_add_kernel<__half, 7>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[1]) * static_cast<int>(inDesc[0].dims.d[2]);
        dim3 const grid((M + 63) / 64, 2, 1);
        if (inDesc[0].type == DataType::kBF16) {
            auto const* xr = static_cast<__nv_bfloat16 const*>(in[depth_]);
            auto const* wd = static_cast<__nv_bfloat16 const*>(in[depth_ + 1]);
            auto const* bd = static_cast<float const*>(in[depth_ + 2]);
            auto* yo       = static_cast<__nv_bfloat16*>(out[0]);
            auto const* p0 = static_cast<__nv_bfloat16 const*>(in[0]);
            auto const* p1 = static_cast<__nv_bfloat16 const*>(in[1]);
            auto const* p2 = static_cast<__nv_bfloat16 const*>(in[2]);
            auto const* p3 = static_cast<__nv_bfloat16 const*>(in[3]);
            auto const* p4 = static_cast<__nv_bfloat16 const*>(in[4]);
            auto const* p5 = static_cast<__nv_bfloat16 const*>(in[5]);
            if (depth_ == 6) {
                six_dense_add_kernel<__nv_bfloat16, 6><<<grid, 256, 0, stream>>>(p0, p1, p2, p3, p4, p5, p5, xr, wd, bd, yo, M);
            } else {
                auto const* p6 = static_cast<__nv_bfloat16 const*>(in[6]);
                six_dense_add_kernel<__nv_bfloat16, 7><<<grid, 256, 0, stream>>>(p0, p1, p2, p3, p4, p5, p6, xr, wd, bd, yo, M);
            }
        } else {
            auto const* xr = static_cast<__half const*>(in[depth_]);
            auto const* wd = static_cast<__half const*>(in[depth_ + 1]);
            auto const* bd = static_cast<float const*>(in[depth_ + 2]);
            auto* yo       = static_cast<__half*>(out[0]);
            auto const* p0 = static_cast<__half const*>(in[0]);
            auto const* p1 = static_cast<__half const*>(in[1]);
            auto const* p2 = static_cast<__half const*>(in[2]);
            auto const* p3 = static_cast<__half const*>(in[3]);
            auto const* p4 = static_cast<__half const*>(in[4]);
            auto const* p5 = static_cast<__half const*>(in[5]);
            if (depth_ == 6) {
                six_dense_add_kernel<__half, 6><<<grid, 256, 0, stream>>>(p0, p1, p2, p3, p4, p5, p5, xr, wd, bd, yo, M);
            } else {
                auto const* p6 = static_cast<__half const*>(in[6]);
                six_dense_add_kernel<__half, 7><<<grid, 256, 0, stream>>>(p0, p1, p2, p3, p4, p5, p6, xr, wd, bd, yo, M);
            }
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class SixDenseAddCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    SixDenseAddCreator() { f_[0] = {"depth", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnySixDenseAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t d = 6;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i)
            if (!std::strcmp(fc->fields[i].name, "depth")) d = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) SixDenseAddPlugin(d);
    }
};

// =========================================================================================
// PLUGIN 13: FR_AnyIetAttention (Pure-CUDA Arbitrary-Size Flash-IET: Pool + Route + Rotate + FA)
// =========================================================================================

__constant__ int c_iet_seed_dy[16] = {-1,-1,-1, 0, 0, 1, 1, 1, -2, 2, 0, 0, -3,-3, 3, 3};
__constant__ int c_iet_seed_dx[16] = {-1, 0, 1,-1, 1,-1, 0, 1,  0, 0,-2, 2, -3, 3,-3, 3};

__device__ __forceinline__ bool iet_lex_better(float sc_a, int id_a, float sc_b, int id_b) {
    return (sc_a > sc_b) || (sc_a == sc_b && id_a < id_b);
}

__global__ __launch_bounds__(256, 4)
void iet_any_pool_desc_kernel(
    __half const* __restrict__ qkvg,
    float* __restrict__ dq_out,
    float* __restrict__ dk_out,
    int H, int W, int th, int tw, int n_near)
{
    int const nt = th * tw;
    int const pb = th * 16 - H;
    int const pr = tw * 16 - W;

    int const qt = blockIdx.x;
    int const fhead = blockIdx.y;
    int const ghead = n_near + fhead;
    int const tid = threadIdx.x;
    int const warp = tid >> 5, lane = tid & 31;
    int const ty = qt / tw, tx = qt - ty * tw;
    int const ry = ty * 16 + (tid >> 4);
    int const rx = tx * 16 + (tid & 15);
    int const py = fr_mirror_idx_pad(ry, H, 0, pb);
    int const px = fr_mirror_idx_pad(rx, W, 0, pr);
    __half const* row = qkvg + (static_cast<size_t>(py) * W + px) * 448u;

    __shared__ float sm_q[8][24];
    __shared__ float sm_k[8][24];

    unsigned u[24];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        uint4 const q = __ldg(reinterpret_cast<uint4 const*>(row + ghead * 24 + g * 8));
        uint4 const k = __ldg(reinterpret_cast<uint4 const*>(row + 96 + ghead * 24 + g * 8));
        u[g * 4 + 0]  = q.x; u[g * 4 + 1]  = q.y; u[g * 4 + 2]  = q.z; u[g * 4 + 3]  = q.w;
        u[g * 4 + 12] = k.x; u[g * 4 + 13] = k.y; u[g * 4 + 14] = k.z; u[g * 4 + 15] = k.w;
    }
    bool const b4 = (lane & 16) != 0;
    float v[24];
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        unsigned const m = b4 ? u[12 + i] : u[i], s = b4 ? u[i] : u[12 + i];
        float2 const a = __half22float2(h2bits(m));
        float2 const b = __half22float2(h2bits(__shfl_xor_sync(~0u, s, 16)));
        v[2 * i] = a.x + b.x; v[2 * i + 1] = a.y + b.y;
    }
    auto fold = [&](int n, int off) FR_ANY_LAMBDA_INLINE {
        bool const hi = (lane & off) != 0;
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            float const m = hi ? v[n + i] : v[i], s = hi ? v[i] : v[n + i];
            v[i] = m + __shfl_xor_sync(~0u, s, off);
        }
    };
    fold(12, 8); fold(6, 4); fold(3, 2);
    #pragma unroll
    for (int i = 0; i < 3; ++i) v[i] += __shfl_xor_sync(~0u, v[i], 1);
    if (!(lane & 1)) {
        int const d = ((lane >> 3) & 1) * 12 + ((lane >> 2) & 1) * 6 + ((lane >> 1) & 1) * 3;
        float* const dst = (b4 ? sm_k[warp] : sm_q[warp]) + d;
        dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2];
    }
    __syncthreads();

    if (tid < 24) {
        float sq = 0.f, sk = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sq += sm_q[w][tid];
            sk += sm_k[w][tid];
        }
        sm_q[0][tid] = sq * (1.0f / 256.0f);
        sm_k[0][tid] = sk * (1.0f / 256.0f);
    }
    __syncthreads();

    if (tid < 24) {
        float nq = 0.f, nk = 0.f;
        #pragma unroll
        for (int d = 0; d < 24; ++d) {
            float const qv = sm_q[0][d], kv = sm_k[0][d];
            nq = fmaf(qv, qv, nq);
            nk = fmaf(kv, kv, nk);
        }
        float const inv_q = 1.0f / fmaxf(sqrtf(nq), 1e-6f);
        float const inv_k = 1.0f / fmaxf(sqrtf(nk), 1e-6f);
        size_t const base = (static_cast<size_t>(fhead) * nt + qt) * 24u + tid;
        dq_out[base] = sm_q[0][tid] * inv_q;
        dk_out[base] = sm_k[0][tid] * inv_k;
    }
}

template <int MODE, bool HALF_QK>
__global__ __launch_bounds__(HALF_QK ? 256 : 512, HALF_QK ? 2 : 1)
void iet_any_far_kernel(
    __half const* __restrict__ qkvg,
    __half const* __restrict__ pq_loc,
    float const* __restrict__ pk_loc,
    float const* __restrict__ freq_in,
    float const* __restrict__ dq_buf,
    float const* __restrict__ dk_buf,
    int32_t const* __restrict__ ids_in,
    float const* __restrict__ seed_mass_in,
    int32_t* __restrict__ ids_out,
    float* __restrict__ seed_mass_out,
    __half* __restrict__ out,
    int H, int W, int th, int tw, int n_near)
{
    constexpr int BM = 256, BN = 64, NJ = 8, NKK = 4, N = 1024;
    constexpr int NTHREADS = HALF_QK ? 256 : 512;
    constexpr bool IS_SEED = (MODE == 0);
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;

    int const nt = th * tw;
    int const pb = th * 16 - H;
    int const pr = tw * 16 - W;

    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t4 = lane & 3;
    int const q_tile = blockIdx.x, fhead = blockIdx.y, ghead = n_near + fhead;
    int const qy = q_tile / tw, qx = q_tile - qy * tw;

    __shared__ __align__(16) __half kv[2][2][BN][32];
    __shared__ __align__(16) __half qs[BM][32];
    __shared__ float tsum[IS_SEED ? 4 : 1][IS_SEED ? BM : 1];
    __shared__ __align__(16) float sm_rot[4][8];
    __shared__ int sm_ky[4], sm_kx[4], sm_tids[4];
    __shared__ int sm_cand_id[(MODE == 2) ? 1 : 16];

    auto set_rotation = [&](int kt, int f, int k_tile) FR_ANY_LAMBDA_INLINE {
        int const ky = k_tile / tw, kx = k_tile - ky * tw;
        float const* fp = freq_in + fhead * 8;
        float const dy16 = static_cast<float>(ky - qy) * 16.0f;
        float const dx16 = static_cast<float>(kx - qx) * 16.0f;
        float phi = fmaf(dy16, __ldg(fp + f * 2), dx16 * __ldg(fp + f * 2 + 1));
        phi -= rintf(phi * 0.15915494309189534f) * 6.2831853071795865f;
        sm_rot[kt][f]     = __cosf(phi);
        sm_rot[kt][f + 4] = __sinf(phi);
    };
    auto store_pos_k = [&](int slot, int r, int kt, float4 cl4, float4 sl4) FR_ANY_LAMBDA_INLINE {
        float4 const rc4 = *reinterpret_cast<float4 const*>(&sm_rot[kt][0]);
        float4 const rs4 = *reinterpret_cast<float4 const*>(&sm_rot[kt][4]);
        __align__(16) __half2 h_out[4];
        h_out[0] = __floats2half2_rn(fmaf(cl4.x, rc4.x, -sl4.x * rs4.x), fmaf(cl4.y, rc4.y, -sl4.y * rs4.y));
        h_out[1] = __floats2half2_rn(fmaf(cl4.z, rc4.z, -sl4.z * rs4.z), fmaf(cl4.w, rc4.w, -sl4.w * rs4.w));
        h_out[2] = __floats2half2_rn(fmaf(sl4.x, rc4.x,  cl4.x * rs4.x), fmaf(sl4.y, rc4.y,  cl4.y * rs4.y));
        h_out[3] = __floats2half2_rn(fmaf(sl4.z, rc4.z,  cl4.z * rs4.z), fmaf(sl4.w, rc4.w,  cl4.w * rs4.w));
        *reinterpret_cast<uint4*>(&kv[slot][0][r][swz32_v2(r, 3) * 8]) = *reinterpret_cast<uint4 const*>(h_out);
    };

    int const tid_base = (fhead * nt + q_tile) * 4;
    if (warp == 0) {
        if constexpr (MODE == 0) {
            float const* q_ptr = dq_buf + (fhead * nt + q_tile) * 24;
            float const* k_base = dk_buf + fhead * nt * 24;
            if (lane < 16) {
                int cy = qy + c_iet_seed_dy[lane];
                int cx = qx + c_iet_seed_dx[lane];
                if (cy < 0) cy = 0; else if (cy >= th) cy = th - 1;
                if (cx < 0) cx = 0; else if (cx >= tw) cx = tw - 1;
                sm_cand_id[lane] = cy * tw + cx;
            }
            __syncwarp();
            constexpr int nc = 16;
            int const cid = lane < nc ? sm_cand_id[lane] : q_tile;
            unsigned const peers = __match_any_sync(0xffffffffu, cid);
            bool const valid = (lane < nc) && (cid != q_tile) && (__ffs(peers) == lane + 1);
            float sc = -1e30f;
            if (valid) {
                float const* k_ptr = k_base + cid * 24;
                float dot = 0.f;
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    float4 const a = __ldg(reinterpret_cast<float4 const*>(q_ptr) + j);
                    float4 const b = __ldg(reinterpret_cast<float4 const*>(k_ptr) + j);
                    dot = fmaf(a.x, b.x, dot); dot = fmaf(a.y, b.y, dot);
                    dot = fmaf(a.z, b.z, dot); dot = fmaf(a.w, b.w, dot);
                }
                int const cy = cid / tw, cx = cid - cy * tw;
                float const dy = static_cast<float>(cy - qy), dx = static_cast<float>(cx - qx);
                float const dist = sqrtf(dy * dy + dx * dx + 1e-12f) * (1.f / 16.f);
                sc = fmaf(-0.12f, dist, dot);
            }
            bool const ok = sc > -1e29f;
            int pos = 0;
            #pragma unroll
            for (int j = 0; j < nc; ++j) {
                float const sj = __shfl_sync(0xffffffffu, sc, j);
                int const ij = __shfl_sync(0xffffffffu, cid, j);
                pos += iet_lex_better(sj, ij, sc, cid);
            }
            unsigned const count = __popc(__ballot_sync(0xffffffffu, ok));
            int const rank = (ok && pos < 3) ? (pos + 1) : (lane == 0 ? 0 : -1);
            if (rank > 0) sm_tids[rank] = cid;
            if (lane == 0 || (lane > static_cast<int>(count) && lane < 4)) sm_tids[lane] = q_tile;
            __syncwarp();
            if (lane < 4 && ids_out != nullptr) ids_out[tid_base + lane] = sm_tids[lane];
        } else if constexpr (MODE == 1) {
            float const* q_ptr = dq_buf + (fhead * nt + q_tile) * 24;
            float const* k_base = dk_buf + fhead * nt * 24;
            if (lane == 0) {
                int const h_off = fhead * nt * 4;
                int const s1_id = __ldg(ids_in + tid_base + 1);
                int const s2_id = __ldg(ids_in + tid_base + 2);
                int const s3_id = __ldg(ids_in + tid_base + 3);
                float const m1 = __ldg(seed_mass_in + tid_base + 1);
                float const m2 = __ldg(seed_mass_in + tid_base + 2);
                float const m3 = __ldg(seed_mass_in + tid_base + 3);
                int n1 = s1_id, n2 = s2_id;
                if (iet_lex_better(m2, s2_id, m1, s1_id) && !iet_lex_better(m3, s3_id, m2, s2_id)) {
                    n1 = s2_id;
                    n2 = iet_lex_better(m1, s1_id, m3, s3_id) ? s1_id : s3_id;
                } else if (iet_lex_better(m3, s3_id, m1, s1_id) && iet_lex_better(m3, s3_id, m2, s2_id)) {
                    n1 = s3_id;
                    n2 = iet_lex_better(m1, s1_id, m2, s2_id) ? s1_id : s2_id;
                } else {
                    n1 = s1_id;
                    n2 = iet_lex_better(m2, s2_id, m3, s3_id) ? s2_id : s3_id;
                }
                sm_cand_id[0] = s1_id; sm_cand_id[1] = s2_id; sm_cand_id[2] = s3_id;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sm_cand_id[3 + k] = __ldg(ids_in + h_off + n1 * 4 + k);
                    sm_cand_id[7 + k] = __ldg(ids_in + h_off + n2 * 4 + k);
                }
            }
            __syncwarp();
            constexpr int nc = 11;
            int const cid = lane < nc ? sm_cand_id[lane] : q_tile;
            unsigned const peers = __match_any_sync(0xffffffffu, cid);
            bool const valid = (lane < nc) && (cid != q_tile) && (__ffs(peers) == lane + 1);
            float sc = -1e30f;
            if (valid) {
                float const* k_ptr = k_base + cid * 24;
                float dot = 0.f;
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    float4 const a = __ldg(reinterpret_cast<float4 const*>(q_ptr) + j);
                    float4 const b = __ldg(reinterpret_cast<float4 const*>(k_ptr) + j);
                    dot = fmaf(a.x, b.x, dot); dot = fmaf(a.y, b.y, dot);
                    dot = fmaf(a.z, b.z, dot); dot = fmaf(a.w, b.w, dot);
                }
                int const cy = cid / tw, cx = cid - cy * tw;
                float const dy = static_cast<float>(cy - qy), dx = static_cast<float>(cx - qx);
                float const dist = sqrtf(dy * dy + dx * dx + 1e-12f) * (1.f / 16.f);
                sc = fmaf(-0.04f, dist, dot);
            }
            bool const ok = sc > -1e29f;
            int pos = 0;
            #pragma unroll
            for (int j = 0; j < nc; ++j) {
                float const sj = __shfl_sync(0xffffffffu, sc, j);
                int const ij = __shfl_sync(0xffffffffu, cid, j);
                pos += iet_lex_better(sj, ij, sc, cid);
            }
            unsigned const count = __popc(__ballot_sync(0xffffffffu, ok));
            int const rank = (ok && pos < 3) ? (pos + 1) : (lane == 0 ? 0 : -1);
            if (rank > 0) sm_tids[rank] = cid;
            if (lane == 0 || (lane > static_cast<int>(count) && lane < 4)) sm_tids[lane] = q_tile;
            __syncwarp();
            if (lane < 4 && ids_out != nullptr) ids_out[tid_base + lane] = sm_tids[lane];
        } else {
            if (lane < 4) sm_tids[lane] = __ldg(ids_in + tid_base + lane);
        }
        __syncwarp();
        if (lane < 4) {
            int const id = sm_tids[lane];
            int const ky = id / tw, kx = id - ky * tw;
            sm_ky[lane] = ky * 16;
            sm_kx[lane] = kx * 16;
        }
        if (lane < 16) {
            set_rotation(lane >> 2, lane & 3, sm_tids[lane >> 2]);
        }
    } else {
        __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
        unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
        bool const q_whole = ((qy * 16 + 16) <= H) && ((qx * 16 + 16) <= W);
        int const q_base_mp = (qy * 16) * W + (qx * 16);
        for (int i = tid - 32; i < BM * 4; i += (NTHREADS - 32)) {
            int const rr = i >> 2, c = i & 3;
            int const mp = q_whole
                ? (q_base_mp + (rr >> 4) * W + (rr & 15))
                : (fr_mirror_idx_pad(qy * 16 + (rr >> 4), H, 0, pb) * W + fr_mirror_idx_pad(qx * 16 + (rr & 15), W, 0, pr));
            uint4 x = (c == 3)
                ? __ldg(reinterpret_cast<uint4 const*>(pq_loc + (fhead * 256 + rr) * 8))
                : __ldg(reinterpret_cast<uint4 const*>(qkvg + static_cast<size_t>(mp) * 448u + ghead * 24 + c * 8));
            if constexpr (HALF_QK) {
                x.x = mul_f16x2(x.x, sc_u); x.y = mul_f16x2(x.y, sc_u);
                x.z = mul_f16x2(x.z, sc_u); x.w = mul_f16x2(x.w, sc_u);
            }
            *reinterpret_cast<uint4*>(&qs[rr][swz32_v2(rr, c) * 8]) = x;
        }
    }
    __syncthreads();

    auto stage = [&](int iter_idx, int slot) FR_ANY_LAMBDA_INLINE {
        int const kt = iter_idx >> 2;
        int const slab = iter_idx & 3;
        int const ky0 = sm_ky[kt], kx0 = sm_kx[kt];
        bool const k_whole = ((ky0 + 16) <= H) && ((kx0 + 16) <= W);
        if (tid < 256) {
            int const u = tid, r = u >> 2, c = u & 3;
            int const loc_k = slab * 64 + r;
            int const dy = loc_k >> 4, dx = loc_k & 15;
            int const mp = k_whole
                ? ((ky0 + dy) * W + (kx0 + dx))
                : (fr_mirror_idx_pad(ky0 + dy, H, 0, pb) * W + fr_mirror_idx_pad(kx0 + dx, W, 0, pr));
            cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8],
                        qkvg + static_cast<size_t>(mp) * 448u + 192 + ghead * 32 + c * 8);
        }
        if (tid < 192) {
            int const c = tid >> 6, r = tid & 63;
            int const loc_k = slab * 64 + r;
            int const dy = loc_k >> 4, dx = loc_k & 15;
            int const mp = k_whole
                ? ((ky0 + dy) * W + (kx0 + dx))
                : (fr_mirror_idx_pad(ky0 + dy, H, 0, pb) * W + fr_mirror_idx_pad(kx0 + dx, W, 0, pr));
            cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8],
                        qkvg + static_cast<size_t>(mp) * 448u + 96 + ghead * 24 + c * 8);
        } else if (tid < 256) {
            int const r = tid - 192;
            int const loc_k = slab * 64 + r;
            float const* pk_p = pk_loc + (fhead * 256 + loc_k) * 8;
            float4 const cl4 = __ldg(reinterpret_cast<float4 const*>(pk_p + 0));
            float4 const sl4 = __ldg(reinterpret_cast<float4 const*>(pk_p + 4));
            store_pos_k(slot, r, kt, cl4, sl4);
        }
        cp_async_commit();
    };

    stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    size_t const tile_base = (static_cast<size_t>(fhead) * nt + q_tile) * 256u;

    if constexpr (HALF_QK) {
        float smass0[2] = {}, smass1[2] = {};
        unsigned maxlog_h[2] = {0xfbfffbffu, 0xfbfffbffu};
        float denom0[2] = {}, denom1[2] = {}, acc[2][4][4] = {};

        #pragma unroll 1
        for (int iter = 0; iter < N / BN; ++iter) {
            int const cur_st = iter & 1;
            unsigned sh0[2][NJ] = {}, sh1[2][NJ] = {};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                #pragma unroll
                for (int num = 0; num < 2; ++num) {
                    unsigned q0, q1, q2, q3;
                    int const qrr = (warp + 8 * num) * 16 + (lane & 15);
                    ldmatrix_x4(q0, q1, q2, q3, &qs[qrr][swz32_v2(qrr, kh * 2 + (lane >> 4)) * 8]);
                    #pragma unroll
                    for (int nj2 = 0; nj2 < NJ / 2; ++nj2) {
                        unsigned k0, k1, k2, k3;
                        int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
                        ldmatrix_x4(k0, k1, k2, k3, &kv[cur_st][0][kr][8 * swz32_v2(kr, kh * 2 + ((lane >> 3) & 1))]);
                        mma_m16n8k16_f16(sh0[num][nj2 * 2 + 0], sh1[num][nj2 * 2 + 0], q0, q1, q2, q3, k0, k1, sh0[num][nj2 * 2 + 0], sh1[num][nj2 * 2 + 0]);
                        mma_m16n8k16_f16(sh0[num][nj2 * 2 + 1], sh1[num][nj2 * 2 + 1], q0, q1, q2, q3, k2, k3, sh0[num][nj2 * 2 + 1], sh1[num][nj2 * 2 + 1]);
                    }
                }
                if (kh == 0 && iter + 1 < N / BN) stage(iter + 1, cur_st ^ 1);
            }

            #pragma unroll
            for (int num = 0; num < 2; ++num) {
                unsigned m0_h = 0xfbfffbffu, m1_h = 0xfbfffbffu;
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
                float corr0 = 1.f, corr1 = 1.f;
                if (!same_m) {
                    float2 const old_f = __half22float2(h2bits(maxlog_h[num]));
                    float2 const new_f = __half22float2(h2bits(new_m));
                    corr0 = exp2f(old_f.x - new_f.x);
                    corr1 = exp2f(old_f.y - new_f.y);
                    maxlog_h[num] = new_m;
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
                    float2 const u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                    float2 const v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                    acc[num][vj][0] = fmaf(acc[num][vj][0], corr0, u.x); acc[num][vj][1] = fmaf(acc[num][vj][1], corr0, u.y);
                    acc[num][vj][2] = fmaf(acc[num][vj][2], corr1, v.x); acc[num][vj][3] = fmaf(acc[num][vj][3], corr1, v.y);
                }
                float2 const sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
                float sum0 = sf0.x + sf0.y, sum1 = sf1.x + sf1.y;
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
                denom0[num] = fmaf(denom0[num], corr0, sum0); denom1[num] = fmaf(denom1[num], corr1, sum1);
                if constexpr (IS_SEED) {
                    int const kt = iter >> 2;
                    if (kt == t4) {
                        smass0[num] = fmaf(smass0[num], corr0, sum0);
                        smass1[num] = fmaf(smass1[num], corr1, sum1);
                    } else if (kt > t4) {
                        smass0[num] *= corr0;
                        smass1[num] *= corr1;
                    }
                }
            }
            if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
        }

        #pragma unroll
        for (int num = 0; num < 2; ++num) {
            int const r0 = (warp + 8 * num) * 16 + (lane >> 2);
            int const r1 = r0 + 8;
            float const inv0 = 1.0f / denom0[num], inv1 = 1.0f / denom1[num];
            unsigned o0[4], o1[4];
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                __half2 const h0 = __floats2half2_rn(acc[num][vj][0] * inv0, acc[num][vj][1] * inv0);
                __half2 const h1 = __floats2half2_rn(acc[num][vj][2] * inv1, acc[num][vj][3] * inv1);
                o0[vj] = *reinterpret_cast<unsigned const*>(&h0);
                o1[vj] = *reinterpret_cast<unsigned const*>(&h1);
            }
            *reinterpret_cast<uint4*>(out + (tile_base + r0) * 32u + t4 * 8) = quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4);
            *reinterpret_cast<uint4*>(out + (tile_base + r1) * 32u + t4 * 8) = quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4);
            if constexpr (IS_SEED) {
                tsum[t4][r0] = smass0[num] * inv0;
                tsum[t4][r1] = smass1[num] * inv1;
            }
        }
    } else {
        float max0 = -1e30f, max1 = -1e30f, denom0 = 0.f, denom1 = 0.f;
        float smass0 = 0.f, smass1 = 0.f;
        float acc[4][4] = {};

        #pragma unroll 1
        for (int iter = 0; iter < N / BN; ++iter) {
            int const cur_st = iter & 1;
            if (iter + 1 < N / BN) stage(iter + 1, cur_st ^ 1);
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
            float const mn0 = fmaxf(max0, m0), mn1 = fmaxf(max1, m1);
            float const corr0 = exp2f(max0 - mn0), corr1 = exp2f(max1 - mn1);
            max0 = mn0; max1 = mn1;
            unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
            float sum0 = 0.f, sum1 = 0.f;
            #pragma unroll
            for (int kk = 0; kk < NKK; ++kk) {
                float const p00 = exp2f(sr0[kk * 4 + 0] - mn0), p01 = exp2f(sr0[kk * 4 + 1] - mn0);
                float const p02 = exp2f(sr0[kk * 4 + 2] - mn0), p03 = exp2f(sr0[kk * 4 + 3] - mn0);
                float const p10 = exp2f(sr1[kk * 4 + 0] - mn1), p11 = exp2f(sr1[kk * 4 + 1] - mn1);
                float const p12 = exp2f(sr1[kk * 4 + 2] - mn1), p13 = exp2f(sr1[kk * 4 + 3] - mn1);
                sum0 += (p00 + p01) + (p02 + p03);
                sum1 += (p10 + p11) + (p12 + p13);
                __half2 const h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
                __half2 const h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
                unsigned const a0 = *reinterpret_cast<unsigned const*>(&h0), a1 = *reinterpret_cast<unsigned const*>(&h1);
                unsigned const a2 = *reinterpret_cast<unsigned const*>(&h2), a3 = *reinterpret_cast<unsigned const*>(&h3);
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
                float2 const u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                float2 const v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                acc[vj][0] = fmaf(acc[vj][0], corr0, u.x); acc[vj][1] = fmaf(acc[vj][1], corr0, u.y);
                acc[vj][2] = fmaf(acc[vj][2], corr1, v.x); acc[vj][3] = fmaf(acc[vj][3], corr1, v.y);
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            denom0 = fmaf(denom0, corr0, sum0); denom1 = fmaf(denom1, corr1, sum1);
            if constexpr (IS_SEED) {
                int const kt = iter >> 2;
                if (kt == t4) {
                    smass0 = fmaf(smass0, corr0, sum0);
                    smass1 = fmaf(smass1, corr1, sum1);
                } else if (kt > t4) {
                    smass0 *= corr0;
                    smass1 *= corr1;
                }
            }
            if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
        }

        int const r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
        float const inv0 = 1.0f / denom0, inv1 = 1.0f / denom1;
        unsigned o0[4], o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 const h0 = __floats2half2_rn(acc[vj][0] * inv0, acc[vj][1] * inv0);
            __half2 const h1 = __floats2half2_rn(acc[vj][2] * inv1, acc[vj][3] * inv1);
            o0[vj] = *reinterpret_cast<unsigned const*>(&h0);
            o1[vj] = *reinterpret_cast<unsigned const*>(&h1);
        }
        *reinterpret_cast<uint4*>(out + (tile_base + r0) * 32u + t4 * 8) = quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4);
        *reinterpret_cast<uint4*>(out + (tile_base + r1) * 32u + t4 * 8) = quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4);
        if constexpr (IS_SEED) {
            tsum[t4][r0] = smass0 * inv0;
            tsum[t4][r1] = smass1 * inv1;
        }
    }

    if constexpr (IS_SEED) {
        __syncthreads();
        if (warp < 4) {
            float tot = 0.f;
            #pragma unroll
            for (int r = lane; r < 256; r += 32) tot += tsum[warp][r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
            if (lane == 0) seed_mass_out[tid_base + warp] = tot * (1.0f / 256.0f);
        }
    }
}

class IetAttentionPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t mode_{0}, n_near_{2}, half_qk_{1}, emit_ids_{1};
    PluginField f_[4];
    PluginFieldCollection fc_{4, f_};
    void init_f() noexcept {
        f_[0] = {"mode",     &mode_,     PluginFieldType::kINT32, 1};
        f_[1] = {"n_near",   &n_near_,   PluginFieldType::kINT32, 1};
        f_[2] = {"half_qk",  &half_qk_,  PluginFieldType::kINT32, 1};
        f_[3] = {"emit_ids", &emit_ids_, PluginFieldType::kINT32, 1};
    }
    int32_t req_inputs() const noexcept { return (mode_ == 0) ? 4 : (mode_ == 1 ? 6 : 5); }
public:
    IetAttentionPlugin(int32_t md = 0, int32_t nn = 2, int32_t hq = 1, int32_t em = 1)
        : mode_(md), n_near_(nn), half_qk_(hq), emit_ids_(em) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) IetAttentionPlugin(mode_, n_near_, half_qk_, emit_ids_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyIetAttention"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getNbOutputs() const noexcept override {
        if (mode_ == 0) return 3;
        if (mode_ == 1) return emit_ids_ ? 2 : 1;
        return 1;
    }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || ni != req_inputs() || no != getNbOutputs()) return 1;
        out[0] = DataType::kHALF;
        if (mode_ == 0) {
            out[1] = DataType::kINT32;
            out[2] = DataType::kFLOAT;
        } else if (mode_ == 1 && emit_ids_) {
            out[1] = DataType::kINT32;
        }
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t,
                            DimsExprs* out, int32_t no, IExprBuilder& eb) noexcept override {
        if (!in || !out || ni != req_inputs() || no != getNbOutputs()) return 1;
        int const nf = 4 - n_near_;
        auto const* th_e = eb.operation(DimensionOperation::kCEIL_DIV, *in[0].d[1], *eb.constant(16));
        auto const* tw_e = eb.operation(DimensionOperation::kCEIL_DIV, *in[0].d[2], *eb.constant(16));
        auto const* nt_e = eb.operation(DimensionOperation::kPROD, *th_e, *tw_e);
        out[0].nbDims = 4;
        out[0].d[0] = eb.constant(nf);
        out[0].d[1] = nt_e;
        out[0].d[2] = eb.constant(256);
        out[0].d[3] = eb.constant(32);
        if (mode_ == 0 || (mode_ == 1 && emit_ids_)) {
            out[1].nbDims = 3;
            out[1].d[0] = eb.constant(nf);
            out[1].d[1] = nt_e;
            out[1].d[2] = eb.constant(4);
            if (mode_ == 0) {
                out[2].nbDims = 3;
                out[2].d[0] = eb.constant(nf);
                out[2].d[1] = nt_e;
                out[2].d[2] = eb.constant(4);
            }
        }
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != req_inputs() || no != getNbOutputs() || p < 0 || p >= ni + no) return false;
        if (io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p < ni) {
            if (p == 0 || p == 1) return io[p].desc.type == DataType::kHALF;
            if (p == 2 || p == 3) return io[p].desc.type == DataType::kFLOAT;
            if (p == 4) return io[p].desc.type == DataType::kINT32;
            if (p == 5) return io[p].desc.type == DataType::kFLOAT;
            return false;
        }
        int const op = p - ni;
        if (op == 0) return io[p].desc.type == DataType::kHALF;
        if (op == 1) return io[p].desc.type == DataType::kINT32;
        if (op == 2) return io[p].desc.type == DataType::kFLOAT;
        return false;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != req_inputs() || no != getNbOutputs()) return 1;
        if (mode_ < 0 || mode_ > 2 || n_near_ < 1 || n_near_ > 3 || (mode_ == 0 && !emit_ids_)) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[3] == 448) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        if (mode_ == 2) return 0;
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const max_nt = static_cast<size_t>((maxH + 15) / 16) * static_cast<size_t>((maxW + 15) / 16);
        size_t const nf = static_cast<size_t>(4 - n_near_);
        return align256(2u * nf * max_nt * 24u * sizeof(float));
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        cudaFuncSetAttribute(iet_any_far_kernel<0, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(iet_any_far_kernel<1, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(iet_any_far_kernel<2, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(iet_any_far_kernel<0, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(iet_any_far_kernel<1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(iet_any_far_kernel<2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[1]);
        int const W = static_cast<int>(inDesc[0].dims.d[2]);
        int const th = (H + 15) / 16, tw = (W + 15) / 16;
        int const nt = th * tw;
        int const nf = 4 - n_near_;
        if (mode_ != 2 && !workspace) return 1;

        auto const* qkvg   = static_cast<__half const*>(in[0]);
        auto const* pq_loc = static_cast<__half const*>(in[1]);
        auto const* pk_loc = static_cast<float const*>(in[2]);
        auto const* freq   = static_cast<float const*>(in[3]);
        auto* o_far        = static_cast<__half*>(out[0]);

        float* dq = (mode_ != 2) ? static_cast<float*>(workspace) : nullptr;
        float* dk = (mode_ != 2) ? (dq + static_cast<size_t>(nf) * nt * 24u) : nullptr;
        if (mode_ != 2) {
            iet_any_pool_desc_kernel<<<dim3(nt, nf, 1), 256, 0, stream>>>(
                qkvg, dq, dk, H, W, th, tw, n_near_);
        }

        dim3 const grid(nt, nf, 1);
        int const bs = half_qk_ ? 256 : 512;
        if (mode_ == 0) {
            auto* ids_o  = static_cast<int32_t*>(out[1]);
            auto* mass_o = static_cast<float*>(out[2]);
            if (half_qk_) iet_any_far_kernel<0, true> <<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, dq, dk, nullptr, nullptr, ids_o, mass_o, o_far, H, W, th, tw, n_near_);
            else          iet_any_far_kernel<0, false><<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, dq, dk, nullptr, nullptr, ids_o, mass_o, o_far, H, W, th, tw, n_near_);
        } else if (mode_ == 1) {
            auto const* s_ids  = static_cast<int32_t const*>(in[4]);
            auto const* s_mass = static_cast<float const*>(in[5]);
            auto* ids_o        = emit_ids_ ? static_cast<int32_t*>(out[1]) : nullptr;
            if (half_qk_) iet_any_far_kernel<1, true> <<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, dq, dk, s_ids, s_mass, ids_o, nullptr, o_far, H, W, th, tw, n_near_);
            else          iet_any_far_kernel<1, false><<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, dq, dk, s_ids, s_mass, ids_o, nullptr, o_far, H, W, th, tw, n_near_);
        } else {
            auto const* r_ids = static_cast<int32_t const*>(in[4]);
            if (half_qk_) iet_any_far_kernel<2, true> <<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, nullptr, nullptr, r_ids, nullptr, nullptr, nullptr, o_far, H, W, th, tw, n_near_);
            else          iet_any_far_kernel<2, false><<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, nullptr, nullptr, r_ids, nullptr, nullptr, nullptr, o_far, H, W, th, tw, n_near_);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class IetAttentionCreator final : public IPluginCreatorV3One {
    PluginField f_[4];
    PluginFieldCollection fc_{4, f_};
public:
    IetAttentionCreator() {
        f_[0] = {"mode",     nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"n_near",   nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"half_qk",  nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"emit_ids", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_AnyIetAttention"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t md = 0, nn = 2, hq = 1, em = 1;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t const v = *static_cast<int32_t const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "mode")) md = v;
                else if (!std::strcmp(fc->fields[i].name, "n_near")) nn = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) hq = v;
                else if (!std::strcmp(fc->fields[i].name, "emit_ids")) em = v;
            }
        }
        return new (std::nothrow) IetAttentionPlugin(md, nn, hq, em);
    }
};

// =========================================================================================
// PLUGIN 14: FR_AnyLumaGuard (Exact IEEE FP32 Arbitrary-Size LumaGuard for FlashRelayDenoise)
// =========================================================================================

namespace lg_any {

constexpr int LG_W = 32, LG_H = 8, LG_T = LG_W * LG_H;

struct LgPtrs {
    float *h, *band, *mean, *diff[4], *stats[5], *variance, *repeat[21], *gate, *grain, *grid[5], *clean;
};

static inline LgPtrs make_lg_ptrs(float* base, size_t S) noexcept {
    LgPtrs p{};
    p.h        = base + 0u * S;
    p.band     = base + 1u * S;
    p.mean     = base + 2u * S;
    for (int i = 0; i < 4;  ++i) p.diff[i]   = base + (3u  + i) * S;
    for (int i = 0; i < 5;  ++i) p.stats[i]  = base + (7u  + i) * S;
    p.variance = base + 12u * S;
    for (int i = 0; i < 21; ++i) p.repeat[i] = base + (13u + i) * S;
    p.gate     = base + 34u * S;
    p.grain    = base + 35u * S;
    for (int i = 0; i < 5;  ++i) p.grid[i]   = base + (36u + i) * S;
    p.clean    = base + 41u * S; // 4 * S floats -> 45 * S total
    return p;
}

__device__ __forceinline__ float lg_sq(float x) { return x * x; }

__device__ __forceinline__ int lg_mirror(int x, int n) {
    int const m = 2 * n - 2;
    int j = x % m;
    if (j < 0) j += m;
    return (n - 1) - abs(j - (n - 1));
}

__device__ __forceinline__ float lg_luma(float const* p, size_t plane, size_t idx) {
    return (p[idx] * .299f + p[idx + plane] * .587f + p[idx + 2u * plane] * .114f) * 255.f;
}

__device__ __forceinline__ float2 lg_cubic(float a, float b, float c, float d, float e) {
    return make_float2((-9.f * a + 67.f * b + 225.f * c - 27.f * d) * (1.f / 256.f),
                       (-27.f * b + 225.f * c + 67.f * d - 9.f * e) * (1.f / 256.f));
}

__global__ __launch_bounds__(256, 4)
void lg_prepare(float const* __restrict__ in, float const* __restrict__ raw, LgPtrs p, int H_lr, int W_lr) {
    __shared__ float tile[LG_H + 4][LG_W + 4];
    int const x = threadIdx.x, y = threadIdx.y, u = LG_W * blockIdx.x, v = LG_H * blockIdx.y;
    size_t const S = static_cast<size_t>(H_lr) * W_lr;
    for (int j = y * LG_W + x; j < (LG_H + 4) * (LG_W + 4); j += LG_T) {
        int const a = j % (LG_W + 4), b = j / (LG_W + 4);
        int const ky = min(H_lr - 1, max(0, v + b - 2));
        int const kx = min(W_lr - 1, max(0, u + a - 2));
        tile[b][a] = lg_luma(in, S, static_cast<size_t>(ky) * W_lr + kx);
    }
    __syncthreads();
    int const X = u + x, Y = v + y;
    if (X >= W_lr || Y >= H_lr) return;
    size_t const i = static_cast<size_t>(Y) * W_lr + X;
    int const xm = X ? (x + 1) : (x + 3), xp = (X == W_lr - 1) ? (x + 1) : (x + 3);
    int const ym = Y ? (y + 1) : (y + 3), yp = (Y == H_lr - 1) ? (y + 1) : (y + 3);
    float const a = tile[ym][xm],    b = tile[ym][x + 2],    c = tile[ym][xp];
    float const d = tile[y + 2][xm], e = tile[y + 2][x + 2], f = tile[y + 2][xp];
    float const g = tile[yp][xm],    k = tile[yp][x + 2],    l = tile[yp][xp];
    float const dx = ((c - a) + 2.f * (f - d) + (l - g)) * .125f;
    float const dy = ((g - a) + 2.f * (k - b) + (l - c)) * .125f;
    float const h  = e - ((a + 2.f * b + c) + 2.f * (d + 2.f * e + f) + (g + 2.f * k + l)) * .0625f;
    p.h[i] = h;
    p.band[i] = h * rsqrtf(1.f + h * h / 81.f);
    p.stats[0][i] = dx * dx;
    p.stats[1][i] = dy * dy;
    p.stats[2][i] = dx * dy;
    p.stats[3][i] = h * h;
    float2 r[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        float const* row = tile[y + j] + x;
        r[j] = lg_cubic(row[0], row[1], row[2], row[3], row[4]);
    }
    float2 const left  = lg_cubic(r[0].x, r[1].x, r[2].x, r[3].x, r[4].x);
    float2 const right = lg_cubic(r[0].y, r[1].y, r[2].y, r[3].y, r[4].y);
    int const W_hr = 2 * W_lr;
    size_t const j = static_cast<size_t>(2 * Y) * W_hr + (2 * X);
    size_t const S_hr = 4u * S;
    float const d0 = lg_luma(raw, S_hr, j)            - left.x;
    float const d1 = lg_luma(raw, S_hr, j + 1u)       - right.x;
    float const d2 = lg_luma(raw, S_hr, j + W_hr)     - left.y;
    float const d3 = lg_luma(raw, S_hr, j + W_hr + 1) - right.y;
    p.diff[0][i] = d0; p.diff[1][i] = d1; p.diff[2][i] = d2; p.diff[3][i] = d3;
    p.mean[i] = (d0 + d1 + d2 + d3) * .25f;
}

template <int R, int Step>
__device__ __forceinline__ float lg_blur1(float const* x) {
    float const a = x[-Step] + x[Step];
    if constexpr (R == 1) return .25f * (2.f * x[0] + a);
    float const b = x[-2 * Step] + x[2 * Step];
    if constexpr (R == 2) return (6.f * x[0] + 4.f * a + b) * (1.f / 16.f);
    float const c = x[-3 * Step] + x[3 * Step];
    if constexpr (R == 3) return (20.f * x[0] + 15.f * a + 6.f * b + c) * (1.f / 64.f);
    return (70.f * x[0] + 56.f * a + 28.f * b + 8.f * c + x[-4 * Step] + x[4 * Step]) * (1.f / 256.f);
}

template <int R, int Step = 1>
__device__ __forceinline__ float lg_blur2(float const* src, int H_d, int W_d) {
    constexpr int Pad = R * Step, P = LG_W + 2 * Pad, Rows = LG_H + 2 * Pad;
    __shared__ float a[Rows][P], b[Rows * LG_W];
    int const x = threadIdx.x, y = threadIdx.y;
    int const u = LG_W * blockIdx.x, v = LG_H * blockIdx.y;
    __syncthreads();
    for (int j = y * LG_W + x; j < Rows * P; j += LG_T) {
        int const xx = j % P, yy = j / P;
        a[yy][xx] = src[static_cast<size_t>(lg_mirror(v + yy - Pad, H_d)) * W_d + lg_mirror(u + xx - Pad, W_d)];
    }
    __syncthreads();
    #pragma unroll
    for (int j = y; j < Rows; j += LG_H) b[j * LG_W + x] = lg_blur1<R, Step>(a[j] + x + Pad);
    __syncthreads();
    return lg_blur1<R, LG_W * Step>(b + (y + Pad) * LG_W + x);
}

__global__ __launch_bounds__(256, 4)
void lg_carrier(LgPtrs p, int H_lr, int W_lr) {
    float const c4 = lg_sq(lg_blur2<3, 2>(p.h, H_lr, W_lr));
    float const vr = lg_blur2<2>(p.stats[3], H_lr, W_lr);
    int const X = LG_W * blockIdx.x + threadIdx.x, Y = LG_H * blockIdx.y + threadIdx.y;
    if (X < W_lr && Y < H_lr) {
        size_t const i = static_cast<size_t>(Y) * W_lr + X;
        p.stats[4][i] = c4;
        p.variance[i] = vr;
    }
}

__global__ __launch_bounds__(256, 2)
void lg_correlation(LgPtrs p, int H_lr, int W_lr) {
    constexpr int B = 2 * LG_H, R = 6, A = R + 3, K = 2 * R + 1;
    __shared__ float ink[B + 2 * A][LG_W + 2 * A], prod[B + 2 * R][LG_W + 2 * R], tmp[B + 2 * R][LG_W];
    int const x = threadIdx.x, y = threadIdx.y, u = LG_W * blockIdx.x, v = B * blockIdx.y;
    int const s = blockIdx.z, r = (s > 4) ? 3 : 2, dir = (s + 3) % 4;
    int dy = (dir == 1) ? 0 : r, dx = (dir == 0) ? 0 : ((dir == 3) ? -r : r);
    if (s > 8) {
        int const a = (s <= 12) ? 2 : 3, b = (s <= 16) ? 1 : 2;
        dy = (dir & 1) ? b : ((dir == 0) ? a : -a);
        dx = (dir & 1) ? ((dir == 1) ? a : -a) : b;
    }
    for (int j = y * LG_W + x; j < (B + 2 * A) * (LG_W + 2 * A); j += LG_T) {
        int const a = j % (LG_W + 2 * A), b = j / (LG_W + 2 * A);
        ink[b][a] = p.band[static_cast<size_t>(lg_mirror(v + b - A, H_lr)) * W_lr + lg_mirror(u + a - A, W_lr)];
    }
    __syncthreads();
    for (int j = y * LG_W + x; j < (B + 2 * R) * (LG_W + 2 * R); j += LG_T) {
        int const a = j % (LG_W + 2 * R), b = j / (LG_W + 2 * R);
        int const mx = lg_mirror(u + a - R, W_lr), my = lg_mirror(v + b - R, H_lr);
        int const cx = mx - u + A, cy = my - v + A;
        if (cx >= 3 && cx < LG_W + 2 * A - 3 && cy >= 3 && cy < B + 2 * A - 3) {
            float const t = ink[cy][cx];
            prod[b][a] = s ? (.5f * t * (ink[cy + dy][cx + dx] + ink[cy - dy][cx - dx])) : (t * t);
        } else {
            float const t = __ldg(p.band + static_cast<size_t>(my) * W_lr + mx);
            if (!s) {
                prod[b][a] = t * t;
            } else {
                float const p1 = __ldg(p.band + static_cast<size_t>(lg_mirror(my + dy, H_lr)) * W_lr + lg_mirror(mx + dx, W_lr));
                float const p2 = __ldg(p.band + static_cast<size_t>(lg_mirror(my - dy, H_lr)) * W_lr + lg_mirror(mx - dx, W_lr));
                prod[b][a] = .5f * t * (p1 + p2);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = y; j < B + 2 * R; j += LG_H) {
        float sum = 0.f;
        #pragma unroll
        for (int a = 0; a < K; ++a) sum += prod[j][x + a];
        tmp[j][x] = sum / static_cast<float>(K);
    }
    __syncthreads();
    #pragma unroll
    for (int j = y; j < B; j += LG_H) {
        float sum = 0.f;
        #pragma unroll
        for (int b = 0; b < K; ++b) sum += tmp[j + b][x];
        if (u + x < W_lr && v + j < H_lr) {
            p.repeat[s][static_cast<size_t>(v + j) * W_lr + u + x] = sum / static_cast<float>(K);
        }
    }
}

__device__ __forceinline__ float lg_density(float const* h, int H_lr, int W_lr) {
    __shared__ float a[LG_H + 6][LG_W + 6];
    int const x = threadIdx.x, y = threadIdx.y, u = LG_W * blockIdx.x, v = LG_H * blockIdx.y;
    __syncthreads();
    for (int j = y * LG_W + x; j < (LG_H + 6) * (LG_W + 6); j += LG_T) {
        int const xx = j % (LG_W + 6), yy = j / (LG_W + 6);
        a[yy][xx] = h[static_cast<size_t>(lg_mirror(v + yy - 3, H_lr)) * W_lr + lg_mirror(u + xx - 3, W_lr)];
    }
    __syncthreads();
    float ab = 0.f, ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        float s = 0.f, q = 0.f;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            float const f = a[y + j][x + k];
            s += fabsf(f); q += f * f;
        }
        ab += s / 7.f; ss += q / 7.f;
    }
    return __saturatef((lg_sq(ab / 7.f) / (ss / 7.f + .05f) - .28f) / .23f);
}

__global__ __launch_bounds__(256, 4)
void lg_guide(LgPtrs p, int H_lr, int W_lr) {
    float const xx = lg_blur2<2>(p.stats[0], H_lr, W_lr);
    float const yy = lg_blur2<2>(p.stats[1], H_lr, W_lr);
    float const xy = lg_blur2<2>(p.stats[2], H_lr, W_lr);
    float const power = lg_blur2<2>(p.stats[4], H_lr, W_lr);
    float const var_blur = lg_blur2<2>(p.variance, H_lr, W_lr);
    float const den = lg_density(p.h, H_lr, W_lr);
    float const dc = lg_blur2<1>(p.mean, H_lr, W_lr);

    int const X = LG_W * blockIdx.x + threadIdx.x, Y = LG_H * blockIdx.y + threadIdx.y;
    if (X >= W_lr || Y >= H_lr) return;
    size_t const i = static_cast<size_t>(Y) * W_lr + X;

    float const var = p.variance[i], edge = xx + yy;
    float const dir = (lg_sq(xx - yy) + 4.f * lg_sq(xy)) / lg_sq(edge + 2.25f);
    float const witness = power / (var_blur + .18f);
    float const ink = lg_sq(__saturatef((.98f - .96f * witness) / .83f));
    float sum = 0.f;
    #pragma unroll
    for (int k = 1; k <= 8; ++k) sum += lg_sq(p.repeat[k][i]);
    float const r0 = p.repeat[0][i];
    float const rho = (sum * .125f) / lg_sq(r0 + .55f);
    float const gate = rsqrtf((1.f + lg_sq((edge + .06f * var) / 290.f)) * (1.f + .8f * dir));
    p.gate[i] = gate * ink / (1.f + lg_sq(rho / .115f));
    float const ex = (fmaxf(edge - .5f * var, 0.f) + .13f * var) / (25.f + .12f * var);
    #pragma unroll
    for (int k = 9; k <= 20; ++k) sum += lg_sq(p.repeat[k][i]);
    float const t = (sum * .05f) / lg_sq(r0 + .23f) / .012f;
    p.grain[i] = den / ((1.f + lg_sq(ex)) * (1.f + 1.35f * dir)) / (1.f + t * t * t);

    float const f = (edge + .05f * var) / 145.f;
    float const w = lg_sq(1.f / ((1.f + f * sqrtf(f)) * (1.f + dir)));
    float signal[4], energy = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        signal[j] = p.diff[j][i] - dc;
        energy += lg_sq(signal[j]);
    }
    float const weight = w * rsqrtf(1.f + energy * (1.f / 256.f));
    p.grid[0][i] = weight;
    #pragma unroll
    for (int j = 0; j < 4; ++j) p.grid[j + 1][i] = weight * signal[j];
}

__device__ __forceinline__ float lg_up(float const* a, int x, int y, int H_lr, int W_lr) {
    int const x0 = min(W_lr - 1, x / 2), y0 = min(H_lr - 1, y / 2);
    int const x1 = min(W_lr - 1, max(0, x0 + 2 * (x & 1) - 1));
    int const y1 = min(H_lr - 1, max(0, y0 + 2 * (y & 1) - 1));
    return (3.f * (3.f * a[static_cast<size_t>(y0) * W_lr + x0] + a[static_cast<size_t>(y0) * W_lr + x1]) +
            (3.f * a[static_cast<size_t>(y1) * W_lr + x0] + a[static_cast<size_t>(y1) * W_lr + x1])) * .0625f;
}

__global__ __launch_bounds__(256, 4)
void lg_subtract_grid(float const* __restrict__ rgb, float const* __restrict__ strength, LgPtrs p, int H_lr, int W_lr) {
    float const g0 = lg_blur2<4, 2>(p.grid[0], H_lr, W_lr);
    float est[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) est[j] = lg_blur2<4, 2>(p.grid[j + 1], H_lr, W_lr);

    int const X = LG_W * blockIdx.x + threadIdx.x, Y = LG_H * blockIdx.y + threadIdx.y;
    if (X >= W_lr || Y >= H_lr) return;
    int const x = X * 2, y = Y * 2;
    int const W_hr = 2 * W_lr;
    size_t const S_hr = 4u * static_cast<size_t>(H_lr) * W_lr;
    float const factor = (1.f + .125f * tanhf(strength[0])) / fmaxf(.1f, g0);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int const u = x + (j & 1), v = y + (j >> 1);
        size_t const i = static_cast<size_t>(v) * W_hr + u;
        p.clean[i] = lg_luma(rgb, S_hr, i) - est[j] * factor * lg_up(p.gate, u, v, H_lr, W_lr);
    }
}

__global__ __launch_bounds__(256, 4)
void lg_finish(float const* __restrict__ rgb, float const* __restrict__ strength, LgPtrs p, float* __restrict__ out, int H_lr, int W_lr) {
    int const H_hr = 2 * H_lr, W_hr = 2 * W_lr;
    float const b = lg_blur2<4>(p.clean, H_hr, W_hr);
    int const x = LG_W * blockIdx.x + threadIdx.x, y = LG_H * blockIdx.y + threadIdx.y;
    if (x >= W_hr || y >= H_hr) return;
    size_t const i = static_cast<size_t>(y) * W_hr + x;
    size_t const S_hr = static_cast<size_t>(H_hr) * W_hr;
    float const grain = lg_up(p.grain, x, y, H_lr, W_lr) * (.84f + .16f * tanhf(strength[1]));
    float const a = p.clean[i];
    float const t = (a + grain * (b - a) - lg_luma(rgb, S_hr, i)) * (1.f / 255.f);
    float const r = rgb[i], g = rgb[i + S_hr], z = rgb[i + 2u * S_hr];
    float const mn = fminf(r, fminf(g, z)), mx = fmaxf(r, fmaxf(g, z));
    float const d = (mn > 0.f && mx < 1.f) ? fmaxf(-mn, fminf(t, 1.f - mx)) : 0.f;
    out[i] = r + d; out[i + S_hr] = g + d; out[i + 2u * S_hr] = z + d;
}

}  // namespace lg_any

class LumaGuardPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) LumaGuardPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyLumaGuard"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 3) return 1;
        out[0] = DataType::kFLOAT;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != 1) return 1;
        out[0] = in[1];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        return io && ni == 3 && no == 1 && p >= 0 && p < 4 &&
               io[p].desc.type == DataType::kFLOAT && io[p].desc.format == TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 3 || no != 1) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[1] == 3 &&
                in[1].desc.dims.nbDims == 4 && in[1].desc.dims.d[1] == 3 &&
                in[2].desc.dims.nbDims == 1 && in[2].desc.dims.d[0] == 2) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int64_t const maxH = in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2];
        int64_t const maxW = in[0].max.d[3] > 0 ? in[0].max.d[3] : in[0].desc.dims.d[3];
        if (maxH <= 0 || maxW <= 0) return 0;
        return align256(45u * static_cast<size_t>(maxH) * static_cast<size_t>(maxW) * sizeof(float));
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const H_lr = static_cast<int>(inDesc[0].dims.d[2]);
        int const W_lr = static_cast<int>(inDesc[0].dims.d[3]);
        if (H_lr < 4 || W_lr < 4) return 1;
        size_t const S = static_cast<size_t>(H_lr) * W_lr;
        auto const p = lg_any::make_lg_ptrs(static_cast<float*>(workspace), S);
        auto const* image    = static_cast<float const*>(in[0]);
        auto const* rgb      = static_cast<float const*>(in[1]);
        auto const* strength = static_cast<float const*>(in[2]);
        auto* yo             = static_cast<float*>(out[0]);

        dim3 const block(lg_any::LG_W, lg_any::LG_H);
        dim3 const lr((W_lr + lg_any::LG_W - 1) / lg_any::LG_W, (H_lr + lg_any::LG_H - 1) / lg_any::LG_H);
        dim3 const corr_grid((W_lr + lg_any::LG_W - 1) / lg_any::LG_W, (H_lr + 2 * lg_any::LG_H - 1) / (2 * lg_any::LG_H), 21);
        dim3 const hr_grid((2 * W_lr + lg_any::LG_W - 1) / lg_any::LG_W, (2 * H_lr + lg_any::LG_H - 1) / lg_any::LG_H);

        lg_any::lg_prepare<<<lr, block, 0, stream>>>(image, rgb, p, H_lr, W_lr);
        lg_any::lg_carrier<<<lr, block, 0, stream>>>(p, H_lr, W_lr);
        lg_any::lg_correlation<<<corr_grid, block, 0, stream>>>(p, H_lr, W_lr);
        lg_any::lg_guide<<<lr, block, 0, stream>>>(p, H_lr, W_lr);
        lg_any::lg_subtract_grid<<<lr, block, 0, stream>>>(rgb, strength, p, H_lr, W_lr);
        lg_any::lg_finish<<<hr_grid, block, 0, stream>>>(rgb, strength, p, yo, H_lr, W_lr);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class LumaGuardCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyLumaGuard"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) LumaGuardPlugin();
    }
};

}  // namespace fr_any_v3

extern "C" FR_ANY_EXPORT IPluginCreatorInterface* const* getCreators(int32_t& nbCreators) {
    static fr_any_v3::StdBlockCreator      c1;
    static fr_any_v3::LnQkvgCreator        c2;
    static fr_any_v3::IetPostFFNCreator    c3;
    static fr_any_v3::StandaloneFFNCreator c4;
    static fr_any_v3::RegionalATDCreator   c5;
    static fr_any_v3::Haar32Creator        c6;
    static fr_any_v3::PlusFuse59Creator    c7;
    static fr_any_v3::OriginShiftCreator   c8;
    static fr_any_v3::PaNchwToNhwcCreator  c9;
    static fr_any_v3::EcaAddCreator        c10;
    static fr_any_v3::LayerNormCreator     c11;
    static fr_any_v3::SixDenseAddCreator   c12;
    static fr_any_v3::IetAttentionCreator  c13;
    static fr_any_v3::LumaGuardCreator     c14;
    static IPluginCreatorInterface* const list[] = {
        &c1, &c2, &c3, &c4, &c5, &c6, &c7, &c8, &c9, &c10, &c11, &c12, &c13, &c14
    };
    nbCreators = 14;
    return list;
}

extern "C" FR_ANY_EXPORT void setLoggerFinder(ILoggerFinder*) {}
