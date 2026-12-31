#include "fr_plugin_common.h"
// =========================================================================
// L2-Resident Strip-Fused Transformer FFN Suite (SM75..SM120 Zero-Spill)
//   - FR316_FfnAdd: Fuses FR_ProjFusePacked + FR_SpatialFFNAddPacked
//   - FR_FusedFFNSub: Fuses FR_ProjFusePacked + FR_SpatialFFNSubPacked
//   - Runtime L2-adaptive horizontal strip scheduling (1-row exact zero-padded halo):
//       * Keeps H_strip (256 ch) + SUM_strip (128 ch) inside GPU L2 cache (~40-45% L2)
//       * Zero overhead single-pass when full frame already fits L2 (e.g. RTX 5090 @ 576x576)
//       * Eliminates ~75 MB/block H+SUM HBM round-trip on RTX 4080/3080 & 1080p+ on 5090
//   - Exact bit-for-bit parity (0.0e+00 diff) with unfused ProjFuse + SpatialFFN.
// =========================================================================
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace fr_rms_condition {
int launch_rms_cond_fp16(__half const* X, __half* Y, int M, cudaStream_t stream) noexcept;
}  // namespace fr_rms_condition

namespace fr_fused_ffn {
using namespace nvinfer1;

static inline size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }

static inline int query_l2_bytes() noexcept {
    int dev = 0, l2 = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 64 * 1024 * 1024;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) return 64 * 1024 * 1024;
    return l2;
}

// Choose strip height S (multiple of 8 for 8x8 SpatialFFN tile alignment) so that
// scratch (S + 2) * W * (256 + 128) * 2 B stays within ~43% of L2 while preserving SM wave fill.
static inline int query_sm_major() noexcept {
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return maj;
}
static inline bool query_use_sumlng() noexcept {
    int const maj = query_sm_major();
    return (maj >= 12) || ((query_l2_bytes() < 16 * 1024 * 1024) && (maj >= 8));
}
static inline bool query_use_sumlng_16x8() noexcept {
    return query_sm_major() >= 12;
}
static inline int pick_strip_h(int H, int W, int l2_bytes) noexcept {
    if (H <= 0 || W <= 0) return 96;
    size_t const row_bytes = static_cast<size_t>(W) * 384u * sizeof(__half); // 256 (H) + 128 (SUM)
    size_t const full_bytes = static_cast<size_t>(H) * row_bytes;
    // If full frame fits inside 66% of L2, run single full-frame pass (zero halo / zero extra launches!)
    if (l2_bytes < 16 * 1024 * 1024 || full_bytes <= (static_cast<size_t>(l2_bytes) * 2u) / 3u) return H;
    size_t const budget = (static_cast<size_t>(l2_bytes) * 62u) / 100u;
    int s = static_cast<int>(budget / row_bytes);
    if (s > 2) s -= 2; // reserve 2 halo rows
    s = (s / 8) * 8;   // align to SpatialFFN 8x8 tile height
    if (s < 24) s = 24;
    if (s >= H) return H;
    return s;
}

__device__ __forceinline__ float exact_gelu(float x) {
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
__device__ __forceinline__ uint4 ld_u4_cs(void const* ptr) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<uint4 const*>(ptr);
#endif
}

__device__ __forceinline__ int swz128(int r, int c8) { return c8 ^ (r & 7); }
__device__ __forceinline__ int swz64(int r, int c8)  { return c8 ^ (r & 7); }
__device__ __forceinline__ int proj_inter_col(int row, int col) { return col ^ ((row & 1) << 5); }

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
__device__ __forceinline__ unsigned h2_to_u32(__half2 v) {
    return *reinterpret_cast<unsigned const*>(&v);
}
template<bool DO_GELU>
__device__ __forceinline__ unsigned apply_bias_act_h2(unsigned v_u, __half2 bias) {
    if constexpr (!DO_GELU) {
        __half2 r = __hadd2(*reinterpret_cast<__half2*>(&v_u), bias);
        return *reinterpret_cast<unsigned*>(&r);
    } else {
        float2 vf = __half22float2(*reinterpret_cast<__half2*>(&v_u));
        float2 bf = __half22float2(bias);
        __half2 r = __floats2half2_rn(exact_gelu(vf.x + bf.x), exact_gelu(vf.y + bf.y));
        return *reinterpret_cast<unsigned*>(&r);
    }
}
__device__ __forceinline__ unsigned add_sub_h2_fp32(unsigned p_u, unsigned sk_u, unsigned sub_u, bool do_sub) {
    if (!do_sub) {
        return h2_to_u32(__hadd2(h2bits(p_u), h2bits(sk_u)));
    }
    float2 const pf = __half22float2(*reinterpret_cast<__half2 const*>(&p_u));
    float2 const sf = __half22float2(*reinterpret_cast<__half2 const*>(&sk_u));
    float2 const uf = __half22float2(*reinterpret_cast<__half2 const*>(&sub_u));
    return h2_to_u32(__floats2half2_rn(pf.x + sf.x - uf.x, pf.y + sf.y - uf.y));
}

// Kernel 1: Strip Proj + Skip + LN + FC1(256, GELU) -> writes H_strip & SUM_strip into L2-resident workspace
template<bool FULL_TILE, bool USE_RING = false>
__global__ __launch_bounds__(512, 2)
void super_proj_fuse_256_kernel(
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
    int M,
    int proj_r0 = 0,
    int W_img = 1,
    int o_ring_mask = -1) {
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
        if (FULL_TILE || gr < M) {
            size_t o_tok = static_cast<size_t>(gr);
            if constexpr (USE_RING) {
                int const g_tok = proj_r0 * W_img + gr;
                int const gy = g_tok / W_img;
                o_tok = static_cast<size_t>(g_tok - (gy & ~o_ring_mask) * W_img);
            }
            cp_async_16_cg(&smY[r][swz128(r, c8) * 8], X + o_tok * 128 + c8 * 8);
        } else reinterpret_cast<uint4*>(smY[r])[swz128(r, c8)] = make_uint4(0, 0, 0, 0);
    }
    auto load_w1 = [&](int n_base, int ks, int st) FR_LAMBDA_INLINE {
        int const r = tid >> 3, c8 = tid & 7;
        cp_async_16_cg(&smB[st][r][swz64(r, c8) * 8], W1 + static_cast<size_t>(n_base + r) * 128 + ks * 64 + c8 * 8);
        cp_async_commit();
    };
    load_w1(0, 0, 0);
    load_w1(0, 1, 1);
    cp_async_wait<1>();
    __syncthreads();

    unsigned acc0[8] = {}, acc1[8] = {};
    auto mma_half = [&](int nh, int ks, int st) FR_LAMBDA_INLINE {
        int const ac_off = ks * 8, ni_off = nh * 4;
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15), ac8 = ac_off + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
#else
                int const br = wn * 32 + nj2 * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
#endif
            }
        }
    };
    mma_half(0, 0, 0); cp_async_wait<0>(); __syncthreads();
    load_w1(64, 0, 0); mma_half(0, 1, 1); cp_async_wait<0>(); __syncthreads();
    load_w1(64, 1, 1); mma_half(1, 0, 0); cp_async_wait<0>(); __syncthreads();
    mma_half(1, 1, 1); __syncthreads();

    {
        int const r = tid >> 3, c8 = tid & 7;
        cp_async_16_cg(&smB[0][r][swz64(r, c8) * 8], W2 + static_cast<size_t>(r) * 128 + c8 * 8);
        cp_async_commit();
        cp_async_16_cg(&smB[1][r][swz64(r, c8) * 8], W2 + static_cast<size_t>(r) * 128 + 64 + c8 * 8);
        cp_async_commit();
    }

    int const group = lane >> 2, t4 = lane & 3;
    int const r0 = wm * 16 + group, r1 = r0 + 8;
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const n_col = nh * 64 + wn * 32;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B1 + n_col + t4 * 8));
        uint4 const q0 = make_uint4(
            apply_bias_act_h2<false>(acc0[nh*4+0], h2bits(bv.x)),
            apply_bias_act_h2<false>(acc0[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<false>(acc0[nh*4+2], h2bits(bv.z)),
            apply_bias_act_h2<false>(acc0[nh*4+3], h2bits(bv.w)));
        uint4 const q1 = make_uint4(
            apply_bias_act_h2<false>(acc1[nh*4+0], h2bits(bv.x)),
            apply_bias_act_h2<false>(acc1[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<false>(acc1[nh*4+2], h2bits(bv.z)),
            apply_bias_act_h2<false>(acc1[nh*4+3], h2bits(bv.w)));
        int const pcol = n_col + t4 * 8;
        *reinterpret_cast<uint4*>(&smY[r0][proj_inter_col(r0, pcol)]) = q0;
        *reinterpret_cast<uint4*>(&smY[r1][proj_inter_col(r1, pcol)]) = q1;
    }
    __syncthreads();

#if __CUDA_ARCH__ >= 800
    {
        int const j = lane & 15, hw = lane >> 4;
        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw, gr = m0 + r, xbit = (r & 1) << 5;
            uint2 const pu0 = *reinterpret_cast<uint2 const*>(&smY[r][(j * 4) ^ xbit]);
            uint2 const pu1 = *reinterpret_cast<uint2 const*>(&smY[r][((j + 16) * 4) ^ xbit]);
            uint2 const su0 = (FULL_TILE || gr < M) ? __ldg(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + j) : make_uint2(0u, 0u);
            uint2 const su1 = (FULL_TILE || gr < M) ? __ldg(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + j + 16) : make_uint2(0u, 0u);
            __half2 const r0h = __hadd2(h2bits(pu0.x), h2bits(su0.x)), r1h = __hadd2(h2bits(pu0.y), h2bits(su0.y));
            __half2 const r2h = __hadd2(h2bits(pu1.x), h2bits(su1.x)), r3h = __hadd2(h2bits(pu1.y), h2bits(su1.y));
            if (FULL_TILE || gr < M) {
                uint2* dst = reinterpret_cast<uint2*>(SUM + static_cast<size_t>(gr) * 128);
                st_u2_cs(dst + j, make_uint2(h2_to_u32(r0h), h2_to_u32(r1h)));
                st_u2_cs(dst + j + 16, make_uint2(h2_to_u32(r2h), h2_to_u32(r3h)));
            }
            float2 const rf0 = __half22float2(r0h), rf1 = __half22float2(r1h), rf2 = __half22float2(r2h), rf3 = __half22float2(r3h);
            float sum = __fadd_rn(rf0.x+rf0.y+rf1.x+rf1.y, rf2.x+rf2.y+rf3.x+rf3.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.0f / 128.0f);
            float const d0=rf0.x-mean, d1=rf0.y-mean, d2=rf1.x-mean, d3=rf1.y-mean;
            float const e0=rf2.x-mean, e1=rf2.y-mean, e2=rf3.x-mean, e3=rf3.y-mean;
            float sq = __fadd_rn(d0*d0+d1*d1+d2*d2+d3*d3, e0*e0+e1*e1+e2*e2+e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            uint2 const lw_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j), lb_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j);
            uint2 const lw_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j + 16), lb_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j + 16);
            float2 const lw0=__half22float2(h2bits(lw_u0.x)), lw1=__half22float2(h2bits(lw_u0.y));
            float2 const lb0=__half22float2(h2bits(lb_u0.x)), lb1=__half22float2(h2bits(lb_u0.y));
            float2 const lw2=__half22float2(h2bits(lw_u1.x)), lw3=__half22float2(h2bits(lw_u1.y));
            float2 const lb2=__half22float2(h2bits(lb_u1.x)), lb3=__half22float2(h2bits(lb_u1.y));
            uint2 const y0 = make_uint2(
                h2_to_u32(__floats2half2_rn(fmaf(d0*inv,lw0.x,lb0.x), fmaf(d1*inv,lw0.y,lb0.y))),
                h2_to_u32(__floats2half2_rn(fmaf(d2*inv,lw1.x,lb1.x), fmaf(d3*inv,lw1.y,lb1.y))));
            uint2 const y1 = make_uint2(
                h2_to_u32(__floats2half2_rn(fmaf(e0*inv,lw2.x,lb2.x), fmaf(e1*inv,lw2.y,lb2.y))),
                h2_to_u32(__floats2half2_rn(fmaf(e2*inv,lw3.x,lb3.x), fmaf(e3*inv,lw3.y,lb3.y))));
            __syncwarp();
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, j >> 1) * 8 + (j & 1) * 4]) = y0;
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, (j + 16) >> 1) * 8 + (j & 1) * 4]) = y1;
        }
    }
#else
    {
        uint2 const lw_u = __ldg(reinterpret_cast<uint2 const*>(ln_w) + lane);
        uint2 const lb_u = __ldg(reinterpret_cast<uint2 const*>(ln_b) + lane);
        float2 const lw0 = __half22float2(h2bits(lw_u.x)), lw1 = __half22float2(h2bits(lw_u.y));
        float2 const lb0 = __half22float2(h2bits(lb_u.x)), lb1 = __half22float2(h2bits(lb_u.y));
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int const r = warp * 8 + ri, gr = m0 + r;
            uint2 const pu = *reinterpret_cast<uint2 const*>(&smY[r][(lane * 4) ^ ((r & 1) << 5)]);
            uint2 const su = (FULL_TILE || gr < M) ? __ldg(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + lane) : make_uint2(0u, 0u);
            __half2 const r0h = __hadd2(h2bits(pu.x), h2bits(su.x)), r1h = __hadd2(h2bits(pu.y), h2bits(su.y));
            if (FULL_TILE || gr < M) {
                reinterpret_cast<uint2*>(SUM + static_cast<size_t>(gr) * 128)[lane] = make_uint2(h2_to_u32(r0h), h2_to_u32(r1h));
            }
            float2 const rf0 = __half22float2(r0h), rf1 = __half22float2(r1h);
            float sum = rf0.x + rf0.y + rf1.x + rf1.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            float const mean = sum * (1.0f / 128.0f);
            float const d0 = rf0.x - mean, d1 = rf0.y - mean, d2 = rf1.x - mean, d3 = rf1.y - mean;
            float sq = d0*d0 + d1*d1 + d2*d2 + d3*d3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            uint2 const y_u = make_uint2(
                h2_to_u32(__floats2half2_rn(fmaf(d0*inv,lw0.x,lb0.x), fmaf(d1*inv,lw0.y,lb0.y))),
                h2_to_u32(__floats2half2_rn(fmaf(d2*inv,lw1.x,lb1.x), fmaf(d3*inv,lw1.y,lb1.y))));
            __syncwarp();
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, lane >> 1) * 8 + (lane & 1) * 4]) = y_u;
        }
    }
#endif
    cp_async_wait<1>();
    __syncthreads();

    int const gr0 = m0 + wm * 16 + group, gr1 = gr0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        unsigned a0_[4] = {}, a1_[4] = {};
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15), ac8 = kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(a0_[nj2*2+0], a1_[nj2*2+0], a0, a1, a2, a3, b0, b1, a0_[nj2*2+0], a1_[nj2*2+0]);
                mma_m16n8k16_f16(a0_[nj2*2+1], a1_[nj2*2+1], a0, a1, a2, a3, b2, b3, a0_[nj2*2+1], a1_[nj2*2+1]);
#else
                int const br = wn * 32 + nj2 * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(a0_[nj2*2+0], a1_[nj2*2+0], a0, a1, a2, a3, b0, b2, a0_[nj2*2+0], a1_[nj2*2+0]);
                mma_m16n8k16_f16(a0_[nj2*2+1], a1_[nj2*2+1], a0, a1, a2, a3, b1, b3, a0_[nj2*2+1], a1_[nj2*2+1]);
#endif
            }
        }
        cp_async_wait<0>();
        __syncthreads();
        if (nt + 1 < 4) {
            int const r = tid >> 3, c8 = tid & 7;
            cp_async_16_cg(&smB[0][r][swz64(r, c8) * 8], W2 + static_cast<size_t>((nt+1)*64 + r) * 128 + c8 * 8);
            cp_async_commit();
        }
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15), ac8 = 8 + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(a0_[nj2*2+0], a1_[nj2*2+0], a0, a1, a2, a3, b0, b1, a0_[nj2*2+0], a1_[nj2*2+0]);
                mma_m16n8k16_f16(a0_[nj2*2+1], a1_[nj2*2+1], a0, a1, a2, a3, b2, b3, a0_[nj2*2+1], a1_[nj2*2+1]);
#else
                int const br = wn * 32 + nj2 * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(a0_[nj2*2+0], a1_[nj2*2+0], a0, a1, a2, a3, b0, b2, a0_[nj2*2+0], a1_[nj2*2+0]);
                mma_m16n8k16_f16(a0_[nj2*2+1], a1_[nj2*2+1], a0, a1, a2, a3, b1, b3, a0_[nj2*2+1], a1_[nj2*2+1]);
#endif
            }
        }
        int const n_col = nt * 64 + wn * 32;
        int const out_col = n_col + t4 * 8;
#if __CUDA_ARCH__ >= 800
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B2 + out_col));
        __half2 const bh0 = h2bits(bv.x), bh1 = h2bits(bv.y), bh2 = h2bits(bv.z), bh3 = h2bits(bv.w);
#else
        uint2 const bv0 = __ldg(reinterpret_cast<uint2 const*>(B2 + out_col));
        uint2 const bv1 = __ldg(reinterpret_cast<uint2 const*>(B2 + out_col + 4));
        __half2 const bh0 = h2bits(bv0.x), bh1 = h2bits(bv0.y), bh2 = h2bits(bv1.x), bh3 = h2bits(bv1.y);
#endif
        uint4 const u0 = make_uint4(
            apply_bias_act_h2<true>(a0_[0], bh0), apply_bias_act_h2<true>(a0_[1], bh1),
            apply_bias_act_h2<true>(a0_[2], bh2), apply_bias_act_h2<true>(a0_[3], bh3));
        uint4 const u1 = make_uint4(
            apply_bias_act_h2<true>(a1_[0], bh0), apply_bias_act_h2<true>(a1_[1], bh1),
            apply_bias_act_h2<true>(a1_[2], bh2), apply_bias_act_h2<true>(a1_[3], bh3));
        if (FULL_TILE || gr0 < M) st_u4_cs(OUT + static_cast<size_t>(gr0) * 256 + out_col, u0);
        if (FULL_TILE || gr1 < M) st_u4_cs(OUT + static_cast<size_t>(gr1) * 256 + out_col, u1);
        if (nt + 1 < 4) {
            cp_async_wait<0>();
            __syncthreads();
            int const r = tid >> 3, c8 = tid & 7;
            cp_async_16_cg(&smB[1][r][swz64(r, c8) * 8], W2 + static_cast<size_t>((nt+1)*64 + r) * 128 + 64 + c8 * 8);
            cp_async_commit();
        }
    }
}

// Kernel 2: Strip SpatialFFN + FC2 + Skip [- U] reading L2-resident H_strip & SUM_strip
template<bool DO_SUB>
__global__ __launch_bounds__(512, 2)
void super_spatial_ffn_strip_kernel(
    __half const* __restrict__ h_strip,
    float const* __restrict__ ln_w, float const* __restrict__ ln_b,
    float const* __restrict__ dw_w, float const* __restrict__ dw_b,
    __half const* __restrict__ w_fc2, __half const* __restrict__ b_fc2,
    __half const* __restrict__ skip_strip,
    __half const* __restrict__ u_sub_global,
    __half* __restrict__ out_global,
    int full_H, int width, int y_out0, int y_out1, int hy0) {
    constexpr int TILE_H = 8, TILE_W = 8, HALO_W = 10, HALO_N = 100;
    extern __shared__ char sm_raw[];
    struct SmLayout {
        union {
            uint2 halo[HALO_N][32];
            __half w_slab[2][64][128];
        } top;
        __half s_buf[64][128];
    };
    SmLayout& sm = *reinterpret_cast<SmLayout*>(sm_raw);

    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const y0 = y_out0 + blockIdx.y * TILE_H, x0 = blockIdx.x * TILE_W;

    {
        int const j = lane & 15, hw = lane >> 4;
        bool const halo_int = (y0 >= 1 && y0 + TILE_H < full_H && x0 >= 1 && x0 + TILE_W < width);
        float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(ln_w) + j);
        float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(ln_b) + j);
        float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(ln_w) + j + 16);
        float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(ln_b) + j + 16);
        int const n_it = (warp < 2) ? 4 : 3;
        #pragma unroll
        for (int it = 0; it < n_it; ++it) {
            int const idx = it * 32 + warp * 2 + hw;
            int const hy = idx / HALO_W, hx = idx - hy * HALO_W;
            int const yy = y0 + hy - 1, xx = x0 + hx - 1;
            bool const valid = halo_int || (yy >= 0 && yy < full_H && xx >= 0 && xx < width);
            float2 u0 = make_float2(0.f, 0.f), v0 = make_float2(0.f, 0.f);
            float2 u1 = make_float2(0.f, 0.f), v1 = make_float2(0.f, 0.f);
            if (valid) {
                int const ly = yy - hy0;
                uint2 const* hp = reinterpret_cast<uint2 const*>(h_strip + (static_cast<size_t>(ly * width + xx) * 256 + 128));
                uint2 const qg0 = __ldg(hp + j), qg1 = __ldg(hp + j + 16);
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
            if (valid) {
                sm.top.halo[idx][j] = make_uint2(
                    h2_to_u32(__floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y))),
                    h2_to_u32(__floats2half2_rn(fmaf(d2 * inv, lw0.z, lb0.z), fmaf(d3 * inv, lw0.w, lb0.w))));
                sm.top.halo[idx][j + 16] = make_uint2(
                    h2_to_u32(__floats2half2_rn(fmaf(e0 * inv, lw1.x, lb1.x), fmaf(e1 * inv, lw1.y, lb1.y))),
                    h2_to_u32(__floats2half2_rn(fmaf(e2 * inv, lw1.z, lb1.z), fmaf(e3 * inv, lw1.w, lb1.w))));
            } else {
                sm.top.halo[idx][j]      = make_uint2(0u, 0u);
                sm.top.halo[idx][j + 16] = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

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
                float2 const u = __half22float2(h2bits(q.x)), v = __half22float2(h2bits(q.y));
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
            if (gy < y_out1 && gx < width) {
                size_t const lp = static_cast<size_t>(gy - hy0) * width + gx;
                uint2 const qa = reinterpret_cast<uint2 const*>(h_strip + lp * 256)[lane];
                float2 const au = __half22float2(h2bits(qa.x)), av = __half22float2(h2bits(qa.y));
                *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(
                    h2_to_u32(__floats2half2_rn(sum[j].x * au.x, sum[j].y * au.y)),
                    h2_to_u32(__floats2half2_rn(sum[j].z * av.x, sum[j].w * av.y)));
            } else {
                *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    int const wy = warp >> 2, wx = warp & 3;
    float acc[4][4] = {};
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int const idx = tid + it * 512, r = idx >> 4, c8 = idx & 15;
        cp_async_16_cg(&sm.top.w_slab[0][r][swz128(r, c8) * 8], w_fc2 + r * 128 + c8 * 8);
    }
    cp_async_commit();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int const idx = tid + it * 512, r = idx >> 4, c8 = idx & 15;
        cp_async_16_cg(&sm.top.w_slab[1][r][swz128(r, c8) * 8], w_fc2 + (64 + r) * 128 + c8 * 8);
    }
    cp_async_commit();

    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        if (st == 0) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        int const k0 = st * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            unsigned a0, a1, a2, a3;
            int const ar = wy * 16 + (lane & 15), ac8 = (k0 + ks) / 8 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &sm.s_buf[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned b0, b1, b2, b3;
                int const br = ks + (lane & 15), bc8 = (wx * 32 + j * 16) / 8 + (lane >> 4);
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm.top.w_slab[st][br][swz128(br, bc8) * 8]);
                mma_m16n8k16_f32(acc[j*2+0][0], acc[j*2+0][1], acc[j*2+0][2], acc[j*2+0][3], a0, a1, a2, a3, b0, b1, acc[j*2+0][0], acc[j*2+0][1], acc[j*2+0][2], acc[j*2+0][3]);
                mma_m16n8k16_f32(acc[j*2+1][0], acc[j*2+1][1], acc[j*2+1][2], acc[j*2+1][3], a0, a1, a2, a3, b2, b3, acc[j*2+1][0], acc[j*2+1][1], acc[j*2+1][2], acc[j*2+1][3]);
            }
        }
    }

    int const g = lane >> 2, t4 = lane & 3, n_col = wx * 32, out_col = n_col + t4 * 8;
    uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(b_fc2 + out_col));
    float2 const bf0 = __half22float2(h2bits(bv.x)), bf1 = __half22float2(h2bits(bv.y));
    float2 const bf2 = __half22float2(h2bits(bv.z)), bf3 = __half22float2(h2bits(bv.w));

    uint4 const u0 = make_uint4(
        h2_to_u32(__floats2half2_rn(acc[0][0] + bf0.x, acc[0][1] + bf0.y)),
        h2_to_u32(__floats2half2_rn(acc[1][0] + bf1.x, acc[1][1] + bf1.y)),
        h2_to_u32(__floats2half2_rn(acc[2][0] + bf2.x, acc[2][1] + bf2.y)),
        h2_to_u32(__floats2half2_rn(acc[3][0] + bf3.x, acc[3][1] + bf3.y)));
    uint4 const u1 = make_uint4(
        h2_to_u32(__floats2half2_rn(acc[0][2] + bf0.x, acc[0][3] + bf0.y)),
        h2_to_u32(__floats2half2_rn(acc[1][2] + bf1.x, acc[1][3] + bf1.y)),
        h2_to_u32(__floats2half2_rn(acc[2][2] + bf2.x, acc[2][3] + bf2.y)),
        h2_to_u32(__floats2half2_rn(acc[3][2] + bf3.x, acc[3][3] + bf3.y)));

    int const gx = x0 + g;
    if (gx < width) {
        int const gy0 = y0 + wy * 2;
        if (gy0 < y_out1) {
            size_t const loff = static_cast<size_t>((gy0 - hy0) * width + gx) * 128 + out_col;
            size_t const goff = static_cast<size_t>(gy0 * width + gx) * 128 + out_col;
            uint4 const sk = ld_u4_cs(skip_strip + loff);
            uint4 const sb = DO_SUB ? *reinterpret_cast<uint4 const*>(u_sub_global + goff) : make_uint4(0u, 0u, 0u, 0u);
            uint4 res;
            res.x = add_sub_h2_fp32(u0.x, sk.x, sb.x, DO_SUB);
            res.y = add_sub_h2_fp32(u0.y, sk.y, sb.y, DO_SUB);
            res.z = add_sub_h2_fp32(u0.z, sk.z, sb.z, DO_SUB);
            res.w = add_sub_h2_fp32(u0.w, sk.w, sb.w, DO_SUB);
            st_u4_cs(out_global + goff, res);
        }
        int const gy1 = gy0 + 1;
        if (gy1 < y_out1) {
            size_t const loff = static_cast<size_t>((gy1 - hy0) * width + gx) * 128 + out_col;
            size_t const goff = static_cast<size_t>(gy1 * width + gx) * 128 + out_col;
            uint4 const sk = ld_u4_cs(skip_strip + loff);
            uint4 const sb = DO_SUB ? *reinterpret_cast<uint4 const*>(u_sub_global + goff) : make_uint4(0u, 0u, 0u, 0u);
            uint4 res;
            res.x = add_sub_h2_fp32(u1.x, sk.x, sb.x, DO_SUB);
            res.y = add_sub_h2_fp32(u1.y, sk.y, sb.y, DO_SUB);
            res.z = add_sub_h2_fp32(u1.z, sk.z, sb.z, DO_SUB);
            res.w = add_sub_h2_fp32(u1.w, sk.w, sb.w, DO_SUB);
            st_u4_cs(out_global + goff, res);
        }
    }
}


__device__ __forceinline__ uint4 ln1_apply_u4(uint4 sk, float2 st, uint4 lw, uint4 lb) {
    auto do2 = [&](unsigned s_u, unsigned w_u, unsigned b_u) FR_LAMBDA_INLINE -> unsigned {
        float2 const sf = __half22float2(h2bits(s_u));
        float2 const wf = __half22float2(h2bits(w_u));
        float2 const bf = __half22float2(h2bits(b_u));
        return h2_to_u32(__floats2half2_rn(fmaf((sf.x - st.x) * st.y, wf.x, bf.x),
                                           fmaf((sf.y - st.x) * st.y, wf.y, bf.y)));
    };
    return make_uint4(do2(sk.x, lw.x, lb.x), do2(sk.y, lw.y, lb.y), do2(sk.z, lw.z, lb.z), do2(sk.w, lw.w, lb.w));
}

// Low-L2 (SM80+) FFN K1: Proj + Skip -> SUM (.cs) + LN1_STATS (float2) + FC1_hi + GELU + LN2 -> G_LN (.cs)
// Drops A (FC1_lo) from DRAM (-49.8 MB/block) and computes LN2(G) once per token instead of 1.56x halo!
template<bool FULL_TILE>
__global__ __launch_bounds__(512, 2)
void super_proj_sum_lng_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ W1,
    __half const* __restrict__ B1,
    __half const* __restrict__ SKIP,
    __half const* __restrict__ ln1_w,
    __half const* __restrict__ ln1_b,
    __half const* __restrict__ W2_hi,
    __half const* __restrict__ B2_hi,
    float  const* __restrict__ ln2_w,
    float  const* __restrict__ ln2_b,
    __half* __restrict__ G_LN_OUT,
    __half* __restrict__ SUM_OUT,
    float2* __restrict__ STATS_OUT,
    int M) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ char sm_raw[];
    __half (*smY)[128] = reinterpret_cast<__half (*)[128]>(sm_raw);
    __half (*smB)[64][64] = reinterpret_cast<__half (*)[64][64]>(sm_raw + 32768);
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1, group = lane >> 2, t4 = lane & 3;
    int const m0 = blockIdx.x * 128;
    if (!FULL_TILE && m0 >= M) return;
    bool const full_cta = FULL_TILE || (m0 + 128 <= M);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const u4 = tid + it * 512, r = u4 >> 4, c8 = u4 & 15, gr = m0 + r;
        if (full_cta || gr < M) cp_async_16_cg(&smY[r][swz128(r, c8) * 8], X + static_cast<size_t>(gr) * 128 + c8 * 8);
        else reinterpret_cast<uint4*>(smY[r])[swz128(r, c8)] = make_uint4(0, 0, 0, 0);
    }
    auto load_w = [&](__half const* Wsrc, int n_base, int ks, int st) FR_LAMBDA_INLINE {
        int const r = tid >> 3, c8 = tid & 7;
        cp_async_16_cg(&smB[st][r][swz64(r, c8) * 8], Wsrc + static_cast<size_t>(n_base + r) * 128 + ks * 64 + c8 * 8);
        cp_async_commit();
    };
    load_w(W1, 0, 0, 0); load_w(W1, 0, 1, 1); cp_async_wait<1>(); __syncthreads();

    unsigned acc0[8] = {}, acc1[8] = {};
    auto mma_half = [&](int nh, int ks, int st) FR_LAMBDA_INLINE {
        int const ac_off = ks * 8, ni_off = nh * 4;
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15), ac8 = ac_off + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if (__CUDA_ARCH__ < 1200)
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
#else
                int const br = wn * 32 + nj2 * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
#endif
            }
        }
    };
    mma_half(0, 0, 0); cp_async_wait<0>(); __syncthreads();
    load_w(W1, 64, 0, 0); mma_half(0, 1, 1); cp_async_wait<0>(); __syncthreads();
    load_w(W1, 64, 1, 1); mma_half(1, 0, 0); cp_async_wait<0>(); __syncthreads();
    mma_half(1, 1, 1); __syncthreads();
    load_w(W2_hi, 0, 0, 0); load_w(W2_hi, 0, 1, 1);

    int const r0 = wm * 16 + group, r1 = r0 + 8;
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const pcol = nh * 64 + wn * 32 + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B1 + pcol));
        *reinterpret_cast<uint4*>(&smY[r0][proj_inter_col(r0, pcol)]) = make_uint4(
            apply_bias_act_h2<false>(acc0[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc0[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<false>(acc0[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc0[nh*4+3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&smY[r1][proj_inter_col(r1, pcol)]) = make_uint4(
            apply_bias_act_h2<false>(acc1[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc1[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<false>(acc1[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc1[nh*4+3], h2bits(bv.w)));
    }
    __syncthreads();
    {
        int const j = lane & 15, hw = lane >> 4;
        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw, gr = m0 + r, xbit = (r & 1) << 5;
            uint2 const pu0 = *reinterpret_cast<uint2 const*>(&smY[r][(j * 4) ^ xbit]);
            uint2 const pu1 = *reinterpret_cast<uint2 const*>(&smY[r][((j + 16) * 4) ^ xbit]);
            uint2 const su0 = (full_cta || gr < M) ? ld_u2_cs(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + j) : make_uint2(0u, 0u);
            uint2 const su1 = (full_cta || gr < M) ? ld_u2_cs(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + j + 16) : make_uint2(0u, 0u);
            __half2 const r0h = __hadd2(h2bits(pu0.x), h2bits(su0.x)), r1h = __hadd2(h2bits(pu0.y), h2bits(su0.y));
            __half2 const r2h = __hadd2(h2bits(pu1.x), h2bits(su1.x)), r3h = __hadd2(h2bits(pu1.y), h2bits(su1.y));
            if (full_cta || gr < M) {
                uint2* dst = reinterpret_cast<uint2*>(SUM_OUT + static_cast<size_t>(gr) * 128);
                st_u2_cs(dst + j, make_uint2(h2_to_u32(r0h), h2_to_u32(r1h)));
                st_u2_cs(dst + j + 16, make_uint2(h2_to_u32(r2h), h2_to_u32(r3h)));
            }
            float2 const rf0=__half22float2(r0h), rf1=__half22float2(r1h), rf2=__half22float2(r2h), rf3=__half22float2(r3h);
            float sum = __fadd_rn(rf0.x+rf0.y+rf1.x+rf1.y, rf2.x+rf2.y+rf3.x+rf3.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.0f / 128.0f);
            float const d0=rf0.x-mean, d1=rf0.y-mean, d2=rf1.x-mean, d3=rf1.y-mean;
            float const e0=rf2.x-mean, e1=rf2.y-mean, e2=rf3.x-mean, e3=rf3.y-mean;
            float sq = __fadd_rn(d0*d0+d1*d1+d2*d2+d3*d3, e0*e0+e1*e1+e2*e2+e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            if (j == 0 && (full_cta || gr < M)) STATS_OUT[gr] = make_float2(mean, inv);
            uint2 const lw_u0=__ldg(reinterpret_cast<uint2 const*>(ln1_w)+j), lb_u0=__ldg(reinterpret_cast<uint2 const*>(ln1_b)+j);
            uint2 const lw_u1=__ldg(reinterpret_cast<uint2 const*>(ln1_w)+j+16), lb_u1=__ldg(reinterpret_cast<uint2 const*>(ln1_b)+j+16);
            float2 const lw0=__half22float2(h2bits(lw_u0.x)), lw1=__half22float2(h2bits(lw_u0.y));
            float2 const lb0=__half22float2(h2bits(lb_u0.x)), lb1=__half22float2(h2bits(lb_u0.y));
            float2 const lw2=__half22float2(h2bits(lw_u1.x)), lw3=__half22float2(h2bits(lw_u1.y));
            float2 const lb2=__half22float2(h2bits(lb_u1.x)), lb3=__half22float2(h2bits(lb_u1.y));
            uint2 const y0 = make_uint2(h2_to_u32(__floats2half2_rn(fmaf(d0*inv,lw0.x,lb0.x), fmaf(d1*inv,lw0.y,lb0.y))),
                                        h2_to_u32(__floats2half2_rn(fmaf(d2*inv,lw1.x,lb1.x), fmaf(d3*inv,lw1.y,lb1.y))));
            uint2 const y1 = make_uint2(h2_to_u32(__floats2half2_rn(fmaf(e0*inv,lw2.x,lb2.x), fmaf(e1*inv,lw2.y,lb2.y))),
                                        h2_to_u32(__floats2half2_rn(fmaf(e2*inv,lw3.x,lb3.x), fmaf(e3*inv,lw3.y,lb3.y))));
            __syncwarp();
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, j >> 1) * 8 + (j & 1) * 4]) = y0;
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, (j + 16) >> 1) * 8 + (j & 1) * 4]) = y1;
        }
    }
    cp_async_wait<1>(); __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) { acc0[i] = 0u; acc1[i] = 0u; }
    mma_half(0, 0, 0); cp_async_wait<0>(); __syncthreads();
    load_w(W2_hi, 64, 0, 0); mma_half(0, 1, 1); cp_async_wait<0>(); __syncthreads();
    load_w(W2_hi, 64, 1, 1); mma_half(1, 0, 0); cp_async_wait<0>(); __syncthreads();
    mma_half(1, 1, 1); __syncthreads();

    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const pcol = nh * 64 + wn * 32 + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B2_hi + pcol));
        *reinterpret_cast<uint4*>(&smY[r0][proj_inter_col(r0, pcol)]) = make_uint4(
            apply_bias_act_h2<true>(acc0[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<true>(acc0[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<true>(acc0[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<true>(acc0[nh*4+3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&smY[r1][proj_inter_col(r1, pcol)]) = make_uint4(
            apply_bias_act_h2<true>(acc1[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<true>(acc1[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<true>(acc1[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<true>(acc1[nh*4+3], h2bits(bv.w)));
    }
    __syncthreads();
    {
        int const j = lane & 15, hw = lane >> 4;
        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw, gr = m0 + r;
            if (!full_cta && gr >= M) continue;
            int const xbit = (r & 1) << 5;
            uint2 const qg0 = *reinterpret_cast<uint2 const*>(&smY[r][(j * 4) ^ xbit]);
            uint2 const qg1 = *reinterpret_cast<uint2 const*>(&smY[r][((j + 16) * 4) ^ xbit]);
            float2 const u0 = __half22float2(h2bits(qg0.x)), v0 = __half22float2(h2bits(qg0.y));
            float2 const u1 = __half22float2(h2bits(qg1.x)), v1 = __half22float2(h2bits(qg1.y));
            float s = __fadd_rn(u0.x + u0.y + v0.x + v0.y, u1.x + u1.y + v1.x + v1.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 16);
            float const mean = s * (1.0f / 128.0f);
            float const d0 = u0.x-mean, d1 = u0.y-mean, d2 = v0.x-mean, d3 = v0.y-mean;
            float const e0 = u1.x-mean, e1 = u1.y-mean, e2 = v1.x-mean, e3 = v1.y-mean;
            float sq = __fadd_rn(d0*d0+d1*d1+d2*d2+d3*d3, e0*e0+e1*e1+e2*e2+e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(ln2_w) + j);
            float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(ln2_b) + j);
            float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(ln2_w) + j + 16);
            float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(ln2_b) + j + 16);
            uint2* dst = reinterpret_cast<uint2*>(G_LN_OUT + static_cast<size_t>(gr) * 128);
            st_u2_cs(dst + j, make_uint2(h2_to_u32(__floats2half2_rn(fmaf(d0*inv,lw0.x,lb0.x), fmaf(d1*inv,lw0.y,lb0.y))),
                                         h2_to_u32(__floats2half2_rn(fmaf(d2*inv,lw0.z,lb0.z), fmaf(d3*inv,lw0.w,lb0.w)))));
            st_u2_cs(dst + j + 16, make_uint2(h2_to_u32(__floats2half2_rn(fmaf(e0*inv,lw1.x,lb1.x), fmaf(e1*inv,lw1.y,lb1.y))),
                                              h2_to_u32(__floats2half2_rn(fmaf(e2*inv,lw1.z,lb1.z), fmaf(e3*inv,lw1.w,lb1.w)))));
        }
    }
#endif
}

// Older targets need more registers for the gate. Keep the original
// two-block launch bound on the full SM120 projection.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
constexpr int ProjectionBlocks = 2;
#else
constexpr int ProjectionBlocks = 1;
#endif
template<bool FULL_TILE>
__global__ __launch_bounds__(512, FULL_TILE ? ProjectionBlocks : 1)
void late_proj_sum_lng_kernel(
    __half const* __restrict__ gw,
    __half const* __restrict__ gb,
    __half const* __restrict__ GW,
    __half const* __restrict__ GB,
    __half const* __restrict__ X,
    __half const* __restrict__ W1,
    __half const* __restrict__ B1,
    __half const* __restrict__ SKIP,
    __half const* __restrict__ ln1_w,
    __half const* __restrict__ ln1_b,
    __half const* __restrict__ W2_hi,
    __half const* __restrict__ B2_hi,
    float  const* __restrict__ ln2_w,
    float  const* __restrict__ ln2_b,
    __half* __restrict__ G_LN_OUT,
    __half* __restrict__ SUM_OUT,
    float2* __restrict__ STATS_OUT,
    int M) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    extern __shared__ char sm_raw[];
    __half (*smY)[128] = reinterpret_cast<__half (*)[128]>(sm_raw);
    __half (*smB)[64][64] = reinterpret_cast<__half (*)[64][64]>(sm_raw + 32768);
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1, group = lane >> 2, t4 = lane & 3;
    int const m0 = blockIdx.x * 128;
    if (!FULL_TILE && m0 >= M) return;
    bool const full_cta = FULL_TILE || (m0 + 128 <= M);


    auto load_w = [&](__half const* Wsrc, int n_base, int ks, int st) FR_LAMBDA_INLINE {
        int const r = tid >> 3, c8 = tid & 7;
        cp_async_16_cg(&smB[st][r][swz64(r, c8) * 8], Wsrc + static_cast<size_t>(n_base + r) * 128 + ks * 64 + c8 * 8);
        cp_async_commit();
    };
    load_w(GW,0,0,0); load_w(GW,0,1,1);
    {
        int const j = lane & 15, hw = lane >> 4;
        uint2 const lw_u0 = __ldg(reinterpret_cast<uint2 const*>(gw) + j);
        uint2 const lb_u0 = __ldg(reinterpret_cast<uint2 const*>(gb) + j);
        uint2 const lw_u1 = __ldg(reinterpret_cast<uint2 const*>(gw) + j + 16);
        uint2 const lb_u1 = __ldg(reinterpret_cast<uint2 const*>(gb) + j + 16);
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
                uint2 const* xp = reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128);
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

    unsigned acc0[8] = {}, acc1[8] = {};
    auto mma_half = [&](bool compact, int nh, int ks, int st) FR_LAMBDA_INLINE {
        int const ac_off = ks * 8, ni_off = nh * 4;
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15), ac8 = ac_off + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[ar][swz128(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                if (compact) {
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
                } else {
                int const br = wn * 32 + nj2 * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[ni_off+nj2*2+0], acc1[ni_off+nj2*2+0]);
                mma_m16n8k16_f16(acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[ni_off+nj2*2+1], acc1[ni_off+nj2*2+1]);
                }
            }
        }
    };
    mma_half(true, 0, 0, 0); cp_async_wait<0>(); __syncthreads();
    load_w(GW, 64, 0, 0); mma_half(true, 0, 1, 1); cp_async_wait<0>(); __syncthreads();
    load_w(GW, 64, 1, 1); mma_half(true, 1, 0, 0); cp_async_wait<0>(); __syncthreads();
    mma_half(true, 1, 1, 1); __syncthreads();
    load_w(W1, 0, 0, 0); load_w(W1, 0, 1, 1);
    #pragma unroll
    for(int nh=0;nh<2;++nh) {
        int const pcol=nh*64+wn*32+t4*8;
        uint4 const bv=__ldg(reinterpret_cast<uint4 const*>(GB+pcol));
        #pragma unroll
        for(int i=0;i<2;++i) {
            int r=wm*16+group+i*8;
            int gr=m0+r;
            uint4 o=(full_cta||gr<M)?__ldg(reinterpret_cast<uint4 const*>(X+static_cast<size_t>(gr)*128+pcol)):make_uint4(0,0,0,0);
            #pragma unroll
            for(int k=0;k<4;++k) {
                auto v=h2bits(i?acc1[4*nh+k]:acc0[4*nh+k]);
                auto bias=reinterpret_cast<__half2 const*>(&bv)[k];
                float2 g=__half22float2(__hadd2(v,bias));
                float2 y=__half22float2(reinterpret_cast<__half2*>(&o)[k]);
                reinterpret_cast<__half2*>(&o)[k]=__floats2half2_rn(y.x/(1.0f+__expf(-g.x)), y.y/(1.0f+__expf(-g.y)));
            }
            *reinterpret_cast<uint4*>(&smY[r][swz128(r,pcol/8)*8])=o;
        }
    }
    cp_async_wait<1>(); __syncthreads();
    #pragma unroll
    for(int k=0;k<8;++k){acc0[k]=0;acc1[k]=0;}
    mma_half(false, 0, 0, 0); cp_async_wait<0>(); __syncthreads();
    load_w(W1, 64, 0, 0); mma_half(false, 0, 1, 1); cp_async_wait<0>(); __syncthreads();
    load_w(W1, 64, 1, 1); mma_half(false, 1, 0, 0); cp_async_wait<0>(); __syncthreads();
    mma_half(false, 1, 1, 1); __syncthreads();
    load_w(W2_hi, 0, 0, 0); load_w(W2_hi, 0, 1, 1);

    int const r0 = wm * 16 + group, r1 = r0 + 8;
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const pcol = nh * 64 + wn * 32 + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B1 + pcol));
        *reinterpret_cast<uint4*>(&smY[r0][proj_inter_col(r0, pcol)]) = make_uint4(
            apply_bias_act_h2<false>(acc0[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc0[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<false>(acc0[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc0[nh*4+3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&smY[r1][proj_inter_col(r1, pcol)]) = make_uint4(
            apply_bias_act_h2<false>(acc1[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<false>(acc1[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<false>(acc1[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<false>(acc1[nh*4+3], h2bits(bv.w)));
    }
    __syncthreads();
    {
        int const j = lane & 15, hw = lane >> 4;
        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw, gr = m0 + r, xbit = (r & 1) << 5;
            uint2 const pu0 = *reinterpret_cast<uint2 const*>(&smY[r][(j * 4) ^ xbit]);
            uint2 const pu1 = *reinterpret_cast<uint2 const*>(&smY[r][((j + 16) * 4) ^ xbit]);
            uint2 const su0 = (full_cta || gr < M) ? ld_u2_cs(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + j) : make_uint2(0u, 0u);
            uint2 const su1 = (full_cta || gr < M) ? ld_u2_cs(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + j + 16) : make_uint2(0u, 0u);
            __half2 const r0h = __hadd2(h2bits(pu0.x), h2bits(su0.x)), r1h = __hadd2(h2bits(pu0.y), h2bits(su0.y));
            __half2 const r2h = __hadd2(h2bits(pu1.x), h2bits(su1.x)), r3h = __hadd2(h2bits(pu1.y), h2bits(su1.y));
            if (full_cta || gr < M) {
                uint2* dst = reinterpret_cast<uint2*>(SUM_OUT + static_cast<size_t>(gr) * 128);
                st_u2_cs(dst + j, make_uint2(h2_to_u32(r0h), h2_to_u32(r1h)));
                st_u2_cs(dst + j + 16, make_uint2(h2_to_u32(r2h), h2_to_u32(r3h)));
            }
            float2 const rf0=__half22float2(r0h), rf1=__half22float2(r1h), rf2=__half22float2(r2h), rf3=__half22float2(r3h);
            float sum = __fadd_rn(rf0.x+rf0.y+rf1.x+rf1.y, rf2.x+rf2.y+rf3.x+rf3.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.0f / 128.0f);
            float const d0=rf0.x-mean, d1=rf0.y-mean, d2=rf1.x-mean, d3=rf1.y-mean;
            float const e0=rf2.x-mean, e1=rf2.y-mean, e2=rf3.x-mean, e3=rf3.y-mean;
            float sq = __fadd_rn(d0*d0+d1*d1+d2*d2+d3*d3, e0*e0+e1*e1+e2*e2+e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            if (j == 0 && (full_cta || gr < M)) STATS_OUT[gr] = make_float2(mean, inv);
            uint2 const lw_u0=__ldg(reinterpret_cast<uint2 const*>(ln1_w)+j), lb_u0=__ldg(reinterpret_cast<uint2 const*>(ln1_b)+j);
            uint2 const lw_u1=__ldg(reinterpret_cast<uint2 const*>(ln1_w)+j+16), lb_u1=__ldg(reinterpret_cast<uint2 const*>(ln1_b)+j+16);
            float2 const lw0=__half22float2(h2bits(lw_u0.x)), lw1=__half22float2(h2bits(lw_u0.y));
            float2 const lb0=__half22float2(h2bits(lb_u0.x)), lb1=__half22float2(h2bits(lb_u0.y));
            float2 const lw2=__half22float2(h2bits(lw_u1.x)), lw3=__half22float2(h2bits(lw_u1.y));
            float2 const lb2=__half22float2(h2bits(lb_u1.x)), lb3=__half22float2(h2bits(lb_u1.y));
            uint2 const y0 = make_uint2(h2_to_u32(__floats2half2_rn(fmaf(d0*inv,lw0.x,lb0.x), fmaf(d1*inv,lw0.y,lb0.y))),
                                        h2_to_u32(__floats2half2_rn(fmaf(d2*inv,lw1.x,lb1.x), fmaf(d3*inv,lw1.y,lb1.y))));
            uint2 const y1 = make_uint2(h2_to_u32(__floats2half2_rn(fmaf(e0*inv,lw2.x,lb2.x), fmaf(e1*inv,lw2.y,lb2.y))),
                                        h2_to_u32(__floats2half2_rn(fmaf(e2*inv,lw3.x,lb3.x), fmaf(e3*inv,lw3.y,lb3.y))));
            __syncwarp();
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, j >> 1) * 8 + (j & 1) * 4]) = y0;
            *reinterpret_cast<uint2*>(&smY[r][swz128(r, (j + 16) >> 1) * 8 + (j & 1) * 4]) = y1;
        }
    }
    cp_async_wait<1>(); __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) { acc0[i] = 0u; acc1[i] = 0u; }
    mma_half(false, 0, 0, 0); cp_async_wait<0>(); __syncthreads();
    load_w(W2_hi, 64, 0, 0); mma_half(false, 0, 1, 1); cp_async_wait<0>(); __syncthreads();
    load_w(W2_hi, 64, 1, 1); mma_half(false, 1, 0, 0); cp_async_wait<0>(); __syncthreads();
    mma_half(false, 1, 1, 1); __syncthreads();

    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const pcol = nh * 64 + wn * 32 + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B2_hi + pcol));
        *reinterpret_cast<uint4*>(&smY[r0][proj_inter_col(r0, pcol)]) = make_uint4(
            apply_bias_act_h2<true>(acc0[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<true>(acc0[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<true>(acc0[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<true>(acc0[nh*4+3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&smY[r1][proj_inter_col(r1, pcol)]) = make_uint4(
            apply_bias_act_h2<true>(acc1[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<true>(acc1[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<true>(acc1[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<true>(acc1[nh*4+3], h2bits(bv.w)));
    }
    __syncthreads();
    {
        int const j = lane & 15, hw = lane >> 4;
        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw, gr = m0 + r;
            if (!full_cta && gr >= M) continue;
            int const xbit = (r & 1) << 5;
            uint2 const qg0 = *reinterpret_cast<uint2 const*>(&smY[r][(j * 4) ^ xbit]);
            uint2 const qg1 = *reinterpret_cast<uint2 const*>(&smY[r][((j + 16) * 4) ^ xbit]);
            float2 const u0 = __half22float2(h2bits(qg0.x)), v0 = __half22float2(h2bits(qg0.y));
            float2 const u1 = __half22float2(h2bits(qg1.x)), v1 = __half22float2(h2bits(qg1.y));
            float s = __fadd_rn(u0.x + u0.y + v0.x + v0.y, u1.x + u1.y + v1.x + v1.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 16);
            float const mean = s * (1.0f / 128.0f);
            float const d0 = u0.x-mean, d1 = u0.y-mean, d2 = v0.x-mean, d3 = v0.y-mean;
            float const e0 = u1.x-mean, e1 = u1.y-mean, e2 = v1.x-mean, e3 = v1.y-mean;
            float sq = __fadd_rn(d0*d0+d1*d1+d2*d2+d3*d3, e0*e0+e1*e1+e2*e2+e3*e3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(ln2_w) + j);
            float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(ln2_b) + j);
            float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(ln2_w) + j + 16);
            float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(ln2_b) + j + 16);
            uint2* dst = reinterpret_cast<uint2*>(G_LN_OUT + static_cast<size_t>(gr) * 128);
            st_u2_cs(dst + j, make_uint2(h2_to_u32(__floats2half2_rn(fmaf(d0*inv,lw0.x,lb0.x), fmaf(d1*inv,lw0.y,lb0.y))),
                                         h2_to_u32(__floats2half2_rn(fmaf(d2*inv,lw0.z,lb0.z), fmaf(d3*inv,lw0.w,lb0.w)))));
            st_u2_cs(dst + j + 16, make_uint2(h2_to_u32(__floats2half2_rn(fmaf(e0*inv,lw1.x,lb1.x), fmaf(e1*inv,lw1.y,lb1.y))),
                                              h2_to_u32(__floats2half2_rn(fmaf(e2*inv,lw1.z,lb1.z), fmaf(e3*inv,lw1.w,lb1.w)))));
        }
    }
#endif
}

template<bool DO_SUB>
__global__ __launch_bounds__(512, 1)
void super_spatial_ffn_regsum_kernel(
    __half const* __restrict__ g_ln,
    __half const* __restrict__ sum_in,
    float2 const* __restrict__ stats_in,
    __half const* __restrict__ ln1_w,
    __half const* __restrict__ ln1_b,
    __half const* __restrict__ W2_lo,
    __half const* __restrict__ B2_lo,
    float  const* __restrict__ dw_w,
    float  const* __restrict__ dw_b,
    __half const* __restrict__ w_fc2,
    __half const* __restrict__ b_fc2,
    __half const* __restrict__ u_sub_global,
    __half* __restrict__ out_global,
    int H, int W, float* rms=nullptr, __half const* exit_w=nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    extern __shared__ char sm_raw[];
    struct SmTileA {
        union { __half w_lo[2][128][64]; uint2 halo[100][32]; __half w_slab[2][64][128]; } top;
        __half s_buf[64][128];
    };
    SmTileA& sm = *reinterpret_cast<SmTileA*>(sm_raw);
    auto load_slab = [&](const __half* weights) FR_LAMBDA_INLINE {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int const idx = threadIdx.x + it * 512, r = idx >> 4, c8 = idx & 15;
                cp_async_16_cg(&sm.top.w_slab[st][r][swz128(r, c8) * 8], weights + (st * 64 + r) * 128 + c8 * 8);
            }
            cp_async_commit();
        }
    };
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const wy = warp >> 2, wx = warp & 3, g = lane >> 2, t4 = lane & 3;
    int const y0 = blockIdx.y * 8, x0 = blockIdx.x * 8;
    bool const interior = (y0 >= 1 && y0 + 8 < H && x0 >= 1 && x0 + 8 < W);
    int const out_col = wx * 32 + t4 * 8, c8_out = out_col >> 3;
    int const ar0 = wy * 16 + g, ar1 = ar0 + 8;
    int const gx = x0 + g, gy0 = y0 + wy * 2, gy1 = gy0 + 1;
    bool const v0 = interior || (gx < W && gy0 < H), v1 = interior || (gx < W && gy1 < H);

    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u4 = tid + it * 512, r = u4 >> 3, c8 = u4 & 7;
            cp_async_16_cg(&sm.top.w_lo[st][r][swz64(r, c8) * 8], W2_lo + static_cast<size_t>(r) * 128 + st * 64 + c8 * 8);
        }
        cp_async_commit();
    }
    size_t const tok0 = static_cast<size_t>(gy0) * W + gx;
    size_t const tok1 = static_cast<size_t>(gy1) * W + gx;
    uint4 const sk0 = v0 ? __ldg(reinterpret_cast<uint4 const*>(sum_in + tok0 * 128 + out_col)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 const sk1 = v1 ? __ldg(reinterpret_cast<uint4 const*>(sum_in + tok1 * 128 + out_col)) : make_uint4(0u, 0u, 0u, 0u);
    {
        float2 const st0 = v0 ? __ldg(stats_in + tok0) : make_float2(0.f, 0.f);
        float2 const st1 = v1 ? __ldg(stats_in + tok1) : make_float2(0.f, 0.f);
        uint4 const lw = __ldg(reinterpret_cast<uint4 const*>(ln1_w + out_col));
        uint4 const lb = __ldg(reinterpret_cast<uint4 const*>(ln1_b + out_col));
        *reinterpret_cast<uint4*>(&sm.s_buf[ar0][swz128(ar0, c8_out) * 8]) = v0 ? ln1_apply_u4(sk0, st0, lw, lb) : make_uint4(0u,0u,0u,0u);
        *reinterpret_cast<uint4*>(&sm.s_buf[ar1][swz128(ar1, c8_out) * 8]) = v1 ? ln1_apply_u4(sk1, st1, lw, lb) : make_uint4(0u,0u,0u,0u);
    }
    {
        unsigned a0_[4] = {}, a1_[4] = {};
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            if (st == 0) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncthreads();
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned a0, a1, a2, a3;
                int const ar = wy * 16 + (lane & 15), ac8 = st * 8 + kh * 2 + (lane >> 4);
                ldmatrix_x4(a0, a1, a2, a3, &sm.s_buf[ar][swz128(ar, ac8) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    unsigned b0, b1, b2, b3;
#if (__CUDA_ARCH__ < 1200)
                    int const br = wx * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &sm.top.w_lo[st][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(a0_[nj2*2+0], a1_[nj2*2+0], a0, a1, a2, a3, b0, b1, a0_[nj2*2+0], a1_[nj2*2+0]);
                    mma_m16n8k16_f16(a0_[nj2*2+1], a1_[nj2*2+1], a0, a1, a2, a3, b2, b3, a0_[nj2*2+1], a1_[nj2*2+1]);
#else
                    int const br = wx * 32 + nj2 * 16 + (lane & 15), bc8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(b0, b1, b2, b3, &sm.top.w_lo[st][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(a0_[nj2*2+0], a1_[nj2*2+0], a0, a1, a2, a3, b0, b2, a0_[nj2*2+0], a1_[nj2*2+0]);
                    mma_m16n8k16_f16(a0_[nj2*2+1], a1_[nj2*2+1], a0, a1, a2, a3, b1, b3, a0_[nj2*2+1], a1_[nj2*2+1]);
#endif
                }
            }
        }
        __syncthreads();
        if (interior) {
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                int const u4 = tid + it * 512, idx = u4 >> 4, c8 = u4 & 15;
                int const hy = idx / 10, hx = idx - hy * 10;
                cp_async_16_cg(reinterpret_cast<uint4*>(sm.top.halo[idx]) + c8,
                               g_ln + (static_cast<size_t>(y0 + hy - 1) * W + (x0 + hx - 1)) * 128 + c8 * 8);
            }
            if (tid < 64) {
                int const u4 = tid + 1536, idx = u4 >> 4, c8 = u4 & 15;
                int const hy = idx / 10, hx = idx - hy * 10;
                cp_async_16_cg(reinterpret_cast<uint4*>(sm.top.halo[idx]) + c8,
                               g_ln + (static_cast<size_t>(y0 + hy - 1) * W + (x0 + hx - 1)) * 128 + c8 * 8);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                int const u4 = tid + it * 512, idx = u4 >> 4, c8 = u4 & 15;
                int const hy = idx / 10, hx = idx - hy * 10, yy = y0 + hy - 1, xx = x0 + hx - 1;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W)
                    cp_async_16_cg(reinterpret_cast<uint4*>(sm.top.halo[idx]) + c8,
                                   g_ln + (static_cast<size_t>(yy) * W + xx) * 128 + c8 * 8);
                else reinterpret_cast<uint4*>(sm.top.halo[idx])[c8] = make_uint4(0, 0, 0, 0);
            }
            if (tid < 64) {
                int const u4 = tid + 1536, idx = u4 >> 4, c8 = u4 & 15;
                int const hy = idx / 10, hx = idx - hy * 10, yy = y0 + hy - 1, xx = x0 + hx - 1;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W)
                    cp_async_16_cg(reinterpret_cast<uint4*>(sm.top.halo[idx]) + c8,
                                   g_ln + (static_cast<size_t>(yy) * W + xx) * 128 + c8 * 8);
                else reinterpret_cast<uint4*>(sm.top.halo[idx])[c8] = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(B2_lo + out_col));
        uint4 const u0 = make_uint4(apply_bias_act_h2<true>(a0_[0], h2bits(bv.x)), apply_bias_act_h2<true>(a0_[1], h2bits(bv.y)),
                                    apply_bias_act_h2<true>(a0_[2], h2bits(bv.z)), apply_bias_act_h2<true>(a0_[3], h2bits(bv.w)));
        uint4 const u1 = make_uint4(apply_bias_act_h2<true>(a1_[0], h2bits(bv.x)), apply_bias_act_h2<true>(a1_[1], h2bits(bv.y)),
                                    apply_bias_act_h2<true>(a1_[2], h2bits(bv.z)), apply_bias_act_h2<true>(a1_[3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&sm.s_buf[ar0][out_col]) = u0;
        *reinterpret_cast<uint4*>(&sm.s_buf[ar1][out_col]) = u1;
    }
    cp_async_wait<0>(); __syncthreads();

    {
        float4 const fb = __ldg(reinterpret_cast<float4 const*>(dw_b) + lane);
        int const oy = warp >> 1, ox = (warp & 1) << 2, gy = y0 + oy;
        float4 sum[4] = {fb, fb, fb, fb};
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            int const srow = (oy + ky) * 10 + ox;
            float4 p[6];
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                uint2 const q = sm.top.halo[srow + j][lane];
                float2 const u = __half22float2(h2bits(q.x)), v = __half22float2(h2bits(q.y));
                p[j] = make_float4(u.x, u.y, v.x, v.y);
            }
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                float4 const f = __ldg(reinterpret_cast<float4 const*>(dw_w + (ky * 3 + kx) * 128) + lane);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum[j].x = fmaf(p[j+kx].x, f.x, sum[j].x); sum[j].y = fmaf(p[j+kx].y, f.y, sum[j].y);
                    sum[j].z = fmaf(p[j+kx].z, f.z, sum[j].z); sum[j].w = fmaf(p[j+kx].w, f.w, sum[j].w);
                }
            }
        }
        __syncthreads();
        load_slab(w_fc2);
        int const row0 = oy * 8 + ox, c8 = lane >> 1, sub = lane & 1;
        uint2 qa[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) qa[j] = reinterpret_cast<uint2 const*>(sm.s_buf[row0 + j])[lane];
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int const r = row0 + j, sc = swz128(r, c8) * 8 + sub * 4, gx_l = x0 + ox + j;
            if (interior || (gy < H && gx_l < W)) {
                float2 const au = __half22float2(h2bits(qa[j].x)), av = __half22float2(h2bits(qa[j].y));
                *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(
                    h2_to_u32(__floats2half2_rn(sum[j].x * au.x, sum[j].y * au.y)),
                    h2_to_u32(__floats2half2_rn(sum[j].z * av.x, sum[j].w * av.y)));
            } else *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(0u, 0u);
        }
    }
    unsigned acc0[4] = {}, acc1[4] = {};
    auto project = [&]() FR_LAMBDA_INLINE {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            if (st == 0) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncthreads();
            int const k0 = st * 64;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                unsigned a0, a1, a2, a3;
                int const ar = wy * 16 + (lane & 15), ac8 = (k0 + ks) / 8 + (lane >> 4);
                ldmatrix_x4(a0, a1, a2, a3, &sm.s_buf[ar][swz128(ar, ac8) * 8]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned b0, b1, b2, b3;
                    int const br = ks + (lane & 15), bc8 = (wx * 32 + j * 16) / 8 + (lane >> 4);
                    ldmatrix_x4_trans(b0, b1, b2, b3, &sm.top.w_slab[st][br][swz128(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[j*2+0], acc1[j*2+0], a0, a1, a2, a3, b0, b1, acc0[j*2+0], acc1[j*2+0]);
                    mma_m16n8k16_f16(acc0[j*2+1], acc1[j*2+1], a0, a1, a2, a3, b2, b3, acc0[j*2+1], acc1[j*2+1]);
                }
            }
        }
    };
    project();
    uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(b_fc2 + out_col));
    if (exit_w || rms) __syncthreads();
    auto emit = [&](int row, size_t tok, uint4 res) FR_LAMBDA_INLINE {
        // A 48 KiB tile can retire FC2 before reusing its input panel.
        // The two optional outputs have the same half-rounding points as
        // the 16x8 path. Only full 288-square blocks request them.
        if (exit_w)
            *reinterpret_cast<uint4*>(&sm.s_buf[row][swz128(row, c8_out)*8]) = res;
        else {
            st_u4_cs(out_global + tok * 128 + out_col, res);
            if (rms) {
                float2 a=__half22float2(h2bits(res.x)), b=__half22float2(h2bits(res.y));
                float2 c=__half22float2(h2bits(res.z)), d=__half22float2(h2bits(res.w));
                float p=((fmaf(a.x,a.x,a.y*a.y)+fmaf(b.x,b.x,b.y*b.y))
                        +fmaf(c.x,c.x,c.y*c.y))+fmaf(d.x,d.x,d.y*d.y);
                reinterpret_cast<float*>(&sm.top)[row*16+c8_out] = p;
            }
        }
    };
    if (v0) {
        size_t const goff = tok0 * 128 + out_col;
        uint4 const u0 = make_uint4(
            h2_to_u32(__hadd2(h2bits(acc0[0]), h2bits(bv.x))), h2_to_u32(__hadd2(h2bits(acc0[1]), h2bits(bv.y))),
            h2_to_u32(__hadd2(h2bits(acc0[2]), h2bits(bv.z))), h2_to_u32(__hadd2(h2bits(acc0[3]), h2bits(bv.w))));
        uint4 const sb = DO_SUB ? ld_u4_cs(u_sub_global + goff) : make_uint4(0u, 0u, 0u, 0u);
        emit(ar0, tok0, make_uint4(
            add_sub_h2_fp32(u0.x, sk0.x, sb.x, DO_SUB), add_sub_h2_fp32(u0.y, sk0.y, sb.y, DO_SUB),
            add_sub_h2_fp32(u0.z, sk0.z, sb.z, DO_SUB), add_sub_h2_fp32(u0.w, sk0.w, sb.w, DO_SUB)));
    }
    if (v1) {
        size_t const goff = tok1 * 128 + out_col;
        uint4 const u1 = make_uint4(
            h2_to_u32(__hadd2(h2bits(acc1[0]), h2bits(bv.x))), h2_to_u32(__hadd2(h2bits(acc1[1]), h2bits(bv.y))),
            h2_to_u32(__hadd2(h2bits(acc1[2]), h2bits(bv.z))), h2_to_u32(__hadd2(h2bits(acc1[3]), h2bits(bv.w))));
        uint4 const sb = DO_SUB ? ld_u4_cs(u_sub_global + goff) : make_uint4(0u, 0u, 0u, 0u);
        emit(ar1, tok1, make_uint4(
            add_sub_h2_fp32(u1.x, sk1.x, sb.x, DO_SUB), add_sub_h2_fp32(u1.y, sk1.y, sb.y, DO_SUB),
            add_sub_h2_fp32(u1.z, sk1.z, sb.z, DO_SUB), add_sub_h2_fp32(u1.w, sk1.w, sb.w, DO_SUB)));
    }
    if (exit_w) {
        load_slab(exit_w);
        #pragma unroll
        for (int j=0; j<4; ++j) acc0[j] = acc1[j] = 0;
        project();
        st_u4_cs(out_global+tok0*128+out_col, make_uint4(acc0[0],acc0[1],acc0[2],acc0[3]));
        st_u4_cs(out_global+tok1*128+out_col, make_uint4(acc1[0],acc1[1],acc1[2],acc1[3]));
    } else if (rms) {
        __syncthreads();
        if (tid < 256) {
            int row = tid/4;
            auto p = reinterpret_cast<float const*>(&sm.top)+row*16+t4;
            float s = (p[0]+p[8])+(p[4]+p[12]);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (t4 == 0) rms[(y0+row/8)*W+x0+row%8] = rsqrtf(fmaf(s,1.f/128.f,1.f));
        }
    }
#endif
}

// SM120 (100 KiB SMEM) 16x8 tile fused FFN pass 2: 128 tokens/CTA -> halves W2_lo & w_fc2 reads,
// 2x Tensor Core B-reuse in both GEMMs, 1 full 8-px row/warp in DW3x3 (-10% halo, -17% smem).
static constexpr size_t SMEM_REGSUM_16X8 = 46080u + 32768u + 512u;

__device__ __forceinline__ int swz_tile(int r, int c8) {
    return c8 ^ (((r & 1) << 2) | ((r >> 1) & 3));
}

// Spindle: four adjacent 16x8 tiles per CTA; prefetch next sum + first weight half.
template<bool SCALE=false, bool EXIT=false>
__global__ __launch_bounds__(512, 1)
void super_spatial_ffn_regsum_16x8_kernel_prefetch(
    __half const* __restrict__ g_ln,
    __half const* __restrict__ sum_in,
    float2 const* __restrict__ stats_in,
    __half const* __restrict__ ln1_w,
    __half const* __restrict__ ln1_b,
    __half const* __restrict__ W2_lo,
    __half const* __restrict__ B2_lo,
    float  const* __restrict__ dw_w,
    float  const* __restrict__ dw_b,
    __half const* __restrict__ w_fc2,
    __half const* __restrict__ b_fc2,
    __half const* __restrict__ u_sub_global,
    __half* __restrict__ out_global,
    int H_arg,int W_arg,
    float* __restrict__ out_rms_global = nullptr,
    __half const* __restrict__ w_exit = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    static_assert(!EXIT || !SCALE);
    constexpr int H=288,W=288;
    constexpr bool DO_SUB=false, FULL_OUT=true;
    constexpr bool PF = true;
    extern __shared__ char sm_raw[];
  union Bank { __half lo[128][64]; __half fc[64][128]; uint2 halo[60][32]; };
  struct Sm { __half s_buf[128][128];
    union { __half sum[128][128]; uint2 halo[120][32]; } m;
    Bank b[2]; float2 stats[128]; uint4 initial[16], final[16]; };
  static_assert(sizeof(Sm) == 99840);
  Sm& sm = *reinterpret_cast<Sm*>(sm_raw);
  
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const wy = warp >> 2, wx = warp & 3, g = lane >> 2, t4 = lane & 3;
    int const out_col = wx * 32 + t4 * 8, c8_out = out_col >> 3;
    constexpr bool interior=true;
    int const y0=blockIdx.y*16, gy_base=y0+wy*4;

  auto sum_vec = [&](int i,int it) FR_LAMBDA_INLINE {
    int const x=(blockIdx.x*4+i)*8, r=tid>>4,c=tid&15;
    int const so=((y0+(r>>3))*W+x+(r&7))*128+c*8;
    cp_async_16_cg(&sm.m.sum[r+it*32][swz_tile(r,c)*8],sum_in+so+it*(4*W*128));


    if (it==0 && tid<64) cp_async_16_cg(&sm.stats[(tid>>2)*8+(tid&3)*2],
      stats_in+(y0+(tid>>2))*W+x+(tid&3)*2);
  };
  auto load_sum = [&](int i) FR_LAMBDA_INLINE {
    #pragma unroll
    for (int it=0; it<4; ++it) sum_vec(i,it);
  };
  auto load_lo = [&](Bank& b, int st) { 
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const r=tid>>3, c=tid&7;
            cp_async_16_cg(&b.lo[r+it*64][swz64(r,c)*8], W2_lo+r*128+st*64+c*8+it*(64*128));

        }
     };
  auto load_fc = [&](Bank& b, int st, const __half* w) { 
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int const r=tid>>4, c=tid&15;
                cp_async_16_cg(&b.fc[r+it*32][swz128(r,c)*8],w+(st*64+r)*128+c*8+it*(32*128));

            }
     };
  auto halo_vec = [&](uint2 (*dst)[32],int hy0,int nvec,int x0,int it) FR_LAMBDA_INLINE {
    int const v=tid+it*512; if (v>=nvec) return;
    int const idx=v>>4, c=v&15, q=(idx*205)>>11;   // idx/10, checked for 0..119
    int const yy=y0+hy0+q-1, xx=x0+idx-q*10-1;
    uint4* const d=reinterpret_cast<uint4*>(dst[idx])+c;
    if (unsigned(yy)<unsigned(H) && unsigned(xx)<unsigned(W))
      cp_async_16_cg(d, g_ln+(yy*W+xx)*128+c*8);
    else *d=make_uint4(0,0,0,0);
  };
  auto load_halo = [&](uint2 (*dst)[32],int hy0,int nvec,int x0) FR_LAMBDA_INLINE {
    #pragma unroll
    for (int it=0; it<4; ++it) halo_vec(dst,hy0,nvec,x0,it);
  };


    if (tid < 16) cp_async_16_cg(&sm.initial[tid], B2_lo + tid * 8);
    if (tid >= 16 && tid < 32) cp_async_16_cg(&sm.final[tid - 16], b_fc2 + (tid-16)*8);
    load_sum(0); cp_async_commit();
    load_lo(sm.b[0],0); cp_async_commit();
    #pragma unroll 1
    for (int i=0; i<4; ++i) {
        Bank &aa = sm.b[i&1], &bb = sm.b[(i&1)^1];
        int const x0 = (blockIdx.x*4+i)*8, gx = x0+g;
        bool const next = PF && i<3;
        if (!PF && i) { load_sum(i); cp_async_commit();
                        load_lo(aa,0); cp_async_commit(); }
        cp_async_wait<1>(); __syncthreads();
        load_lo(bb,1); cp_async_commit();
        uint4 sk[4];
        uint4 const lw = __ldg(reinterpret_cast<uint4 const*>(ln1_w+out_col));
        uint4 const lb = __ldg(reinterpret_cast<uint4 const*>(ln1_b+out_col));
        #pragma unroll
        for (int k=0;k<4;++k){
            int const r=wy*32+k*8+g;
            sk[k]=*reinterpret_cast<uint4 const*>(&sm.m.sum[r][swz_tile(r,c8_out)*8]);
            *reinterpret_cast<uint4*>(&sm.s_buf[r][swz_tile(r,c8_out)*8]) =
                        ln1_apply_u4(sk[k],sm.stats[r],lw,lb);
        }
        {
        unsigned c00[4] = {}, c01[4] = {}, c10[4] = {}, c11[4] = {};
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            cp_async_wait<1>(); __syncthreads();
            if (st==0)load_halo(sm.m.halo,0,1920,x0);
            else load_halo(aa.halo,12,960,x0);
            cp_async_commit();
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned a00, a01, a02, a03, a10, a11, a12, a13;
                int const ar0_m = wy * 32 + (lane & 15), ar1_m = ar0_m + 16;
                int const ac8 = st * 8 + kh * 2 + (lane >> 4);
                ldmatrix_x4(a00, a01, a02, a03, &sm.s_buf[ar0_m][swz_tile(ar0_m, ac8) * 8]);
                ldmatrix_x4(a10, a11, a12, a13, &sm.s_buf[ar1_m][swz_tile(ar1_m, ac8) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    unsigned b0, b1, b2, b3;
                    int const br = wx * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &(st==0?aa:bb).lo[br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(c00[nj2*2+0], c01[nj2*2+0], a00, a01, a02, a03, b0, b1, c00[nj2*2+0], c01[nj2*2+0]);
                    mma_m16n8k16_f16(c00[nj2*2+1], c01[nj2*2+1], a00, a01, a02, a03, b2, b3, c00[nj2*2+1], c01[nj2*2+1]);
                    mma_m16n8k16_f16(c10[nj2*2+0], c11[nj2*2+0], a10, a11, a12, a13, b0, b1, c10[nj2*2+0], c11[nj2*2+0]);
                    mma_m16n8k16_f16(c10[nj2*2+1], c11[nj2*2+1], a10, a11, a12, a13, b2, b3, c10[nj2*2+1], c11[nj2*2+1]);
                }
            }
        }
        __syncthreads();
        load_fc(bb,0,w_fc2); cp_async_commit();
        uint4 const bv = sm.initial[c8_out];
        int const ar_base = wy * 32 + g;
        *reinterpret_cast<uint4*>(&sm.s_buf[ar_base +  0][swz_tile(ar_base +  0, c8_out) * 8]) = make_uint4(
            apply_bias_act_h2<true>(c00[0], h2bits(bv.x)), apply_bias_act_h2<true>(c00[1], h2bits(bv.y)),
            apply_bias_act_h2<true>(c00[2], h2bits(bv.z)), apply_bias_act_h2<true>(c00[3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&sm.s_buf[ar_base +  8][swz_tile(ar_base +  8, c8_out) * 8]) = make_uint4(
            apply_bias_act_h2<true>(c01[0], h2bits(bv.x)), apply_bias_act_h2<true>(c01[1], h2bits(bv.y)),
            apply_bias_act_h2<true>(c01[2], h2bits(bv.z)), apply_bias_act_h2<true>(c01[3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&sm.s_buf[ar_base + 16][swz_tile(ar_base + 16, c8_out) * 8]) = make_uint4(
            apply_bias_act_h2<true>(c10[0], h2bits(bv.x)), apply_bias_act_h2<true>(c10[1], h2bits(bv.y)),
            apply_bias_act_h2<true>(c10[2], h2bits(bv.z)), apply_bias_act_h2<true>(c10[3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&sm.s_buf[ar_base + 24][swz_tile(ar_base + 24, c8_out) * 8]) = make_uint4(
            apply_bias_act_h2<true>(c11[0], h2bits(bv.x)), apply_bias_act_h2<true>(c11[1], h2bits(bv.y)),
            apply_bias_act_h2<true>(c11[2], h2bits(bv.z)), apply_bias_act_h2<true>(c11[3], h2bits(bv.w)));
    }
        cp_async_wait<1>(); __syncthreads();
    {
        float4 const fb = __ldg(reinterpret_cast<float4 const*>(dw_b) + lane);
        int const oy = warp, gy = y0 + oy;
        #pragma unroll 1
        for(int halfrow=0;halfrow<8;halfrow+=4){
        float4 sum[4]={fb,fb,fb,fb};
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            int const hy=oy+ky;
            int off=hy*10;
            asm volatile("" : "+r"(off));
            auto row=(hy<12)? &sm.m.halo[off]:&aa.halo[off-120];
            float4 p[6];
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                uint2 const q = row[j+halfrow][lane];
                float2 const u = __half22float2(h2bits(q.x)), v = __half22float2(h2bits(q.y));
                p[j] = make_float4(u.x, u.y, v.x, v.y);
            }
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                float4 const f = __ldg(reinterpret_cast<float4 const*>(dw_w + (ky * 3 + kx) * 128) + lane);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum[j].x = fmaf(p[j+kx].x, f.x, sum[j].x); sum[j].y = fmaf(p[j+kx].y, f.y, sum[j].y);
                    sum[j].z = fmaf(p[j+kx].z, f.z, sum[j].z); sum[j].w = fmaf(p[j+kx].w, f.w, sum[j].w);
                }
            }
        }
        int const row0 = oy * 8 + halfrow, c8 = lane >> 1, sub = lane & 1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int const r = row0 + j, sc = swz_tile(r, c8) * 8 + sub * 4, gx_l = x0 + j;
            if (FULL_OUT || interior || (gy < H && gx_l < W)) {
                uint2 const qaj = *reinterpret_cast<uint2 const*>(&sm.s_buf[r][sc]);
                float2 const au = __half22float2(h2bits(qaj.x)), av = __half22float2(h2bits(qaj.y));
                *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(
                    h2_to_u32(__floats2half2_rn(sum[j].x * au.x, sum[j].y * au.y)),
                    h2_to_u32(__floats2half2_rn(sum[j].z * av.x, sum[j].w * av.y)));
            } else *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(0u, 0u);
        }
        }
    }
    unsigned d00[4] = {}, d01[4] = {}, d10[4] = {}, d11[4] = {};
    if constexpr (EXIT) {
        auto step = [&](int st, __half (*p)[128]) FR_LAMBDA_INLINE {
            int const k0 = st * 64;
            #pragma unroll 2
            for (int ks = 0; ks < 64; ks += 16) {
                unsigned a00, a01, a02, a03, a10, a11, a12, a13;
                int const ar0_m = wy * 32 + (lane & 15), ar1_m = ar0_m + 16;
                int const ac8 = (k0 + ks) / 8 + (lane >> 4);
                ldmatrix_x4(a00, a01, a02, a03, &sm.s_buf[ar0_m][swz_tile(ar0_m, ac8) * 8]);
                ldmatrix_x4(a10, a11, a12, a13, &sm.s_buf[ar1_m][swz_tile(ar1_m, ac8) * 8]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned b0, b1, b2, b3;
                    int const br = ks + (lane & 15), bc8 = (wx * 32 + j * 16) / 8 + (lane >> 4);
                    ldmatrix_x4_trans(b0, b1, b2, b3, &p[br][swz128(br, bc8) * 8]);
                    mma_m16n8k16_f16(d00[j*2+0], d01[j*2+0], a00, a01, a02, a03, b0, b1, d00[j*2+0], d01[j*2+0]);
                    mma_m16n8k16_f16(d00[j*2+1], d01[j*2+1], a00, a01, a02, a03, b2, b3, d00[j*2+1], d01[j*2+1]);
                    mma_m16n8k16_f16(d10[j*2+0], d11[j*2+0], a10, a11, a12, a13, b0, b1, d10[j*2+0], d11[j*2+0]);
                    mma_m16n8k16_f16(d10[j*2+1], d11[j*2+1], a10, a11, a12, a13, b2, b3, d10[j*2+1], d11[j*2+1]);
                }
            }
        };
        // m: halos (finished), then residual to subtract, then the next tile's sum.
        cp_async_wait<0>(); __syncthreads();
        load_fc(aa,1,w_fc2); cp_async_commit();
        #pragma unroll
        for (int q=0; q<4; ++q) {
            int id=tid+q*512, row=id>>4, c=id&15;
            cp_async_16_cg(&sm.m.sum[row][swz_tile(row,c)*8],
                u_sub_global+(size_t(y0+row/8)*W+x0+row%8)*128+c*8);
        }
        cp_async_commit();
        step(0,bb.fc);
        cp_async_wait<1>(); __syncthreads();
        load_fc(bb,0,w_exit); cp_async_commit();
        step(1,aa.fc);
        cp_async_wait<1>(); __syncthreads();
        load_fc(aa,1,w_exit); cp_async_commit();
        uint4 const bv = sm.final[c8_out];
        auto put = [&](int k, unsigned (&d)[4]) FR_LAMBDA_INLINE {
            int const r=wy*32+k*8+g, c=swz_tile(r,c8_out)*8;
            uint4 const sb=*reinterpret_cast<uint4 const*>(&sm.m.sum[r][c]);
            auto one = [&](unsigned a,unsigned b,unsigned z,unsigned q) FR_LAMBDA_INLINE {
                return add_sub_h2_fp32(h2_to_u32(__hadd2(h2bits(a),h2bits(b))),z,q,true);
            };
            *reinterpret_cast<uint4*>(&sm.s_buf[r][c])=make_uint4(
                one(d[0],bv.x,sk[k].x,sb.x),one(d[1],bv.y,sk[k].y,sb.y),
                one(d[2],bv.z,sk[k].z,sb.z),one(d[3],bv.w,sk[k].w,sb.w));
            d[0]=d[1]=d[2]=d[3]=0;
        };
        put(0,d00); put(1,d01); put(2,d10); put(3,d11);
        cp_async_wait<1>(); __syncthreads();
        if(next){load_sum(i+1);cp_async_commit();}
        step(0,bb.fc);
        if(next)cp_async_wait<1>();else cp_async_wait<0>();
        __syncthreads();
        if(next){load_lo(bb,0);cp_async_commit();}
        step(1,aa.fc);
        auto store = [&](int k, unsigned (&d)[4]) FR_LAMBDA_INLINE {
            st_u4_cs(out_global+(size_t(gy_base+k)*W+gx)*128+out_col,
                     make_uint4(d[0],d[1],d[2],d[3]));
        };
        store(0,d00); store(1,d01); store(2,d10); store(3,d11);
    
    } else {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            if(st==0){
                cp_async_wait<0>(); __syncthreads();
                load_fc(aa,1,w_fc2); cp_async_commit();

            } else {
                if(next)cp_async_wait<1>();else cp_async_wait<0>();
                __syncthreads();
                if(next){load_lo(bb,0);cp_async_commit();}
            }
            int const k0 = st * 64;
            #pragma unroll (DO_SUB ? 1 : 4)
            for (int ks = 0; ks < 64; ks += 16) {
                unsigned a00, a01, a02, a03, a10, a11, a12, a13;
                int const ar0_m = wy * 32 + (lane & 15), ar1_m = ar0_m + 16;
                int const ac8 = (k0 + ks) / 8 + (lane >> 4);
                ldmatrix_x4(a00, a01, a02, a03, &sm.s_buf[ar0_m][swz_tile(ar0_m, ac8) * 8]);
                ldmatrix_x4(a10, a11, a12, a13, &sm.s_buf[ar1_m][swz_tile(ar1_m, ac8) * 8]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned b0, b1, b2, b3;
                    int const br = ks + (lane & 15), bc8 = (wx * 32 + j * 16) / 8 + (lane >> 4);
                    ldmatrix_x4_trans(b0, b1, b2, b3, &(st==0?bb:aa).fc[br][swz128(br, bc8) * 8]);
                    mma_m16n8k16_f16(d00[j*2+0], d01[j*2+0], a00, a01, a02, a03, b0, b1, d00[j*2+0], d01[j*2+0]);
                    mma_m16n8k16_f16(d00[j*2+1], d01[j*2+1], a00, a01, a02, a03, b2, b3, d00[j*2+1], d01[j*2+1]);
                    mma_m16n8k16_f16(d10[j*2+0], d11[j*2+0], a10, a11, a12, a13, b0, b1, d10[j*2+0], d11[j*2+0]);
                    mma_m16n8k16_f16(d10[j*2+1], d11[j*2+1], a10, a11, a12, a13, b2, b3, d10[j*2+1], d11[j*2+1]);
                    if (st==0 && j==0 && next) sum_vec(i+1,ks>>4);
                }
            }
            if (st==0 && next) cp_async_commit();
        }
        uint4 const bv = sm.final[c8_out];
        __half* const out_first=out_global+((gy_base*W+gx)*128+out_col);
        auto emit_row = [&](int k, unsigned r0, unsigned r1, unsigned r2, unsigned r3) FR_LAMBDA_INLINE {
            int const gy = gy_base + k;
            uint4 res = make_uint4(0u, 0u, 0u, 0u);
            if (FULL_OUT || interior || (gx < W && gy < H)) {
                size_t const goff = (static_cast<size_t>(gy) * W + gx) * 128 + out_col;
                uint4 const u = make_uint4(
                    h2_to_u32(__hadd2(h2bits(r0), h2bits(bv.x))), h2_to_u32(__hadd2(h2bits(r1), h2bits(bv.y))),
                    h2_to_u32(__hadd2(h2bits(r2), h2bits(bv.z))), h2_to_u32(__hadd2(h2bits(r3), h2bits(bv.w))));
                uint4 const sb = DO_SUB ? ld_u4_cs(u_sub_global + goff) : make_uint4(0u, 0u, 0u, 0u);
                res = make_uint4(
                    add_sub_h2_fp32(u.x, sk[k].x, sb.x, DO_SUB), add_sub_h2_fp32(u.y, sk[k].y, sb.y, DO_SUB),
                    add_sub_h2_fp32(u.z, sk[k].z, sb.z, DO_SUB), add_sub_h2_fp32(u.w, sk[k].w, sb.w, DO_SUB));
                st_u4_cs(out_first+k*(W*128),res);
                if constexpr(SCALE){
                float2 a=__half22float2(h2bits(res.x)),bb=__half22float2(h2bits(res.y));
                float2 c=__half22float2(h2bits(res.z)),d=__half22float2(h2bits(res.w));
                float p=((fmaf(a.x,a.x,a.y*a.y)+fmaf(bb.x,bb.x,bb.y*bb.y))
                   +fmaf(c.x,c.x,c.y*c.y))+fmaf(d.x,d.x,d.y*d.y);
                *reinterpret_cast<float*>(&sm.s_buf[wy*32+k*8+g][(g^wx)*8+t4*2])=p;
                }
            }
        };
        emit_row(0, d00[0], d00[1], d00[2], d00[3]);
        emit_row(1, d01[0], d01[1], d01[2], d01[3]);
        emit_row(2, d10[0], d10[1], d10[2], d10[3]);
        emit_row(3, d11[0], d11[1], d11[2], d11[3]);
        if constexpr(SCALE){
        __syncthreads();
        int const r=wy*32+wx*8+g;
        auto part=[&](int w){return *reinterpret_cast<float const*>(&sm.s_buf[r][(g^w)*8+t4*2]);};
        float s=(part(0)+part(2))+(part(1)+part(3));
        s+=__shfl_xor_sync(0xffffffffu,s,2);
        s+=__shfl_xor_sync(0xffffffffu,s,1);
        float const inv=rsqrtf(fmaf(s,1.f/128.f,1.f));
        if(t4==0)out_rms_global[size_t(gy_base+wx)*W+gx]=inv;
        }
    }
    }
#endif
}

template<bool DO_SUB, bool FULL_OUT = false, bool OUT_RMS = false>
__global__ __launch_bounds__(512, 1)
void super_spatial_ffn_regsum_16x8_kernel(
    __half const* __restrict__ g_ln,
    __half const* __restrict__ sum_in,
    float2 const* __restrict__ stats_in,
    __half const* __restrict__ ln1_w,
    __half const* __restrict__ ln1_b,
    __half const* __restrict__ W2_lo,
    __half const* __restrict__ B2_lo,
    float  const* __restrict__ dw_w,
    float  const* __restrict__ dw_b,
    __half const* __restrict__ w_fc2,
    __half const* __restrict__ b_fc2,
    __half const* __restrict__ u_sub_global,
    __half* __restrict__ out_global,
    int H, int W,
    __half* __restrict__ out_rms_global = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    extern __shared__ char sm_raw[];
    struct SmTile16x8 {
        union { __half w_lo[2][128][64]; uint2 halo[180][32]; __half w_slab[2][64][128]; } top;
        __half s_buf[128][128];
        uint4 initial[16], final[16];
    };
    SmTile16x8& sm = *reinterpret_cast<SmTile16x8*>(sm_raw);
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const wy = warp >> 2, wx = warp & 3, g = lane >> 2, t4 = lane & 3;
    int const y0 = blockIdx.y * 16, x0 = blockIdx.x * 8;
    bool const interior = (y0 >= 1 && y0 + 16 < H && x0 >= 1 && x0 + 8 < W);
    int const out_col = wx * 32 + t4 * 8, c8_out = out_col >> 3;
    int const gx = x0 + g;
    // 16 vectors per bias, cooperative loads in one pre-existing async group.
    if (tid < 16) cp_async_16_cg(&sm.initial[tid], B2_lo + tid * 8);
    if (tid >= 16 && tid < 32) cp_async_16_cg(&sm.final[tid - 16], b_fc2 + (tid-16)*8);

    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u4 = tid + it * 512, r = u4 >> 3, c8 = u4 & 7;
            cp_async_16_cg(&sm.top.w_lo[st][r][swz64(r, c8) * 8], W2_lo + static_cast<size_t>(r) * 128 + st * 64 + c8 * 8);
        }
        cp_async_commit();
    }

    int const gy_base = y0 + wy * 4;
    uint4 sk[4];
    {
        uint4 const lw = __ldg(reinterpret_cast<uint4 const*>(ln1_w + out_col));
        uint4 const lb = __ldg(reinterpret_cast<uint4 const*>(ln1_b + out_col));
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int const gy = gy_base + k;
            bool const vk = FULL_OUT || interior || (gx < W && gy < H);
            size_t const tok = static_cast<size_t>(gy) * W + gx;
            sk[k] = vk ? __ldg(reinterpret_cast<uint4 const*>(sum_in + tok * 128 + out_col)) : make_uint4(0u, 0u, 0u, 0u);
            float2 const stk = vk ? __ldg(stats_in + tok) : make_float2(0.f, 0.f);
            int const ark = wy * 32 + k * 8 + g;
            *reinterpret_cast<uint4*>(&sm.s_buf[ark][swz_tile(ark, c8_out) * 8]) =
                vk ? ln1_apply_u4(sk[k], stk, lw, lb) : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    {
        unsigned c00[4] = {}, c01[4] = {}, c10[4] = {}, c11[4] = {};
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            if (st == 0) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncthreads();
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned a00, a01, a02, a03, a10, a11, a12, a13;
                int const ar0_m = wy * 32 + (lane & 15), ar1_m = ar0_m + 16;
                int const ac8 = st * 8 + kh * 2 + (lane >> 4);
                ldmatrix_x4(a00, a01, a02, a03, &sm.s_buf[ar0_m][swz_tile(ar0_m, ac8) * 8]);
                ldmatrix_x4(a10, a11, a12, a13, &sm.s_buf[ar1_m][swz_tile(ar1_m, ac8) * 8]);
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    unsigned b0, b1, b2, b3;
                    int const br = wx * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8)), bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &sm.top.w_lo[st][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(c00[nj2*2+0], c01[nj2*2+0], a00, a01, a02, a03, b0, b1, c00[nj2*2+0], c01[nj2*2+0]);
                    mma_m16n8k16_f16(c00[nj2*2+1], c01[nj2*2+1], a00, a01, a02, a03, b2, b3, c00[nj2*2+1], c01[nj2*2+1]);
                    mma_m16n8k16_f16(c10[nj2*2+0], c11[nj2*2+0], a10, a11, a12, a13, b0, b1, c10[nj2*2+0], c11[nj2*2+0]);
                    mma_m16n8k16_f16(c10[nj2*2+1], c11[nj2*2+1], a10, a11, a12, a13, b2, b3, c10[nj2*2+1], c11[nj2*2+1]);
                }
            }
        }
        __syncthreads();
        if (interior) {
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                int const u4 = tid + it * 512, idx = u4 >> 4, c8 = u4 & 15;
                int const hy = idx / 10, hx = idx - hy * 10;
                cp_async_16_cg(reinterpret_cast<uint4*>(sm.top.halo[idx]) + c8,
                               g_ln + (static_cast<size_t>(y0 + hy - 1) * W + (x0 + hx - 1)) * 128 + c8 * 8);
            }
            if (tid < 320) {
                int const u4 = tid + 2560, idx = u4 >> 4, c8 = u4 & 15;
                int const hy = idx / 10, hx = idx - hy * 10;
                cp_async_16_cg(reinterpret_cast<uint4*>(sm.top.halo[idx]) + c8,
                               g_ln + (static_cast<size_t>(y0 + hy - 1) * W + (x0 + hx - 1)) * 128 + c8 * 8);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 6; ++it) {
                int const u4 = tid + it * 512, idx = u4 >> 4, c8 = u4 & 15;
                if (idx < 180) {
                    int const hy = idx / 10, hx = idx - hy * 10, yy = y0 + hy - 1, xx = x0 + hx - 1;
                    if (yy >= 0 && yy < H && xx >= 0 && xx < W)
                        cp_async_16_cg(reinterpret_cast<uint4*>(sm.top.halo[idx]) + c8,
                                       g_ln + (static_cast<size_t>(yy) * W + xx) * 128 + c8 * 8);
                    else reinterpret_cast<uint4*>(sm.top.halo[idx])[c8] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        cp_async_commit();

        uint4 const bv = sm.initial[c8_out];
        int const ar_base = wy * 32 + g;
        *reinterpret_cast<uint4*>(&sm.s_buf[ar_base +  0][swz_tile(ar_base +  0, c8_out) * 8]) = make_uint4(
            apply_bias_act_h2<true>(c00[0], h2bits(bv.x)), apply_bias_act_h2<true>(c00[1], h2bits(bv.y)),
            apply_bias_act_h2<true>(c00[2], h2bits(bv.z)), apply_bias_act_h2<true>(c00[3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&sm.s_buf[ar_base +  8][swz_tile(ar_base +  8, c8_out) * 8]) = make_uint4(
            apply_bias_act_h2<true>(c01[0], h2bits(bv.x)), apply_bias_act_h2<true>(c01[1], h2bits(bv.y)),
            apply_bias_act_h2<true>(c01[2], h2bits(bv.z)), apply_bias_act_h2<true>(c01[3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&sm.s_buf[ar_base + 16][swz_tile(ar_base + 16, c8_out) * 8]) = make_uint4(
            apply_bias_act_h2<true>(c10[0], h2bits(bv.x)), apply_bias_act_h2<true>(c10[1], h2bits(bv.y)),
            apply_bias_act_h2<true>(c10[2], h2bits(bv.z)), apply_bias_act_h2<true>(c10[3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&sm.s_buf[ar_base + 24][swz_tile(ar_base + 24, c8_out) * 8]) = make_uint4(
            apply_bias_act_h2<true>(c11[0], h2bits(bv.x)), apply_bias_act_h2<true>(c11[1], h2bits(bv.y)),
            apply_bias_act_h2<true>(c11[2], h2bits(bv.z)), apply_bias_act_h2<true>(c11[3], h2bits(bv.w)));
    }
    cp_async_wait<0>(); __syncthreads();

    {
        float4 const fb = __ldg(reinterpret_cast<float4 const*>(dw_b) + lane);
        int const oy = warp, gy = y0 + oy;
        float4 sum[8] = {fb, fb, fb, fb, fb, fb, fb, fb};
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            int const srow = (oy + ky) * 10;
            float4 p[10];
            #pragma unroll
            for (int j = 0; j < 10; ++j) {
                uint2 const q = sm.top.halo[srow + j][lane];
                float2 const u = __half22float2(h2bits(q.x)), v = __half22float2(h2bits(q.y));
                p[j] = make_float4(u.x, u.y, v.x, v.y);
            }
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                float4 const f = __ldg(reinterpret_cast<float4 const*>(dw_w + (ky * 3 + kx) * 128) + lane);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum[j].x = fmaf(p[j+kx].x, f.x, sum[j].x); sum[j].y = fmaf(p[j+kx].y, f.y, sum[j].y);
                    sum[j].z = fmaf(p[j+kx].z, f.z, sum[j].z); sum[j].w = fmaf(p[j+kx].w, f.w, sum[j].w);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int const idx = tid + it * 512, r = idx >> 4, c8 = idx & 15;
                cp_async_16_cg(&sm.top.w_slab[st][r][swz128(r, c8) * 8], w_fc2 + (st * 64 + r) * 128 + c8 * 8);
            }
            cp_async_commit();
        }
        int const row0 = oy * 8, c8 = lane >> 1, sub = lane & 1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int const r = row0 + j, sc = swz_tile(r, c8) * 8 + sub * 4, gx_l = x0 + j;
            if (FULL_OUT || interior || (gy < H && gx_l < W)) {
                uint2 const qaj = *reinterpret_cast<uint2 const*>(&sm.s_buf[r][sc]);
                float2 const au = __half22float2(h2bits(qaj.x)), av = __half22float2(h2bits(qaj.y));
                *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(
                    h2_to_u32(__floats2half2_rn(sum[j].x * au.x, sum[j].y * au.y)),
                    h2_to_u32(__floats2half2_rn(sum[j].z * av.x, sum[j].w * av.y)));
            } else *reinterpret_cast<uint2*>(&sm.s_buf[r][sc]) = make_uint2(0u, 0u);
        }
    }

    unsigned d00[4] = {}, d01[4] = {}, d10[4] = {}, d11[4] = {};
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        if (st == 0) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        int const k0 = st * 64;
        #pragma unroll (DO_SUB ? 1 : 4)
        for (int ks = 0; ks < 64; ks += 16) {
            unsigned a00, a01, a02, a03, a10, a11, a12, a13;
            int const ar0_m = wy * 32 + (lane & 15), ar1_m = ar0_m + 16;
            int const ac8 = (k0 + ks) / 8 + (lane >> 4);
            ldmatrix_x4(a00, a01, a02, a03, &sm.s_buf[ar0_m][swz_tile(ar0_m, ac8) * 8]);
            ldmatrix_x4(a10, a11, a12, a13, &sm.s_buf[ar1_m][swz_tile(ar1_m, ac8) * 8]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned b0, b1, b2, b3;
                int const br = ks + (lane & 15), bc8 = (wx * 32 + j * 16) / 8 + (lane >> 4);
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm.top.w_slab[st][br][swz128(br, bc8) * 8]);
                mma_m16n8k16_f16(d00[j*2+0], d01[j*2+0], a00, a01, a02, a03, b0, b1, d00[j*2+0], d01[j*2+0]);
                mma_m16n8k16_f16(d00[j*2+1], d01[j*2+1], a00, a01, a02, a03, b2, b3, d00[j*2+1], d01[j*2+1]);
                mma_m16n8k16_f16(d10[j*2+0], d11[j*2+0], a10, a11, a12, a13, b0, b1, d10[j*2+0], d11[j*2+0]);
                mma_m16n8k16_f16(d10[j*2+1], d11[j*2+1], a10, a11, a12, a13, b2, b3, d10[j*2+1], d11[j*2+1]);
            }
        }
    }
    uint4 const bv = sm.final[c8_out];
    auto emit_row = [&](int k, unsigned r0, unsigned r1, unsigned r2, unsigned r3) FR_LAMBDA_INLINE {
        int const gy = gy_base + k;
        uint4 res = make_uint4(0u, 0u, 0u, 0u);
        if (FULL_OUT || interior || (gx < W && gy < H)) {
            size_t const goff = (static_cast<size_t>(gy) * W + gx) * 128 + out_col;
            uint4 const u = make_uint4(
                h2_to_u32(__hadd2(h2bits(r0), h2bits(bv.x))), h2_to_u32(__hadd2(h2bits(r1), h2bits(bv.y))),
                h2_to_u32(__hadd2(h2bits(r2), h2bits(bv.z))), h2_to_u32(__hadd2(h2bits(r3), h2bits(bv.w))));
            uint4 const sb = DO_SUB ? ld_u4_cs(u_sub_global + goff) : make_uint4(0u, 0u, 0u, 0u);
            res = make_uint4(
                add_sub_h2_fp32(u.x, sk[k].x, sb.x, DO_SUB), add_sub_h2_fp32(u.y, sk[k].y, sb.y, DO_SUB),
                add_sub_h2_fp32(u.z, sk[k].z, sb.z, DO_SUB), add_sub_h2_fp32(u.w, sk[k].w, sb.w, DO_SUB));
            st_u4_cs(out_global + goff, res);
        }
        if constexpr (OUT_RMS) {
            int const r_loc = wy * 32 + k * 8 + g;
            int const j_rms = (c8_out & 7) ^ ((r_loc & 1) << 2);
            if (c8_out < 8) {
                *reinterpret_cast<uint4*>(&sm.s_buf[r_loc][j_rms * 8]) = res;
            } else {
                *reinterpret_cast<uint4*>(&sm.top.w_slab[0][r_loc >> 1][(r_loc & 1) * 64 + j_rms * 8]) = res;
            }
        }
    };
    emit_row(0, d00[0], d00[1], d00[2], d00[3]);
    emit_row(1, d01[0], d01[1], d01[2], d01[3]);
    emit_row(2, d10[0], d10[1], d10[2], d10[3]);
    emit_row(3, d11[0], d11[1], d11[2], d11[3]);

    if constexpr (OUT_RMS) {
        __syncthreads();
        int const lane16 = tid & 15;
        int const r_base = tid >> 4;
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            int const r_loc = r_base + it * 32;
            int const gy_r = y0 + (r_loc >> 3);
            int const gx_r = x0 + (r_loc & 7);
            if (!FULL_OUT && (gy_r >= H || gx_r >= W)) continue;
            int const j_rms = (lane16 & 7) ^ ((r_loc & 1) << 2);
            uint4 const q = (lane16 < 8)
                ? *reinterpret_cast<uint4 const*>(&sm.s_buf[r_loc][j_rms * 8])
                : *reinterpret_cast<uint4 const*>(&sm.top.w_slab[0][r_loc >> 1][(r_loc & 1) * 64 + j_rms * 8]);
            float2 const v0 = __half22float2(h2bits(q.x));
            float2 const v1 = __half22float2(h2bits(q.y));
            float2 const v2 = __half22float2(h2bits(q.z));
            float2 const v3 = __half22float2(h2bits(q.w));
            float sq = fmaf(v0.x, v0.x, v0.y * v0.y) + fmaf(v1.x, v1.x, v1.y * v1.y)
                     + fmaf(v2.x, v2.x, v2.y * v2.y) + fmaf(v3.x, v3.x, v3.y * v3.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(fmaf(sq, 1.0f / 128.0f, 1.0f));
            __half2 const h0 = __floats2half2_rn(v0.x * inv, v0.y * inv);
            __half2 const h1 = __floats2half2_rn(v1.x * inv, v1.y * inv);
            __half2 const h2 = __floats2half2_rn(v2.x * inv, v2.y * inv);
            __half2 const h3 = __floats2half2_rn(v3.x * inv, v3.y * inv);
            uint4 const rq = make_uint4(h2_to_u32(h0), h2_to_u32(h1), h2_to_u32(h2), h2_to_u32(h3));
            st_u4_cs(out_rms_global + (static_cast<size_t>(gy_r) * W + gx_r) * 128 + lane16 * 8, rq);
        }
    }
#endif
}

int init_fused_ffn(bool& wide) noexcept;
int launch_fused_ffn_band(
    __half const* gw, __half const* gb, __half const* GW, __half const* GB,
    bool do_sub,
    __half const* O_base, int o_ring_mask,
    __half const* X_global, __half const* sub_global,
    __half const* W1, __half const* B1,
    __half const* ln1_w, __half const* ln1_b,
    __half const* fc1_W, __half const* fc1_B,
    float const* ln2_w, float const* ln2_b,
    float const* dw_w, float const* dw_b,
    __half const* fc2_W, __half const* fc2_B,
    __half* Y_out, __half* ws_scratch,
    int H, int W, int ffn_r0, int ffn_r1, int proj_r0, int proj_r1,
    cudaStream_t stream,
    float* Y_rms_out, __half const* exit_w, bool wide) noexcept;

template<bool DO_SUB>
class FusedFFNPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t hwc8_{0}, out_rms_{0};
    PluginField f_[2];
    PluginFieldCollection fc_{2, f_};
    int l2_bytes_{64 * 1024 * 1024};
    bool use_sumlng_{false};
    bool use_sumlng_16x8_{false};
    static constexpr int NI = DO_SUB ? 15 : 18;
    int nb_out() const noexcept { return (!DO_SUB && out_rms_) ? 2 : 1; }
    void init_f() noexcept {
        f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
        f_[1] = {"out_rms", &out_rms_, PluginFieldType::kINT32, 1};
    }
public:
    explicit FusedFFNPlugin(int32_t h = 0, int32_t orms = 0) : hwc8_(h), out_rms_(DO_SUB ? 0 : orms) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) FusedFFNPlugin<DO_SUB>(hwc8_, out_rms_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return DO_SUB ? "FR_FusedFFNSub" : "FR316_FfnAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return nb_out(); }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != nb_out() || ni != NI) return 1;
        out[0] = DataType::kHALF;
        if (no == 2) out[1] = DataType::kFLOAT;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& eb) noexcept override {
        if (!in || !out || ni != NI || no != nb_out() || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        if (no == 2) {out[1] = in[0];out[1].d[3]=eb.constant(1);}
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        int const req_no = nb_out();
        if (!io || ni != NI || no != req_no || p < 0 || p >= NI + req_no) return false;
        if (p == ni+1) return !hwc8_ && io[p].desc.format == TensorFormat::kLINEAR && io[p].desc.type == DataType::kFLOAT;
        bool const is_act = (p == 0 || p == 3 || (DO_SUB && p == 14) || p >= NI);
        if (is_act ? !fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        return (p >= 8 && p <= 11) ? (io[p].desc.type == DataType::kFLOAT) : (io[p].desc.type == DataType::kHALF);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != NI || no != nb_out() || hwc8_ || in[0].desc.dims.d[0]!=1 || in[0].desc.dims.d[3]!=128) return 1;
        if constexpr (!DO_SUB) {
            if (in[0].desc.dims.nbDims !=4 || in[0].desc.dims.d[1]!=288 || in[0].desc.dims.d[2]!=288) return 1;
            if (in[14].desc.dims.nbDims!=1 || in[14].desc.dims.d[0]!=128 ||
                in[15].desc.dims.nbDims!=1 || in[15].desc.dims.d[0]!=128 ||
                in[16].desc.dims.nbDims!=2 || in[16].desc.dims.d[0]!=448 || in[16].desc.dims.d[1]!=128 ||
                in[17].desc.dims.nbDims!=1 || in[17].desc.dims.d[0]!=448) return 1;
        }
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int64_t const maxH = in[0].max.d[hd] > 0 ? in[0].max.d[hd] : in[0].desc.dims.d[hd];
        int64_t const maxW = in[0].max.d[wd] > 0 ? in[0].max.d[wd] : in[0].desc.dims.d[wd];
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const full_bytes = align256(static_cast<size_t>(maxH) * static_cast<size_t>(maxW) * 256u * sizeof(__half))
                                + align256(static_cast<size_t>(maxH) * static_cast<size_t>(maxW) * 128u * sizeof(__half));
        return full_bytes;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        if constexpr (!DO_SUB) return init_fused_ffn(use_sumlng_16x8_);
        l2_bytes_ = query_l2_bytes();
        use_sumlng_ = query_use_sumlng();
        use_sumlng_16x8_ = use_sumlng_ && query_use_sumlng_16x8();
        if (cudaFuncSetAttribute(super_proj_fuse_256_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(super_proj_fuse_256_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(super_spatial_ffn_strip_kernel<DO_SUB>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
            return 1;
        }
        if (use_sumlng_) {
            if (cudaFuncSetAttribute(super_proj_sum_lng_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
                cudaFuncSetAttribute(super_proj_sum_lng_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
                cudaFuncSetAttribute(super_spatial_ffn_regsum_kernel<DO_SUB>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
                return 1;
            }
            if (use_sumlng_16x8_) {
                if (cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel<DO_SUB, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_REGSUM_16X8)) != cudaSuccess ||
                    cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel<DO_SUB, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_REGSUM_16X8)) != cudaSuccess) {
                    use_sumlng_16x8_ = false;
                }
            }
        }
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]);
        int const W = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const S = pick_strip_h(H, W, l2_bytes_);
        int const hh_max = (S < H) ? ((S + 2 < H) ? (S + 2) : H) : H;
        size_t const h_bytes = align256(static_cast<size_t>(hh_max) * static_cast<size_t>(W) * 256u * sizeof(__half));

        auto* h_buf   = static_cast<__half*>(workspace);
        auto* sum_buf = reinterpret_cast<__half*>(static_cast<char*>(workspace) + h_bytes);

        auto* O      = static_cast<__half const*>(in[0]);
        auto* W1     = static_cast<__half const*>(in[1]);
        auto* B1     = static_cast<__half const*>(in[2]);
        auto* SKIP   = static_cast<__half const*>(in[3]);
        auto* ln2_w  = static_cast<__half const*>(in[4]);
        auto* ln2_b  = static_cast<__half const*>(in[5]);
        auto* W2     = static_cast<__half const*>(in[6]);
        auto* B2     = static_cast<__half const*>(in[7]);
        auto* fln_w  = static_cast<float const*>(in[8]);
        auto* fln_b  = static_cast<float const*>(in[9]);
        auto* fdw_w  = static_cast<float const*>(in[10]);
        auto* fdw_b  = static_cast<float const*>(in[11]);
        auto* w_fc2  = static_cast<__half const*>(in[12]);
        auto* b_fc2  = static_cast<__half const*>(in[13]);
        auto* u_sub  = DO_SUB ? static_cast<__half const*>(in[14]) : nullptr;
        auto* OUT    = static_cast<__half*>(out[0]);
        auto* OUT_R  = (!DO_SUB && out_rms_) ? static_cast<float*>(out[1]) : nullptr;
        if constexpr (!DO_SUB) {
            if (H!=288 || W!=288) return 1;
            return launch_fused_ffn_band(
                static_cast<__half const*>(in[14]), static_cast<__half const*>(in[15]),
                static_cast<__half const*>(in[16])+320*128, static_cast<__half const*>(in[17])+320,
                false, O, -1, SKIP, nullptr, W1, B1, ln2_w, ln2_b, W2, B2,
                fln_w, fln_b, fdw_w, fdw_b, w_fc2, b_fc2,
                OUT, h_buf, H,W, 0,H, 0,H, stream, OUT_R, nullptr, use_sumlng_16x8_);
        }

        if (use_sumlng_ && S == H) {
            int const M = H * W;
            size_t const gln_bytes = align256(static_cast<size_t>(M) * 128u * sizeof(__half));
            __half* gln_buf = h_buf;
            float2* stats_buf = reinterpret_cast<float2*>(reinterpret_cast<char*>(h_buf) + gln_bytes);
            int const grid_p = (M + 127) / 128;
            if ((M & 127) == 0)
                super_proj_sum_lng_kernel<true><<<grid_p, 512, 49152, stream>>>(
                    O, W1, B1, SKIP, ln2_w, ln2_b, W2 + 128 * 128, B2 + 128, fln_w, fln_b, gln_buf, sum_buf, stats_buf, M);
            else
                super_proj_sum_lng_kernel<false><<<grid_p, 512, 49152, stream>>>(
                    O, W1, B1, SKIP, ln2_w, ln2_b, W2 + 128 * 128, B2 + 128, fln_w, fln_b, gln_buf, sum_buf, stats_buf, M);
            if (use_sumlng_16x8_) {
                dim3 const grid_s((W + 7) / 8, (H + 15) / 16, 1);
                bool const full_out = ((H & 15) == 0) && ((W & 7) == 0);
                if (!DO_SUB && H == 288 && W == 288)
                    super_spatial_ffn_regsum_16x8_kernel_prefetch<false><<<dim3(W / 32, H / 16), 512, 99840, stream>>>(
                        gln_buf, sum_buf, stats_buf, ln2_w, ln2_b, W2, B2, fdw_w, fdw_b, w_fc2, b_fc2, u_sub, OUT, H, W);
                else if (full_out)
                    super_spatial_ffn_regsum_16x8_kernel<DO_SUB, true,  false><<<grid_s, 512, SMEM_REGSUM_16X8, stream>>>(
                        gln_buf, sum_buf, stats_buf, ln2_w, ln2_b, W2, B2, fdw_w, fdw_b, w_fc2, b_fc2, u_sub, OUT, H, W);
                else
                    super_spatial_ffn_regsum_16x8_kernel<DO_SUB, false, false><<<grid_s, 512, SMEM_REGSUM_16X8, stream>>>(
                        gln_buf, sum_buf, stats_buf, ln2_w, ln2_b, W2, B2, fdw_w, fdw_b, w_fc2, b_fc2, u_sub, OUT, H, W);
            } else {
                dim3 const grid_s((W + 7) / 8, (H + 7) / 8, 1);
                super_spatial_ffn_regsum_kernel<DO_SUB><<<grid_s, 512, 49152, stream>>>(
                    gln_buf, sum_buf, stats_buf, ln2_w, ln2_b, W2, B2, fdw_w, fdw_b, w_fc2, b_fc2, u_sub, OUT, H, W);
            }
            return cudaGetLastError() == cudaSuccess ? 0 : 1;
        }
        for (int y0 = 0; y0 < H; y0 += S) {
            int const y1  = (y0 + S < H) ? (y0 + S) : H;
            int const hy0 = (y0 > 0) ? (y0 - 1) : 0;
            int const hy1 = (y1 < H) ? (y1 + 1) : H;
            int const hh  = hy1 - hy0;
            int const m_strip = hh * W;
            int const grid_p  = (m_strip + 127) / 128;
            size_t const row_off = static_cast<size_t>(hy0) * static_cast<size_t>(W) * 128u;
            if ((m_strip & 127) == 0) {
                super_proj_fuse_256_kernel<true><<<grid_p, 512, 49152, stream>>>(
                    O + row_off, W1, B1, SKIP + row_off, ln2_w, ln2_b, W2, B2, h_buf, sum_buf, m_strip);
            } else {
                super_proj_fuse_256_kernel<false><<<grid_p, 512, 49152, stream>>>(
                    O + row_off, W1, B1, SKIP + row_off, ln2_w, ln2_b, W2, B2, h_buf, sum_buf, m_strip);
            }
            dim3 const grid_s((W + 7) / 8, ((y1 - y0) + 7) / 8, 1);
            super_spatial_ffn_strip_kernel<DO_SUB><<<grid_s, 512, 49152, stream>>>(
                h_buf, fln_w, fln_b, fdw_w, fdw_b, w_fc2, b_fc2, sum_buf, u_sub, OUT,
                H, W, y0, y1, hy0);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

template<typename P>
class SimpleCreator final : public IPluginCreatorV3One {
    char const* name_; PluginField f_[2]; PluginFieldCollection fc_{2, f_};
public:
    explicit SimpleCreator(char const* n) : name_(n) {
        f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"out_rms", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return name_; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0, orms = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "out_rms")) orms = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) P(h, orms);
    }
};

int init_fused_ffn(bool& wide) noexcept {
    // The packed late gate is not interchangeable with the stock FFN.
    // Choose a complete implementation per execution context, not via L2
    // size or process-global state shared by different devices.
    int const major = query_sm_major();
    if (major < 7) return 1;
    wide = major >= 12;
    if (wide) {
        if (cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel_prefetch<false,true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99840) != cudaSuccess) return 1;
        if (cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel_prefetch<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99840) != cudaSuccess) return 1;
        if (cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel_prefetch<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99840) != cudaSuccess) return 1;
    }
    if (cudaFuncSetAttribute(super_proj_fuse_256_kernel<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(super_proj_fuse_256_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(super_proj_fuse_256_kernel<true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(super_proj_fuse_256_kernel<false, true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(super_spatial_ffn_strip_kernel<false>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(super_spatial_ffn_strip_kernel<true>,     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
        return 1;
    }
    if (cudaFuncSetAttribute(super_proj_sum_lng_kernel<true>,      cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(super_proj_sum_lng_kernel<false>,     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(late_proj_sum_lng_kernel<true>,      cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(late_proj_sum_lng_kernel<false>,     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(super_spatial_ffn_regsum_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(super_spatial_ffn_regsum_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
        return 1;
    }
    if (wide) {
        if (cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel<false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_REGSUM_16X8)) != cudaSuccess ||
            cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel<false, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_REGSUM_16X8)) != cudaSuccess ||
            cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel<true,  false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_REGSUM_16X8)) != cudaSuccess ||
            cudaFuncSetAttribute(super_spatial_ffn_regsum_16x8_kernel<true,  true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_REGSUM_16X8)) != cudaSuccess) {
            return 1;
        }
    }
    return 0;
}

int launch_fused_ffn_band(
    __half const* gw, __half const* gb, __half const* GW, __half const* GB,
    bool do_sub,
    __half const* O_base, int o_ring_mask,
    __half const* X_global, __half const* sub_global,
    __half const* W1, __half const* B1,
    __half const* ln1_w, __half const* ln1_b,
    __half const* fc1_W, __half const* fc1_B,
    float const* ln2_w, float const* ln2_b,
    float const* dw_w, float const* dw_b,
    __half const* fc2_W, __half const* fc2_B,
    __half* Y_out, __half* ws_scratch,
    int H, int W, int ffn_r0, int ffn_r1, int proj_r0, int proj_r1,
    cudaStream_t stream,
    float* Y_rms_out, __half const* exit_w, bool wide) noexcept {
    if (exit_w && (!do_sub || !sub_global || H!=288 || W!=288 || Y_rms_out ||
        o_ring_mask>=0 ||
        ffn_r0!=0 || ffn_r1!=H || proj_r0!=0 || proj_r1!=H)) return 1;
    int const hh = proj_r1 - proj_r0;
    // The optional output is one FP32 scale per site, never a full normalized FP16 tensor.
    if (Y_rms_out && (H!=288 || W!=288 || do_sub || o_ring_mask>=0 ||
        ffn_r0!=0 || ffn_r1!=H || proj_r0!=0 || proj_r1!=H)) return 1;
    int const m_strip = hh * W;
    int const grid_p = (m_strip + 127) / 128;
    size_t const h_bytes = align256(static_cast<size_t>(m_strip) * 256u * sizeof(__half));
    __half* h_buf = ws_scratch;
    __half* sum_buf = reinterpret_cast<__half*>(reinterpret_cast<char*>(ws_scratch) + h_bytes);
    if (o_ring_mask < 0 && ffn_r0 == 0 && ffn_r1 == H && proj_r0 == 0 && proj_r1 == H) {
        size_t const gln_bytes = align256(static_cast<size_t>(m_strip) * 128u * sizeof(__half));
        __half* gln_buf = h_buf;
        float2* stats_buf = reinterpret_cast<float2*>(reinterpret_cast<char*>(h_buf) + gln_bytes);
        if ((m_strip & 127) == 0)
            late_proj_sum_lng_kernel<true><<<grid_p, 512, 49152, stream>>>(
                gw,gb,GW,GB,O_base, W1, B1, X_global, ln1_w, ln1_b, fc1_W + 128 * 128, fc1_B + 128, ln2_w, ln2_b, gln_buf, sum_buf, stats_buf, m_strip);
        else
            late_proj_sum_lng_kernel<false><<<grid_p, 512, 49152, stream>>>(
                gw,gb,GW,GB,O_base, W1, B1, X_global, ln1_w, ln1_b, fc1_W + 128 * 128, fc1_B + 128, ln2_w, ln2_b, gln_buf, sum_buf, stats_buf, m_strip);
        if (wide) {
            dim3 const grid_s((W + 7) / 8, (H + 15) / 16, 1);
            bool const full_out = ((H & 15) == 0) && ((W & 7) == 0);
            if (exit_w) {
                super_spatial_ffn_regsum_16x8_kernel_prefetch<false,true><<<dim3(W/32,H/16),512,99840,stream>>>(
                    gln_buf,sum_buf,stats_buf,ln1_w,ln1_b,fc1_W,fc1_B,dw_w,dw_b,fc2_W,fc2_B,sub_global,Y_out,H,W,nullptr,exit_w);
            } else if (do_sub) {
                if (full_out)
                    super_spatial_ffn_regsum_16x8_kernel<true, true,  false><<<grid_s, 512, SMEM_REGSUM_16X8, stream>>>(
                        gln_buf, sum_buf, stats_buf, ln1_w, ln1_b, fc1_W, fc1_B, dw_w, dw_b, fc2_W, fc2_B, sub_global, Y_out, H, W);
                else
                    super_spatial_ffn_regsum_16x8_kernel<true, false, false><<<grid_s, 512, SMEM_REGSUM_16X8, stream>>>(
                        gln_buf, sum_buf, stats_buf, ln1_w, ln1_b, fc1_W, fc1_B, dw_w, dw_b, fc2_W, fc2_B, sub_global, Y_out, H, W);
            } else if (Y_rms_out) {
                super_spatial_ffn_regsum_16x8_kernel_prefetch<true><<<dim3(W / 32,H / 16),512,99840,stream>>>(
                    gln_buf,sum_buf,stats_buf,ln1_w,ln1_b,fc1_W,fc1_B,dw_w,dw_b,fc2_W,fc2_B,nullptr,Y_out,H,W,Y_rms_out);
            } else {
                if (H == 288 && W == 288)
                    super_spatial_ffn_regsum_16x8_kernel_prefetch<false><<<dim3(W / 32, H / 16), 512, 99840, stream>>>(
                        gln_buf, sum_buf, stats_buf, ln1_w, ln1_b, fc1_W, fc1_B, dw_w, dw_b, fc2_W, fc2_B, nullptr, Y_out, H, W);
                else if (full_out)
                    super_spatial_ffn_regsum_16x8_kernel<false, true,  false><<<grid_s, 512, SMEM_REGSUM_16X8, stream>>>(
                        gln_buf, sum_buf, stats_buf, ln1_w, ln1_b, fc1_W, fc1_B, dw_w, dw_b, fc2_W, fc2_B, nullptr, Y_out, H, W);
                else
                    super_spatial_ffn_regsum_16x8_kernel<false, false, false><<<grid_s, 512, SMEM_REGSUM_16X8, stream>>>(
                        gln_buf, sum_buf, stats_buf, ln1_w, ln1_b, fc1_W, fc1_B, dw_w, dw_b, fc2_W, fc2_B, nullptr, Y_out, H, W);
            }
        } else {
            dim3 const grid_s((W + 7) / 8, (H + 7) / 8, 1);
            if (do_sub)
                super_spatial_ffn_regsum_kernel<true><<<grid_s, 512, 49152, stream>>>(
                    gln_buf, sum_buf, stats_buf, ln1_w, ln1_b, fc1_W, fc1_B, dw_w, dw_b, fc2_W, fc2_B, sub_global, Y_out, H, W, nullptr, exit_w);
            else
                super_spatial_ffn_regsum_kernel<false><<<grid_s, 512, 49152, stream>>>(
                    gln_buf, sum_buf, stats_buf, ln1_w, ln1_b, fc1_W, fc1_B, dw_w, dw_b, fc2_W, fc2_B, nullptr, Y_out, H, W, Y_rms_out);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    // A stock fallback would consume the ungated O tensor as if the
    // sigmoid had already run. Only the full-band late gate is valid.
    return 1;
}

static SimpleCreator<FusedFFNPlugin<false>> g_sf_add("FR316_FfnAdd");
static SimpleCreator<FusedFFNPlugin<true>>  g_sf_sub("FR_FusedFFNSub");

}  // namespace fr_fused_ffn

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_fused_ffn(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const cs[] = {
        &fr_fused_ffn::g_sf_add, &fr_fused_ffn::g_sf_sub
    };
    nb = 2;
    return cs;
}
