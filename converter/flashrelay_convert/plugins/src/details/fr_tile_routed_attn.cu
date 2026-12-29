#define FR_IET_PAIR_V 0
#include "fr_plugin_common.h"
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

// SM120 only, 288x288, layout FR4R. No standalone IET registration.
namespace lg_norm_gemm_host {
int init_norm_gemm_attn() noexcept;
int launch_norm_gemm_attn(
    __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half* O, int M,
    int pack_qk, cudaStream_t stream, int qk_norm = 0) noexcept;
int launch_norm_gemm_near_any(
    int n_near, int shift, __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, int H, int W_img, cudaStream_t stream) noexcept;
int launch_norm_gemm_near2(
    int shift, __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, int H, int W_img, cudaStream_t stream) noexcept;
}  // namespace lg_norm_gemm_host

namespace lg_attn_near_host {
void launch_near_band(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask,
    cudaStream_t stream);
}  // namespace lg_attn_near_host
using namespace nvinfer1;

namespace fr_attn_near_host {
void launch_near_any(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W, cudaStream_t stream);
}  // namespace fr_attn_near_host

namespace fr_bifocal_attn {
void launch_near_fp32qk_band(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask,
    cudaStream_t stream);
}  // namespace fr_bifocal_attn

namespace fr_norm_gemm_host {
int init_norm_gemm_attn() noexcept;
int launch_norm_gemm_attn(
    __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half* O, int M,
    int pack_qk, cudaStream_t stream, int qk_norm = 0) noexcept;
int launch_norm_gemm_near2(
    int shift, __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, int H, int W_img, cudaStream_t stream) noexcept;
}  // namespace fr_norm_gemm_host

namespace fr_tile_routed_attn {

static inline size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }

__device__ __forceinline__ int qk_off_packed(int r, int c) {
    return ((r >> 3) * 1536)
         + ((c >> 3) * 64)
         + ((r & 7) * 8)
         + (c & 7);
}
__device__ __forceinline__ int vg_off_packed(int M, int r, int c) {
    return M * 192 + r * 128 + (c - 192);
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

__constant__ int c_seed_dy[16] = {-1,-1,-1, 0, 0, 1, 1, 1, -2, 2, 0, 0, -3,-3, 3, 3};
__constant__ int c_seed_dx[16] = {-1, 0, 1,-1, 1,-1, 0, 1,  0, 0,-2, 2, -3, 3,-3, 3};

__device__ __forceinline__ bool lex_better(float sc_a, int id_a, float sc_b, int id_b) {
    return (sc_a > sc_b) || (sc_a == sc_b && id_a < id_b);
}

__device__ __forceinline__ void insert_top3(
    float sc, int cid,
    float& s0, int& i0, float& s1, int& i1, float& s2, int& i2) {
    if (lex_better(sc, cid, s0, i0)) {
        s2 = s1; i2 = i1;
        s1 = s0; i1 = i0;
        s0 = sc; i0 = cid;
    } else if (lex_better(sc, cid, s1, i1)) {
        s2 = s1; i2 = i1;
        s1 = sc; i1 = cid;
    } else if (lex_better(sc, cid, s2, i2)) {
        s2 = sc; i2 = cid;
    }
}

__device__ __forceinline__ __half2 h2bits(unsigned v) {
    return __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(v)),
        __ushort_as_half(static_cast<unsigned short>(v >> 16)));
}

template <bool PACK_QK>
__global__ __launch_bounds__(256, 4) void iet_v2_pool_desc_kernel(
    __half const* __restrict__ qkvg,
    float* __restrict__ dq_out,
    float* __restrict__ dk_out,
    int H, int W, int th, int tw) {
    int const nt = th * tw;
    int const pb = th * 16 - H;
    int const pr = tw * 16 - W;

    int const qt = blockIdx.x;
    int const fhead = blockIdx.y;
    int const ghead = 2 + fhead;
    int const tid = threadIdx.x;
    int const warp = tid >> 5, lane = tid & 31;
    int const ty = qt / tw, tx = qt - ty * tw;
    int const ry = ty * 16 + (tid >> 4);
    int const rx = tx * 16 + (tid & 15);
    int const py = fr_mirror_idx_pad(ry, H, 0, pb);
    int const px = fr_mirror_idx_pad(rx, W, 0, pr);
    int const mp = py * W + px;
    __half const* row = PACK_QK ? nullptr : qkvg + static_cast<size_t>(mp) * 448;

    __shared__ float sm_q[8][24];
    __shared__ float sm_k[8][24];

    unsigned u[24];                                  // 0–11 = q words, 12–23 = k words
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
            uint4 q = __ldg(reinterpret_cast<uint4 const*>(
                PACK_QK ? (qkvg + qk_off_packed(mp, ghead * 24 + g * 8)) : (row + ghead * 24 + g * 8)));
            uint4 k = __ldg(reinterpret_cast<uint4 const*>(
                PACK_QK ? (qkvg + qk_off_packed(mp, 96 + ghead * 24 + g * 8)) : (row + 96 + ghead * 24 + g * 8)));
        u[g*4+0]  = q.x; u[g*4+1]  = q.y; u[g*4+2]  = q.z; u[g*4+3]  = q.w;
        u[g*4+12] = k.x; u[g*4+13] = k.y; u[g*4+14] = k.z; u[g*4+15] = k.w;
    }
    bool const b4 = lane & 16;                       // low lanes keep q, high lanes keep k
    float v[24];
    #pragma unroll
    for (int i = 0; i < 12; ++i) {                   // two halves per shuffle
        unsigned const m = b4 ? u[12+i] : u[i], s = b4 ? u[i] : u[12+i];
        float2 const a = __half22float2(h2bits(m));
        float2 const b = __half22float2(h2bits(__shfl_xor_sync(~0u, s, 16)));
        v[2*i] = a.x + b.x; v[2*i+1] = a.y + b.y;
    }
    auto fold = [&](int n, int off) FR_LAMBDA_INLINE {
        bool const hi = lane & off;
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            float const m = hi ? v[n+i] : v[i], s = hi ? v[i] : v[n+i];
            v[i] = m + __shfl_xor_sync(~0u, s, off);
        }
    };
    fold(12, 8); fold(6, 4); fold(3, 2);
    #pragma unroll
    for (int i = 0; i < 3; ++i) v[i] += __shfl_xor_sync(~0u, v[i], 1);
    if (!(lane & 1)) {
        int const d = ((lane>>3)&1)*12 + ((lane>>2)&1)*6 + ((lane>>1)&1)*3;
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
            float qv = sm_q[0][d], kv = sm_k[0][d];
            nq = fmaf(qv, qv, nq);
            nk = fmaf(kv, kv, nk);
        }
        float inv_q = 1.0f / fmaxf(sqrtf(nq), 1e-6f);
        float inv_k = 1.0f / fmaxf(sqrtf(nk), 1e-6f);
        size_t const base = (static_cast<size_t>(fhead) * nt + qt) * 24 + tid;
        dq_out[base] = sm_q[0][tid] * inv_q;
        dk_out[base] = sm_k[0][tid] * inv_k;
    }
}


// SM120, fixed packed 288^2. Route ranking, seed-mass branches, math,
// shapes and launch geometry are independent of these schedule switches.
#ifndef FR_IET_EARLY_SELF
#define FR_IET_EARLY_SELF 1
#endif
#ifndef FR_IET_PAIR_V
#define FR_IET_PAIR_V 1
#endif
#ifndef FR_IET_CACHE_PK
#define FR_IET_CACHE_PK 0
#endif

template <int MODE, bool PACK_QK, bool V_PERM, bool HALF_QK = true>
__global__ __launch_bounds__(256, 2)
void iet_far_v2_kernel(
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
    int, int, int, int) {
    constexpr int H=288,W=288,th=18,tw=18;
    constexpr int BM = 256, BN = 64, NJ = 8, NKK = 4;
    constexpr bool IS_SEED = (MODE == 0);
    int const nt = th * tw;
    int const M_tot = H * W;
    int const pb = th * 16 - H;
    int const pr = tw * 16 - W;

    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t4 = lane & 3;
    int const q_tile = blockIdx.x, fhead = blockIdx.y, ghead = 2 + fhead;
    int const qy = q_tile / tw, qx = q_tile - qy * tw;

    __shared__ __align__(16) __half kv[2][2][BN][32];
    __shared__ __align__(16) __half qs[BM][32];
    __shared__ float tsum[IS_SEED ? 4 : 1][IS_SEED ? BM : 1];
    __shared__ __align__(16) float sm_rot[4][8];
    __shared__ int sm_org[4];
    __shared__ int sm_cand_id[(MODE == 2) ? 1 : 16];

    __shared__ int sm_tids[4];

    constexpr bool EARLY = FR_IET_EARLY_SELF && PACK_QK && V_PERM && HALF_QK;
    // Use the exact same range reduction even at zero displacement: the
    // frequency signs, signed zeros and the order of the FMAs are significant.
    auto set_rotation = [&](int kt, int f, int k_tile) FR_LAMBDA_INLINE {
        int const ky = k_tile / tw, kx = k_tile - ky * tw;
        float const* fp = freq_in + fhead * 8;
        float const dy16 = static_cast<float>(ky - qy) * 16.0f;
        float const dx16 = static_cast<float>(kx - qx) * 16.0f;
        float phi = fmaf(dy16, __ldg(fp + f * 2), dx16 * __ldg(fp + f * 2 + 1));
        phi -= rintf(phi * 0.15915494309189534f) * 6.2831853071795865f;
        sm_rot[kt][f]     = __cosf(phi);
        sm_rot[kt][f + 4] = __sinf(phi);
    };
    auto store_pos_k = [&](int slot, int r, int kt, float4 cl4, float4 sl4) FR_LAMBDA_INLINE {
        float4 const rc4 = *reinterpret_cast<float4 const*>(&sm_rot[kt][0]);
        float4 const rs4 = *reinterpret_cast<float4 const*>(&sm_rot[kt][4]);
        __align__(16) __half2 h_out[4];
        h_out[0] = __floats2half2_rn(fmaf(cl4.x, rc4.x, -sl4.x * rs4.x), fmaf(cl4.y, rc4.y, -sl4.y * rs4.y));
        h_out[1] = __floats2half2_rn(fmaf(cl4.z, rc4.z, -sl4.z * rs4.z), fmaf(cl4.w, rc4.w, -sl4.w * rs4.w));
        h_out[2] = __floats2half2_rn(fmaf(sl4.x, rc4.x,  cl4.x * rs4.x), fmaf(sl4.y, rc4.y,  cl4.y * rs4.y));
        h_out[3] = __floats2half2_rn(fmaf(sl4.z, rc4.z,  cl4.z * rs4.z), fmaf(sl4.w, rc4.w,  cl4.w * rs4.w));
        *reinterpret_cast<uint4*>(&kv[slot][0][r][swz32_v2(r, 3) * 8]) = *reinterpret_cast<uint4*>(h_out);
    };

#if FR_IET_CACHE_PK
    // Optional: read each unrotated FP32 local phase once per CTA, not
    // once per selected tile. The consecutive float4 producer and the
    // stride-2 readers both cover 32 distinct 4-byte banks per 8 lanes.
    __shared__ __align__(16) float4 pk_cache[2 * BM];
    auto pk_index = [](int vec) FR_LAMBDA_INLINE {
        return vec ^ ((vec >> 3) & 1);
    };
    if (warp >= 1 && warp <= 4) {
        // If slab 0 is already being loaded by warp 7, let it publish
        // those exact float4s. Otherwise include slab 0 here.
        #pragma unroll
        for (int slab = EARLY ? 1 : 0; slab < 4; ++slab) {
            int const j = slab * 128 + tid - 32;
            cp_async_16(&pk_cache[pk_index(j)],
                        reinterpret_cast<float4 const*>(pk_loc) + fhead * 512 + j);
        }
        cp_async_commit();
    }
#endif
    int const tid_base = (fhead * nt + q_tile) * 4;
    if (warp == 0) {
        if constexpr (MODE == 0) {
            float const* q_ptr = dq_buf + (fhead * nt + q_tile) * 24;
            float const* k_base = dk_buf + fhead * nt * 24;
            if (lane < 16) {
                int cy = qy + c_seed_dy[lane];
                int cx = qx + c_seed_dx[lane];
                if (cy < 0) cy = 0; else if (cy >= th) cy = th - 1;
                if (cx < 0) cx = 0; else if (cx >= tw) cx = tw - 1;
                sm_cand_id[lane] = cy * tw + cx;
            }
            __syncwarp();
            // Only the first occurrence is eligible; lexicographic ties use exact tile ID.
            constexpr int nc = MODE == 0 ? 16 : 11;
            int const cid = lane < nc ? sm_cand_id[lane] : q_tile;
            unsigned const peers = __match_any_sync(0xffffffffu,cid);
            bool const valid = lane < nc && cid != q_tile && __ffs(peers)==lane+1;
            float sc = -1e30f;
            if (valid) {
                float const* k_ptr = k_base + cid * 24;
                float dot = 0.f;
                #pragma unroll
                for (int j=0; j<6; ++j) {
                    float4 const a = __ldg(reinterpret_cast<float4 const*>(q_ptr)+j);
                    float4 const b = __ldg(reinterpret_cast<float4 const*>(k_ptr)+j);
                    dot=fmaf(a.x,b.x,dot);
                    dot=fmaf(a.y,b.y,dot);
                    dot=fmaf(a.z,b.z,dot);
                    dot=fmaf(a.w,b.w,dot);
                }
                int const cy=cid/tw, cx=cid-cy*tw;
                float const dy=static_cast<float>(cy-qy),dx=static_cast<float>(cx-qx);
                float const dist=sqrtf(dy*dy+dx*dx+1e-12f)*(1.f/16.f);
                sc=fmaf(-(MODE==0 ? .12f : .04f),dist,dot);
            }
            bool const ok=sc>-1e29f;
            // All candidates rank against the same ballot; an out-of-range kth
            // neighbour receives the original query tile as in the scalar top3.
            int pos=0;
            #pragma unroll
            for(int j=0; j<nc; ++j){
                float const sj=__shfl_sync(0xffffffffu,sc,j);
                int const ij=__shfl_sync(0xffffffffu,cid,j);
                pos+=lex_better(sj,ij,sc,cid);
            }
            unsigned const count=__popc(__ballot_sync(0xffffffffu,ok));
            const int rank = (ok && pos<3) ? pos+1 : (lane==0 ? 0 : -1);
            if(rank>0) sm_tids[rank]=cid;
            if(lane==0 || (lane>count && lane<4)) sm_tids[lane]=q_tile;
            __syncwarp();
            if(lane<4 && ids_out!=nullptr) ids_out[tid_base+lane]=sm_tids[lane];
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
                if (lex_better(m2, s2_id, m1, s1_id) && !lex_better(m3, s3_id, m2, s2_id)) {
                    n1 = s2_id;
                    n2 = lex_better(m1, s1_id, m3, s3_id) ? s1_id : s3_id;
                } else if (lex_better(m3, s3_id, m1, s1_id) && lex_better(m3, s3_id, m2, s2_id)) {
                    n1 = s3_id;
                    n2 = lex_better(m1, s1_id, m2, s2_id) ? s1_id : s2_id;
                } else {
                    n1 = s1_id;
                    n2 = lex_better(m2, s2_id, m3, s3_id) ? s2_id : s3_id;
                }
                sm_cand_id[0] = s1_id; sm_cand_id[1] = s2_id; sm_cand_id[2] = s3_id;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sm_cand_id[3 + k] = __ldg(ids_in + h_off + n1 * 4 + k);
                    sm_cand_id[7 + k] = __ldg(ids_in + h_off + n2 * 4 + k);
                }
            }
            __syncwarp();
            // Only the first occurrence is eligible; lexicographic ties use exact tile ID.
            constexpr int nc = MODE == 0 ? 16 : 11;
            int const cid = lane < nc ? sm_cand_id[lane] : q_tile;
            unsigned const peers = __match_any_sync(0xffffffffu,cid);
            bool const valid = lane < nc && cid != q_tile && __ffs(peers)==lane+1;
            float sc = -1e30f;
            if (valid) {
                float const* k_ptr = k_base + cid * 24;
                float dot = 0.f;
                #pragma unroll
                for (int j=0; j<6; ++j) {
                    float4 const a = __ldg(reinterpret_cast<float4 const*>(q_ptr)+j);
                    float4 const b = __ldg(reinterpret_cast<float4 const*>(k_ptr)+j);
                    dot=fmaf(a.x,b.x,dot);
                    dot=fmaf(a.y,b.y,dot);
                    dot=fmaf(a.z,b.z,dot);
                    dot=fmaf(a.w,b.w,dot);
                }
                int const cy=cid/tw, cx=cid-cy*tw;
                float const dy=static_cast<float>(cy-qy),dx=static_cast<float>(cx-qx);
                float const dist=sqrtf(dy*dy+dx*dx+1e-12f)*(1.f/16.f);
                sc=fmaf(-(MODE==0 ? .12f : .04f),dist,dot);
            }
            bool const ok=sc>-1e29f;
            // All candidates rank against the same ballot; an out-of-range kth
            // neighbour receives the original query tile as in the scalar top3.
            int pos=0;
            #pragma unroll
            for(int j=0; j<nc; ++j){
                float const sj=__shfl_sync(0xffffffffu,sc,j);
                int const ij=__shfl_sync(0xffffffffu,cid,j);
                pos+=lex_better(sj,ij,sc,cid);
            }
            unsigned const count=__popc(__ballot_sync(0xffffffffu,ok));
            const int rank = (ok && pos<3) ? pos+1 : (lane==0 ? 0 : -1);
            if(rank>0) sm_tids[rank]=cid;
            if(lane==0 || (lane>count && lane<4)) sm_tids[lane]=q_tile;
            __syncwarp();
            if(lane<4 && ids_out!=nullptr) ids_out[tid_base+lane]=sm_tids[lane];
        } else {
            if (lane < 4) {
                sm_tids[lane] = __ldg(ids_in + tid_base + lane);
            }
        }
        __syncwarp();
        if (lane < 4) { int id = sm_tids[lane]; sm_org[lane] = (id / 18) * 16 * 288 + (id % 18) * 16; }
        if (lane < 16 && (!EARLY || lane >= 4)) {
            set_rotation(lane >> 2, lane & 3, sm_tids[lane >> 2]);
        }
    } else if constexpr (EARLY) {
        // Warps 1..4 load all Q while warp 0 ranks candidates. One lane owns
        // two complete rows. Issue all eight vector loads before half scaling.
        if (warp <= 4) {
            int const q_base = qy * 16 * W + qx * 16;
            int const u = tid - 32;
            uint4 x[2][4];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int const r = u + 128 * j;
                int const mp = q_base + (r >> 4) * W + (r & 15);
                __half const* q = qkvg + qk_off_packed(mp, ghead * 24);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    x[j][c] = __ldg(reinterpret_cast<uint4 const*>(q + c * 64));
                }
                x[j][3] = __ldg(reinterpret_cast<uint4 const*>(pq_loc + (fhead * 256 + r) * 8));
            }
            __half2 const sc_h = __float2half2_rn(1.4426950408889634f * 0.2041241452319315f);
            unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int const r = u + 128 * j;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 v = x[j][c];
                    v.x = mul_f16x2(v.x, sc_u); v.y = mul_f16x2(v.y, sc_u);
                    v.z = mul_f16x2(v.z, sc_u); v.w = mul_f16x2(v.w, sc_u);
                    *reinterpret_cast<uint4*>(&qs[r][swz32_v2(r, c) * 8]) = v;
                }
            }
        } else {
            // Modes 0/1 unconditionally put q_tile first. Graph mode 2
            // takes IDs directly from those modes; still honor the loaded ID.
            int first = q_tile;
            if constexpr (MODE == 2) first = __ldg(ids_in + tid_base);
            if (warp <= 6) {
                // Warps 5..6: K[0:64,0:24] and V[0:64,0:32] of slab 0.
                int const u = tid - 160;
                int const base = (first / tw) * 16 * W + (first % tw) * 16;
                int const mp = base + (u >> 4) * W + (u & 15);
                __half const* k = qkvg + qk_off_packed(mp, 96 + ghead * 24);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    cp_async_16(&kv[0][0][u][swz32_v2(u, c) * 8], k + c * 64);
                }
                int const c = u & 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int const r = 16 * j + (u >> 2);
                    int const vmp = base + j * W + (u >> 2);
                    cp_async_16(&kv[0][1][r][swz32_v2(r, c) * 8],
                                qkvg + vg_off_packed(M_tot, vmp, 192 + ghead * 32 + c * 8));
                }
                cp_async_commit();
                cp_async_wait<0>();
            } else {
                // Warp 7 owns rotation[0] and the positional K stripe. Keep
                // the ID a runtime operand even when the tile is known to be
                // self: do not fold signed-zero phase products into constants.
                __shared__ volatile int phase_tile;
                float4 cl[2], sl[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int const r = lane + 32 * j;
                    float const* pk_p = pk_loc + (fhead * 256 + r) * 8;
                    cl[j] = __ldg(reinterpret_cast<float4 const*>(pk_p + 0));
                    sl[j] = __ldg(reinterpret_cast<float4 const*>(pk_p + 4));
                }
                if (lane == 0) phase_tile = first;
                __syncwarp();
                if (lane < 4) set_rotation(0, lane, phase_tile);
                __syncwarp();
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
#if FR_IET_CACHE_PK
                    int const v = 2 * (lane + 32 * j);
                    pk_cache[pk_index(v)]     = cl[j];
                    pk_cache[pk_index(v + 1)] = sl[j];
#endif
                    store_pos_k(0, lane + 32 * j, 0, cl[j], sl[j]);
                }
            }
        }
    } else {
        // Overlap self-tile Q staging across warps 1..7 (224 threads) while warp 0 routes!
        __half2 const sc_h = __float2half2_rn(1.4426950408889634f * 0.2041241452319315f);
        unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
        bool const q_whole = ((qy * 16 + 16) <= H) && ((qx * 16 + 16) <= W);
        int const q_base_mp = (qy * 16) * W + (qx * 16);
        for (int i = tid - 32; i < BM * 4; i += (BM - 32)) {
            int const rr = i >> 2, c = i & 3;
            int const mp = q_whole
                ? (q_base_mp + (rr >> 4) * W + (rr & 15))
                : (fr_mirror_idx_pad(qy * 16 + (rr >> 4), H, 0, pb) * W + fr_mirror_idx_pad(qx * 16 + (rr & 15), W, 0, pr));
            uint4 x = (c == 3)
                ? __ldg(reinterpret_cast<uint4 const*>(pq_loc + (fhead * 256 + rr) * 8))
                : __ldg(reinterpret_cast<uint4 const*>(PACK_QK
                    ? (qkvg + qk_off_packed(mp, ghead * 24 + c * 8))
                    : (qkvg + mp * 448 + ghead * 24 + c * 8)));
            if constexpr (HALF_QK) {
                x.x = mul_f16x2(x.x, sc_u); x.y = mul_f16x2(x.y, sc_u);
                x.z = mul_f16x2(x.z, sc_u); x.w = mul_f16x2(x.w, sc_u);
            }
            *reinterpret_cast<uint4*>(&qs[rr][swz32_v2(rr, c) * 8]) = x;
        }
    }
#if FR_IET_CACHE_PK
    if (warp >= 1 && warp <= 4) cp_async_wait<0>();
    asm volatile("" ::: "memory");
#endif
    __syncthreads();

    auto stage = [&](int iter_idx, int slot) FR_LAMBDA_INLINE {
        int const kt = iter_idx >> 2;
        int const slab = iter_idx & 3;

        {
            int const u = tid, r = u >> 2, c = u & 3;
            int const loc_k = slab * 64 + r;
            int const mp = sm_org[kt] + (loc_k >> 4)*288 + (loc_k & 15);
            cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8],
                        PACK_QK ? (qkvg + vg_off_packed(M_tot, mp, 192 + ghead * 32 + c * 8))
                                : (qkvg + mp * 448 + 192 + ghead * 32 + c * 8));
        } if (tid < 192) {
            int const c = tid >> 6, r = tid & 63;
            int const loc_k = slab * 64 + r;
            int const mp = sm_org[kt] + (loc_k >> 4)*288 + (loc_k & 15);
            cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8],
                        PACK_QK ? (qkvg + qk_off_packed(mp, 96 + ghead * 24 + c * 8))
                                : (qkvg + mp * 448 + 96 + ghead * 24 + c * 8));
        } else {
            int const r = tid - 192;
            int const loc_k = slab * 64 + r;
#if FR_IET_CACHE_PK
            float4 const cl4 = pk_cache[pk_index(2 * loc_k)];
            float4 const sl4 = pk_cache[pk_index(2 * loc_k + 1)];
#else
            float const* pk_p = pk_loc + (fhead * 256 + loc_k) * 8;
            float4 const cl4 = __ldg(reinterpret_cast<float4 const*>(pk_p + 0));
            float4 const sl4 = __ldg(reinterpret_cast<float4 const*>(pk_p + 4));
#endif
            store_pos_k(slot, r, kt, cl4, sl4);
        }
        cp_async_commit();
    };
    float smass0[2]={}, smass1[2]={}; constexpr int N=1024;
    unsigned maxlog_h[2] = {0xfbfffbffu,0xfbfffbffu}; float denom0[2]={},denom1[2]={},acc[2][4][4]={};
    if constexpr (!EARLY) {
        stage(0, 0); cp_async_wait<0>(); __syncthreads();
    }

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
#if FR_IET_PAIR_V
        // Keep each slice's own vote, maximum, correction and reduction.
        // The probability bits replace the dead logits in sh0/sh1.
        float scale0[2], scale1[2];
#endif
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
#if FR_IET_PAIR_V
            scale0[num] = corr0;
            scale1[num] = corr1;
#else
            unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
#endif
            __half2 sum0_h = __float2half2_rn(0.f), sum1_h = __float2half2_rn(0.f);
            #pragma unroll
            for (int kk = 0; kk < NKK; ++kk) {
                unsigned a0 = ex2_f16x2(sub_f16x2(sh0[num][kk * 2 + 0], mn0_u));
                unsigned a1 = ex2_f16x2(sub_f16x2(sh1[num][kk * 2 + 0], mn1_u));
                unsigned a2 = ex2_f16x2(sub_f16x2(sh0[num][kk * 2 + 1], mn0_u));
                unsigned a3 = ex2_f16x2(sub_f16x2(sh1[num][kk * 2 + 1], mn1_u));
                sum0_h = __hadd2(sum0_h, __hadd2(*reinterpret_cast<__half2*>(&a0), *reinterpret_cast<__half2*>(&a2)));
                sum1_h = __hadd2(sum1_h, __hadd2(*reinterpret_cast<__half2*>(&a1), *reinterpret_cast<__half2*>(&a3)));
#if FR_IET_PAIR_V
                sh0[num][kk * 2 + 0] = a0; sh1[num][kk * 2 + 0] = a1;
                sh0[num][kk * 2 + 1] = a2; sh1[num][kk * 2 + 1] = a3;
#else
                int const vr = kk * 16 + (lane & 15);
                #pragma unroll
                for (int vj2 = 0; vj2 < 2; ++vj2) {
                    unsigned v0, v1, v2, v3;
                    ldmatrix_x4_trans(v0, v1, v2, v3, &kv[cur_st][1][vr][8 * swz32_v2(vr, vj2 * 2 + (lane >> 4))]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0], a0, a1, a2, a3, v0, v1, pv0[vj2 * 2 + 0], pv1[vj2 * 2 + 0]);
                    mma_m16n8k16_f16(pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1], a0, a1, a2, a3, v2, v3, pv0[vj2 * 2 + 1], pv1[vj2 * 2 + 1]);
                }
#endif
            }
#if !FR_IET_PAIR_V
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                float2 u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                float2 v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                acc[num][vj][0] = fmaf(acc[num][vj][0], corr0, u.x); acc[num][vj][1] = fmaf(acc[num][vj][1], corr0, u.y);
                acc[num][vj][2] = fmaf(acc[num][vj][2], corr1, v.x); acc[num][vj][3] = fmaf(acc[num][vj][3], corr1, v.y);
            }
#endif
            float2 sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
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
#if FR_IET_PAIR_V
        // A V fragment is common to both 16-row slices of this warp.
        // Neither PV accumulator crosses slices. For each (num,vj), the
        // same four K16 MMA steps precede the single FP32 update.
        unsigned pv0[2][4] = {}, pv1[2][4] = {};
        #pragma unroll
        for (int kk = 0; kk < NKK; ++kk) {
            int const vr = kk * 16 + (lane & 15);
            #pragma unroll
            for (int vj2 = 0; vj2 < 2; ++vj2) {
                unsigned v0, v1, v2, v3;
                ldmatrix_x4_trans(v0, v1, v2, v3,
                    &kv[cur_st][1][vr][8 * swz32_v2(vr, vj2 * 2 + (lane >> 4))]);
                #pragma unroll
                for (int num = 0; num < 2; ++num) {
                    int const j = vj2 * 2;
                    unsigned const a0 = sh0[num][kk * 2], a1 = sh1[num][kk * 2];
                    unsigned const a2 = sh0[num][kk * 2 + 1], a3 = sh1[num][kk * 2 + 1];
                    mma_m16n8k16_f16(pv0[num][j], pv1[num][j], a0, a1, a2, a3,
                                      v0, v1, pv0[num][j], pv1[num][j]);
                    mma_m16n8k16_f16(pv0[num][j+1], pv1[num][j+1], a0, a1, a2, a3,
                                      v2, v3, pv0[num][j+1], pv1[num][j+1]);
                }
            }
        }
        #pragma unroll
        for (int num = 0; num < 2; ++num) {
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                float2 const u = __half22float2(h2bits(pv0[num][vj]));
                float2 const v = __half22float2(h2bits(pv1[num][vj]));
                acc[num][vj][0] = fmaf(acc[num][vj][0], scale0[num], u.x);
                acc[num][vj][1] = fmaf(acc[num][vj][1], scale0[num], u.y);
                acc[num][vj][2] = fmaf(acc[num][vj][2], scale1[num], v.x);
                acc[num][vj][3] = fmaf(acc[num][vj][3], scale1[num], v.y);
            }
        }
#endif
        if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
    }

    #pragma unroll
    for(int num=0;num<2;num++){
    int const r0 = (warp+8*num)*16 + (lane >> 2);
    int const r1 = r0 + 8;
        float const inv0=1.0f/denom0[num], inv1=1.0f/denom1[num];

    auto store_ungated = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
        int const q_org_y = (q_tile / tw) * 16;
        int const q_org_x = (q_tile % tw) * 16;
        int const oy = q_org_y + (r_loc >> 4), ox = q_org_x + (r_loc & 15);
        if (oy >= H || ox >= W) return;
        int const mp = oy * W + ox;

        st_u4_cs(out + mp * 128 + ghead * 32 + t4 * 8, yq);
    };
    if constexpr (V_PERM) {
        unsigned o0[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h0 = __floats2half2_rn(acc[num][vj][0] * inv0, acc[num][vj][1] * inv0);
            o0[vj] = *reinterpret_cast<unsigned*>(&h0);
        }
        store_ungated(r0, make_uint4(o0[0], o0[1], o0[2], o0[3]));
        unsigned o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h1 = __floats2half2_rn(acc[num][vj][2] * inv1, acc[num][vj][3] * inv1);
            o1[vj] = *reinterpret_cast<unsigned*>(&h1);
        }
        store_ungated(r1, make_uint4(o1[0], o1[1], o1[2], o1[3]));
    } else {
        unsigned o0[4], o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h0 = __floats2half2_rn(acc[num][vj][0] * inv0, acc[num][vj][1] * inv0);
            __half2 h1 = __floats2half2_rn(acc[num][vj][2] * inv1, acc[num][vj][3] * inv1);
            o0[vj] = *reinterpret_cast<unsigned*>(&h0);
            o1[vj] = *reinterpret_cast<unsigned*>(&h1);
        }
        store_ungated(r0, quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4));
        store_ungated(r1, quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4));
    }

    if constexpr (IS_SEED) {
        tsum[t4][r0] = smass0[num] * inv0;
        tsum[t4][r1] = smass1[num] * inv1;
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

template <bool PACK_QK, bool V_PERM, bool HALF_QK = true>
static inline void launch_iet_far(
    int mode, int emit_ids, int H, int W, int th, int tw,
    __half const* qkvg, __half const* pq_loc, float const* pk_loc, float const* freq_in,
    void* workspace, void const* const* in, void* const* out, __half* yo, cudaStream_t stream) {
    int const nt = th * tw;
    if (mode == 0) {
        float* dq = static_cast<float*>(workspace);
        float* dk = dq + static_cast<size_t>(2) * nt * 24;
        iet_far_v2_kernel<0, PACK_QK, V_PERM, HALF_QK><<<dim3(nt, 2, 1), 256, 0, stream>>>(
            qkvg, pq_loc, pk_loc, freq_in, dq, dk, nullptr, nullptr,
            static_cast<int32_t*>(out[1]), static_cast<float*>(out[2]), yo, H, W, th, tw);
    } else if (mode == 1) {
        float* dq = static_cast<float*>(workspace);
        float* dk = dq + static_cast<size_t>(2) * nt * 24;
        iet_far_v2_kernel<1, PACK_QK, V_PERM, HALF_QK><<<dim3(nt, 2, 1), 256, 0, stream>>>(
            qkvg, pq_loc, pk_loc, freq_in, dq, dk,
            static_cast<int32_t const*>(in[6]), static_cast<float const*>(in[7]),
            emit_ids ? static_cast<int32_t*>(out[1]) : nullptr, nullptr, yo, H, W, th, tw);
    } else {
        iet_far_v2_kernel<2, PACK_QK, V_PERM, HALF_QK><<<dim3(nt, 2, 1), 256, 0, stream>>>(
            qkvg, pq_loc, pk_loc, freq_in, nullptr, nullptr,
            static_cast<int32_t const*>(in[6]), nullptr, nullptr, nullptr, yo, H, W, th, tw);
    }
}

static inline void dispatch_iet_far(
    int half_qk, int eff_pack_qk, int v_perm,
    int mode, int emit_ids, int H, int W, int th, int tw,
    __half const* qkvg, __half const* pq_loc, float const* pk_loc, float const* freq_in,
    void* workspace, void const* const* in, void* const* out, __half* yo, cudaStream_t stream) {
    // Only the verified packed SM120 specialization can be reached after enqueue checks.
    launch_iet_far<true, true, true>(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
}



// Fused NormGemm + IETv2 Bifocal plugin (FR4R_TileRoutedBlock):
//   - On low-L2 SM80+ (e.g. RTX 3080): runs norm_gemm_near2_fused_kernel (writes Far QKVG + Near O)
//     followed directly by IET descriptor pool + iet_far_v2 on a single stream!
//   - On large-L2 (RTX 4080/5090), SM75, or unpacked-QK (M%8!=0): runs exact NormGemm + aux_stream IET Far + Near!
class TileRoutedBlockPlugin final : public IPluginV3,
                                     public IPluginV3OneCore,
                                     public IPluginV3OneBuild,
                                     public IPluginV3OneRuntime {
    int near_shift_, mode_, emit_ids_, pack_qk_{1}, v_perm_{1}, hwc8_{1}, half_qk_{1}, qk_norm_{0};
    int l2_bytes_{64 * 1024 * 1024}, sm_major_{0};
    PluginField f_[8];
    PluginFieldCollection fc_{8, f_};
    cudaStream_t aux_stream_{nullptr};
    cudaEvent_t ev_start_{nullptr}, ev_done_{nullptr};

public:
    TileRoutedBlockPlugin(int near_shift, int mode, int emit_ids, int pqk = 1, int vp = 1, int hwc8 = 1, int hq = 1, int qn = 0)
        : near_shift_(near_shift), mode_(mode), emit_ids_(emit_ids), pack_qk_(pqk), v_perm_(vp), hwc8_(hwc8), half_qk_(hq), qk_norm_(qn) {
        f_[0] = {"near_shift", &near_shift_, PluginFieldType::kINT32, 1};
        f_[1] = {"mode",       &mode_,       PluginFieldType::kINT32, 1};
        f_[2] = {"emit_ids",   &emit_ids_,   PluginFieldType::kINT32, 1};
        f_[3] = {"pack_qk",    &pack_qk_,    PluginFieldType::kINT32, 1};
        f_[4] = {"v_perm",     &v_perm_,     PluginFieldType::kINT32, 1};
        f_[5] = {"hwc8",       &hwc8_,       PluginFieldType::kINT32, 1};
        f_[6] = {"half_qk",    &half_qk_,    PluginFieldType::kINT32, 1};
        f_[7] = {"qk_norm",    &qk_norm_,    PluginFieldType::kINT32, 1};
    }
    ~TileRoutedBlockPlugin() noexcept override {
        if (aux_stream_) cudaStreamDestroy(aux_stream_);
        if (ev_start_)   cudaEventDestroy(ev_start_);
        if (ev_done_)    cudaEventDestroy(ev_done_);
    }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override {
        return new (std::nothrow) TileRoutedBlockPlugin(near_shift_, mode_, emit_ids_, pack_qk_, v_perm_, hwc8_, half_qk_, qk_norm_);
    }
    char const* getPluginName() const noexcept override { return "FR4R_TileRoutedBlock"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }

    int32_t getNbOutputs() const noexcept override {
        if (mode_ == 0) return 3;
        if (mode_ == 1) return emit_ids_ ? 2 : 1;
        return 1;
    }
    int32_t getOutputDataTypes(DataType* out, int32_t nb, DataType const*, int32_t) const noexcept override {
        int32_t need = getNbOutputs();
        if (nb < need) return 1;
        out[0] = DataType::kHALF;
        if (mode_ == 0) {
            out[1] = DataType::kINT32;
            out[2] = DataType::kFLOAT;
        } else if (mode_ == 1 && emit_ids_) {
            out[1] = DataType::kINT32;
        }
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t,
                            DimsExprs* out, int32_t, IExprBuilder& eb) noexcept override {
        out[0] = in[0];
        if (mode_ == 0 || (mode_ == 1 && emit_ids_)) {
            auto const* th_e = eb.operation(DimensionOperation::kCEIL_DIV, *in[0].d[hwc8_ ? 2 : 1], *eb.constant(16));
            auto const* tw_e = eb.operation(DimensionOperation::kCEIL_DIV, *in[0].d[hwc8_ ? 3 : 2], *eb.constant(16));
            auto const* nt_e = eb.operation(DimensionOperation::kPROD, *th_e, *tw_e);
            out[1].nbDims = 3;
            out[1].d[0] = eb.constant(2);
            out[1].d[1] = nt_e;
            out[1].d[2] = eb.constant(4);
            if (mode_ == 0) {
                out[2].nbDims = 3;
                out[2].d[0] = eb.constant(2);
                out[2].d[1] = nt_e;
                out[2].d[2] = eb.constant(4);
            }
        }
        return 0;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t nbIn, int32_t) noexcept override {
        bool const is_act = (pos == 0 || pos == nbIn);
        if (is_act ? !fr_match_nhwc_fmt(pos, io, 0, hwc8_ != 0) : (io[pos].desc.format != TensorFormat::kLINEAR)) return false;
        if (pos < nbIn) {
            if (pos <= 7) return io[pos].desc.type == DataType::kHALF;
            if (pos == 8 || pos == 9) return io[pos].desc.type == DataType::kFLOAT;
            if (pos == 10) return io[pos].desc.type == DataType::kINT32;
            if (pos == 11) return io[pos].desc.type == DataType::kFLOAT;
            return false;
        }
        int const opos = pos - nbIn;
        if (opos == 0) return io[pos].desc.type == DataType::kHALF;
        if (opos == 1) return io[pos].desc.type == DataType::kINT32;
        if (opos == 2) return io[pos].desc.type == DataType::kFLOAT;
        return false;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbIn, DynamicPluginTensorDesc const*, int32_t nbOut) noexcept override {
        int const req_in = (mode_ == 0) ? 10 : (mode_ == 1 ? 12 : 11);
        if (!in || nbIn != req_in || nbOut != getNbOutputs()) return 1;
        if (in[0].desc.dims.nbDims != 4 || in[0].desc.dims.d[0] != 1 || in[0].desc.dims.d[hwc8_ ? 1 : 3] != 128) return 1;
        if ((mode_==0 && !emit_ids_) || hwc8_ || !pack_qk_ || !half_qk_ || qk_norm_ || !v_perm_ ||
            in[0].desc.dims.d[1]!=288 || in[0].desc.dims.d[2]!=288 ||
            mode_<0 || mode_>2 || (near_shift_!=0 && near_shift_!=4)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int64_t maxH = in[0].max.d[hd] > 0 ? in[0].max.d[hd] : in[0].desc.dims.d[hd];
        int64_t maxW = in[0].max.d[wd] > 0 ? in[0].max.d[wd] : in[0].desc.dims.d[wd];
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const qkvg_bytes = align256(static_cast<size_t>(maxH) * static_cast<size_t>(maxW) * 320u * sizeof(__half));
        size_t desc_bytes = 0;
        if (mode_ != 2) {
            size_t const max_nt = static_cast<size_t>((maxH + 15) / 16) * static_cast<size_t>((maxW + 15) / 16);
            desc_bytes = align256(2 * 2 * max_nt * 24 * sizeof(float));
        }
        return qkvg_bytes + desc_bytes;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        {
            int dev = 0, l2 = 64 * 1024 * 1024, maj = 0;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            }
            l2_bytes_ = (l2 > 0) ? l2 : (64 * 1024 * 1024);
            sm_major_ = maj;
        }
        if (sm_major_ != 12 || lg_norm_gemm_host::init_norm_gemm_attn() != 0) return 1;
        // Per loaded CUDA image; process-global GNU-unique statics mask later modules.
        if (cudaFuncSetAttribute(iet_far_v2_kernel<0, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess ||
            cudaFuncSetAttribute(iet_far_v2_kernel<1, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess ||
            cudaFuncSetAttribute(iet_far_v2_kernel<2, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) return 1;
        if (!aux_stream_) {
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
        return 0;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]);
        int const W = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const th = (H + 15) / 16, tw = (W + 15) / 16;
        int const M = H * W;
        int const eff_pack_qk = (pack_qk_ && ((M & 7) == 0)) ? 1 : 0;

        auto const* X       = static_cast<__half const*>(in[0]);
        auto const* ng_lw   = static_cast<__half const*>(in[1]);
        auto const* ng_lb   = static_cast<__half const*>(in[2]);
        auto const* ng_W    = static_cast<__half const*>(in[3]);
        auto const* ng_B    = static_cast<__half const*>(in[4]);
        auto const* pqn     = static_cast<__half const*>(in[5]);
        auto const* pkn     = static_cast<__half const*>(in[6]);
        auto const* pq_loc  = static_cast<__half const*>(in[7]);
        auto const* pk_loc  = static_cast<float  const*>(in[8]);
        auto const* freq_in = static_cast<float  const*>(in[9]);
        auto* yo = static_cast<__half*>(out[0]);

        if (hwc8_ || !eff_pack_qk || !half_qk_ || qk_norm_ || !v_perm_ || H!=288 || W!=288) return 1;
        size_t const qkvg_bytes = align256(static_cast<size_t>(M) * 320u * sizeof(__half));
        auto* qkvg_ws = static_cast<__half*>(workspace);
        void* desc_ws = static_cast<char*>(workspace) + qkvg_bytes;

        void const* iet_in[8] = {
            qkvg_ws, in[5], in[6], in[7], in[8], in[9],
            (mode_ != 0) ? in[10] : nullptr,
            (mode_ == 1) ? in[11] : nullptr
        };

        if (lg_norm_gemm_host::launch_norm_gemm_attn(X, ng_lw, ng_lb, ng_W, ng_B, qkvg_ws, M, eff_pack_qk, stream, qk_norm_) != 0) return 1;
        if (mode_ != 2) {
            int const count = th * tw;
            float* dq = static_cast<float*>(desc_ws);
            float* dk = dq + static_cast<size_t>(2) * count * 24;
            iet_v2_pool_desc_kernel<true><<<dim3(count, 2, 1), 256, 0, stream>>>(
                    qkvg_ws, dq, dk, H, W, th, tw);
        }
        if (cudaEventRecord(ev_start_, stream) != cudaSuccess) return 1;
        if (cudaStreamWaitEvent(aux_stream_, ev_start_, 0) != cudaSuccess) return 1;

        dispatch_iet_far(half_qk_, eff_pack_qk, v_perm_, mode_, emit_ids_, H, W, th, tw, qkvg_ws, pq_loc, pk_loc, freq_in, desc_ws, iet_in, out, yo, aux_stream_);
        int const nsh = near_shift_ ? 4 : 0;
        int const nwin = ((H+nsh+7)>>3) * ((W+nsh+7)>>3);
        lg_attn_near_host::launch_near_band(2, nsh, eff_pack_qk, v_perm_, qkvg_ws, pqn, pkn, yo, H, W, 0, nwin, 0, M, -1, stream);

        if (cudaEventRecord(ev_done_, aux_stream_) != cudaSuccess) return 1;
        if (cudaStreamWaitEvent(stream, ev_done_, 0) != cudaSuccess) return 1;
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
};

class TileRoutedBlockCreator final : public IPluginCreatorV3One {
    PluginField f_[8];
    PluginFieldCollection fc_{8, f_};
public:
    TileRoutedBlockCreator() {
        f_[0] = {"near_shift", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"mode",       nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"emit_ids",   nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"pack_qk",    nullptr, PluginFieldType::kINT32, 1};
        f_[4] = {"v_perm",     nullptr, PluginFieldType::kINT32, 1};
        f_[5] = {"hwc8",       nullptr, PluginFieldType::kINT32, 1};
        f_[6] = {"half_qk",    nullptr, PluginFieldType::kINT32, 1};
        f_[7] = {"qk_norm",    nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR4R_TileRoutedBlock"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int ns = 0, md = 0, em = 1, pqk = 1, vp = 1, hwc8 = 1, hq = 1, qn = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int v = *static_cast<int const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
                else if (!std::strcmp(fc->fields[i].name, "mode")) md = v;
                else if (!std::strcmp(fc->fields[i].name, "emit_ids")) em = v;
                else if (!std::strcmp(fc->fields[i].name, "pack_qk")) pqk = v;
                else if (!std::strcmp(fc->fields[i].name, "v_perm")) vp = v;
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) hwc8 = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) hq = v;
                else if (!std::strcmp(fc->fields[i].name, "qk_norm")) qn = v;
            }
        }
        return new (std::nothrow) TileRoutedBlockPlugin(ns, md, em, pqk, vp, hwc8, hq, qn);
    }
};

static TileRoutedBlockCreator g_super_iet_creator;

void collect_creators(nvinfer1::IPluginCreatorInterface** dst, int32_t& idx) noexcept {

    dst[idx++] = &g_super_iet_creator;
}
}  // namespace fr_tile_routed_attn

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    static nvinfer1::IPluginCreatorInterface* cs[5];
    int32_t idx = 0;
    fr_tile_routed_attn::collect_creators(cs, idx);
    nb = idx;
    return cs;
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
