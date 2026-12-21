#include "fr_plugin_common.h"
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

// =========================================================================
// Flash-IET Tile-Routed Attention (Route Chaining: Seed -> Reuse -> Explore -> Reuse)
// Pure-CUDA Multi-Arch (SM75, SM80, SM86, SM89, SM120 + PTX) Zero-Spill TRT Plugin
//   - Fixed 288x288 fast path + arbitrary (H, W) dynamic path (supports freq [2,4,2] or axis_cs)
// =========================================================================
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
    __half const* row = qkvg + static_cast<size_t>(mp) * 448;

    __shared__ float sm_q[8][24];
    __shared__ float sm_k[8][24];

    #pragma unroll
    for (int grp = 0; grp < 3; ++grp) {
        uint4 qv4 = __ldg(reinterpret_cast<uint4 const*>(
            PACK_QK ? (qkvg + qk_off_packed(mp, ghead * 24 + grp * 8)) : (row + ghead * 24 + grp * 8)));
        uint4 kv4 = __ldg(reinterpret_cast<uint4 const*>(
            PACK_QK ? (qkvg + qk_off_packed(mp, 96 + ghead * 24 + grp * 8)) : (row + 96 + ghead * 24 + grp * 8)));
        __half2 const* qh = reinterpret_cast<__half2 const*>(&qv4);
        __half2 const* kh = reinterpret_cast<__half2 const*>(&kv4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 qf = __half22float2(qh[j]);
            float2 kf = __half22float2(kh[j]);
            float q0 = qf.x, q1 = qf.y, k0 = kf.x, k1 = kf.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q0 += __shfl_down_sync(0xffffffffu, q0, off);
                q1 += __shfl_down_sync(0xffffffffu, q1, off);
                k0 += __shfl_down_sync(0xffffffffu, k0, off);
                k1 += __shfl_down_sync(0xffffffffu, k1, off);
            }
            if (lane == 0) {
                sm_q[warp][grp * 8 + j * 2 + 0] = q0;
                sm_q[warp][grp * 8 + j * 2 + 1] = q1;
                sm_k[warp][grp * 8 + j * 2 + 0] = k0;
                sm_k[warp][grp * 8 + j * 2 + 1] = k1;
            }
        }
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

template <int MODE, bool PACK_QK, bool V_PERM, bool HALF_QK = true>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
__global__ __launch_bounds__(512, (HALF_QK && V_PERM && (MODE != 0 || PACK_QK)) ? 2 : 1)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
__global__ __launch_bounds__(512, (HALF_QK && V_PERM && MODE != 0) ? 2 : 1)
#else
__global__ __launch_bounds__(512, 1)
#endif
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
    int H, int W, int th, int tw) {
    constexpr int BM = 256, BN = 64, NJ = 8, NKK = 4;
    constexpr bool IS_SEED = (MODE == 0);
#ifdef __CUDA_ARCH__
    constexpr bool REGS = HALF_QK && ((__CUDA_ARCH__ == 750) || (__CUDA_ARCH__ >= 1200 && PACK_QK));
#else
    constexpr bool REGS = false;
#endif
    int const nt = th * tw;
    int const M_tot = H * W;
    int const pb = th * 16 - H;
    int const pr = tw * 16 - W;

    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t4 = lane & 3;
    int const q_tile = blockIdx.x, fhead = blockIdx.y, ghead = 2 + fhead;
    int const qy = q_tile / tw, qx = q_tile - qy * tw;

    __shared__ __align__(16) __half kv[2][2][BN][32];
    __shared__ __align__(16) __half qs[BM][32];
    __shared__ volatile float od[REGS ? 1 : 4][REGS ? 1 : BM * 2];
    __shared__ float tsum[IS_SEED ? 4 : 1][IS_SEED ? BM : 1];
    __shared__ __align__(16) float sm_rot[4][8];
    __shared__ int sm_kpy[4][16];
    __shared__ int sm_kpx[4][16];
    __shared__ int sm_cand_id[(MODE == 2) ? 1 : 16];
    __shared__ float sm_cand_sc[(MODE == 2) ? 1 : 16];
    __shared__ int sm_tids[4];

    if constexpr (!REGS) {
        od[0][tid] = -1e30f; od[1][tid] = -1e30f; od[2][tid] = 0.f; od[3][tid] = 0.f;
    }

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
            if (lane < 16) {
                int const cid = sm_cand_id[lane];
                bool valid = (cid != q_tile);
                for (int p = 0; p < lane; ++p) {
                    if (sm_cand_id[p] == cid) { valid = false; break; }
                }
                float sc = -1e30f;
                if (valid) {
                    float const* k_ptr = k_base + cid * 24;
                    float dot = 0.f;
                    #pragma unroll 4
                    for (int d = 0; d < 24; ++d) dot = fmaf(__ldg(q_ptr + d), __ldg(k_ptr + d), dot);
                    int const cy = cid / tw, cx = cid - cy * tw;
                    float dy = static_cast<float>(cy - qy), dx = static_cast<float>(cx - qx);
                    float dist = sqrtf(dy * dy + dx * dx + 1e-12f) * (1.0f / 16.0f);
                    sc = dot - 0.12f * dist;
                }
                sm_cand_sc[lane] = sc;
            }
            __syncwarp();
            if (lane == 0) {
                float s0 = -1e30f, s1 = -1e30f, s2 = -1e30f;
                int i0 = q_tile, i1 = q_tile, i2 = q_tile;
                #pragma unroll 1
                for (int c = 0; c < 16; ++c) {
                    float sc = sm_cand_sc[c];
                    if (sc > -1e29f) insert_top3(sc, sm_cand_id[c], s0, i0, s1, i1, s2, i2);
                }
                sm_tids[0] = q_tile; sm_tids[1] = i0; sm_tids[2] = i1; sm_tids[3] = i2;
                int4 out_v = make_int4(q_tile, i0, i1, i2);
                *reinterpret_cast<int4*>(ids_out + tid_base) = out_v;
            }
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
            if (lane < 11) {
                int const cid = sm_cand_id[lane];
                bool valid = (cid != q_tile);
                for (int p = 0; p < lane; ++p) {
                    if (sm_cand_id[p] == cid) { valid = false; break; }
                }
                float sc = -1e30f;
                if (valid) {
                    float const* k_ptr = k_base + cid * 24;
                    float dot = 0.f;
                    #pragma unroll 4
                    for (int d = 0; d < 24; ++d) dot = fmaf(__ldg(q_ptr + d), __ldg(k_ptr + d), dot);
                    int const cy = cid / tw, cx = cid - cy * tw;
                    float dy = static_cast<float>(cy - qy), dx = static_cast<float>(cx - qx);
                    float dist = sqrtf(dy * dy + dx * dx + 1e-12f) * (1.0f / 16.0f);
                    sc = dot - 0.04f * dist;
                }
                sm_cand_sc[lane] = sc;
            }
            __syncwarp();
            if (lane == 0) {
                float s0 = -1e30f, s1 = -1e30f, s2 = -1e30f;
                int i0 = q_tile, i1 = q_tile, i2 = q_tile;
                #pragma unroll 1
                for (int c = 0; c < 11; ++c) {
                    float sc = sm_cand_sc[c];
                    if (sc > -1e29f) insert_top3(sc, sm_cand_id[c], s0, i0, s1, i1, s2, i2);
                }
                sm_tids[0] = q_tile; sm_tids[1] = i0; sm_tids[2] = i1; sm_tids[3] = i2;
                if (ids_out != nullptr) {
                    int4 out_v = make_int4(q_tile, i0, i1, i2);
                    *reinterpret_cast<int4*>(ids_out + tid_base) = out_v;
                }
            }
        } else {
            if (lane < 4) {
                sm_tids[lane] = __ldg(ids_in + tid_base + lane);
            }
        }
        __syncwarp();
        if (lane < 4) {
            int const kt = lane;
            int const k_tile = sm_tids[kt];
            int const ky = k_tile / tw, kx = k_tile - ky * tw;
            float const* fp = freq_in + fhead * 8;
            float const dy16 = static_cast<float>(ky - qy) * 16.0f;
            float const dx16 = static_cast<float>(kx - qx) * 16.0f;
            #pragma unroll 1
            for (int f = 0; f < 4; ++f) {
                float phi = dy16 * __ldg(fp + f * 2 + 0) + dx16 * __ldg(fp + f * 2 + 1);
                phi -= rintf(phi * 0.15915494309189534f) * 6.2831853071795865f;
                sm_rot[kt][f]     = __cosf(phi);
                sm_rot[kt][f + 4] = __sinf(phi);
            }
        }
        if (lane < 16) {
            #pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                int const k_tile = sm_tids[kt];
                int const ky = k_tile / tw, kx = k_tile - ky * tw;
                sm_kpy[kt][lane] = fr_mirror_idx_pad(ky * 16 + lane, H, 0, pb) * W;
                sm_kpx[kt][lane] = fr_mirror_idx_pad(kx * 16 + lane, W, 0, pr);
            }
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    else {
        // Overlap self-tile Q staging across warps 1..15 (480 threads) while warp 0 routes!
        __half2 const sc_h = __float2half2_rn(1.4426950408889634f * 0.2041241452319315f);
        unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
        bool const q_whole = ((qy * 16 + 16) <= H) && ((qx * 16 + 16) <= W);
        int const q_base_mp = (qy * 16) * W + (qx * 16);
        for (int i = tid - 32; i < BM * 4; i += (BM * 2 - 32)) {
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
    __syncthreads();
#else
    __syncthreads();
    {
        __half2 const sc_h = __float2half2_rn(1.4426950408889634f * 0.2041241452319315f);
        unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
        #pragma unroll
        for (int i = tid; i < BM * 4; i += BM * 2) {
            int const rr = i >> 2, c = i & 3;
            int const mp = sm_kpy[0][rr >> 4] + sm_kpx[0][rr & 15];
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
#endif

    auto stage = [&](int iter_idx, int slot) FR_LAMBDA_INLINE {
        int const kt = iter_idx >> 2;
        int const slab = iter_idx & 3;

        if (tid >= 256) {
            int const u = tid - 256, r = u >> 2, c = u & 3;
            int const loc_k = slab * 64 + r;
            int const mp = sm_kpy[kt][loc_k >> 4] + sm_kpx[kt][loc_k & 15];
            cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8],
                        PACK_QK ? (qkvg + vg_off_packed(M_tot, mp, 192 + ghead * 32 + c * 8))
                                : (qkvg + mp * 448 + 192 + ghead * 32 + c * 8));
        } else if (tid < 192) {
            int const c = tid >> 6, r = tid & 63;
            int const loc_k = slab * 64 + r;
            int const mp = sm_kpy[kt][loc_k >> 4] + sm_kpx[kt][loc_k & 15];
            cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8],
                        PACK_QK ? (qkvg + qk_off_packed(mp, 96 + ghead * 24 + c * 8))
                                : (qkvg + mp * 448 + 96 + ghead * 24 + c * 8));
        } else {
            int const r = tid - 192;
            int const loc_k = slab * 64 + r;
            float const* pk_p = pk_loc + (fhead * 256 + loc_k) * 8;
            float4 const cl4 = __ldg(reinterpret_cast<float4 const*>(pk_p + 0));
            float4 const sl4 = __ldg(reinterpret_cast<float4 const*>(pk_p + 4));
            float4 const rc4 = *reinterpret_cast<float4 const*>(&sm_rot[kt][0]);
            float4 const rs4 = *reinterpret_cast<float4 const*>(&sm_rot[kt][4]);
            __half2 h_out[4];
            h_out[0] = __floats2half2_rn(fmaf(cl4.x, rc4.x, -sl4.x * rs4.x), fmaf(cl4.y, rc4.y, -sl4.y * rs4.y));
            h_out[1] = __floats2half2_rn(fmaf(cl4.z, rc4.z, -sl4.z * rs4.z), fmaf(cl4.w, rc4.w, -sl4.w * rs4.w));
            h_out[2] = __floats2half2_rn(fmaf(sl4.x, rc4.x,  cl4.x * rs4.x), fmaf(sl4.y, rc4.y,  cl4.y * rs4.y));
            h_out[3] = __floats2half2_rn(fmaf(sl4.z, rc4.z,  cl4.z * rs4.z), fmaf(sl4.w, rc4.w,  cl4.w * rs4.w));
            *reinterpret_cast<uint4*>(&kv[slot][0][r][swz32_v2(r, 3) * 8]) = *reinterpret_cast<uint4*>(h_out);
        }
        cp_async_commit();
    };

    float maxlog0 = -1e30f, maxlog1 = -1e30f, denom0 = 0.f, denom1 = 0.f;
    float smass0 = 0.f, smass1 = 0.f;
    float acc[4][4] = {};

    stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    unsigned q_reg[2][4];
    {
        int const rr = warp * 16 + (lane & 15);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            ldmatrix_x4(q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3],
                        &qs[rr][swz32_v2(rr, kh * 2 + (lane >> 4)) * 8]);
        }
    }
#endif

    #pragma unroll 1
    for (int iter = 0; iter < 16; ++iter) {
        int const cur_st = iter & 1;
        if (iter + 1 < 16) stage(iter + 1, cur_st ^ 1);

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1200)
        unsigned q_reg[2][4];
        {
            int const rr = warp * 16 + (lane & 15);
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                ldmatrix_x4(q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3],
                            &qs[rr][swz32_v2(rr, kh * 2 + (lane >> 4)) * 8]);
            }
        }
#endif

        if constexpr (HALF_QK) {
            unsigned sh0[NJ], sh1[NJ];
            unsigned m0_h = 0xfbffu | (0xfbffu << 16), m1_h = m0_h;
            #pragma unroll
            for (int nj2 = 0; nj2 < NJ / 2; ++nj2) {
                unsigned d0a = 0u, d1a = 0u, d0b = 0u, d1b = 0u;
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned k0, k1, k2, k3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                    int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
                    ldmatrix_x4(k0, k1, k2, k3,
                                &kv[cur_st][0][kr][8 * swz32_v2(kr, kh * 2 + ((lane >> 3) & 1))]);
                    mma_m16n8k16_f16(d0a, d1a, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k1, d0a, d1a);
                    mma_m16n8k16_f16(d0b, d1b, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k2, k3, d0b, d1b);
#else
                    ldmatrix_x4(k0, k1, k2, k3,
                                &kv[cur_st][0][nj2 * 16 + (lane & 15)][8 * swz32_v2(nj2 * 16 + (lane & 15), kh * 2 + (lane >> 4))]);
                    mma_m16n8k16_f16(d0a, d1a, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k2, d0a, d1a);
                    mma_m16n8k16_f16(d0b, d1b, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k1, k3, d0b, d1b);
#endif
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
            float2 mf = __half22float2(*reinterpret_cast<__half2*>(&pm));
            float m0 = mf.x, m1 = mf.y;
#else
            float2 mf0 = __half22float2(*reinterpret_cast<__half2*>(&m0_h));
            float2 mf1 = __half22float2(*reinterpret_cast<__half2*>(&m1_h));
            float m0 = fmaxf(mf0.x, mf0.y), m1 = fmaxf(mf1.x, mf1.y);
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
#endif

            float mn0, mn1, corr0, corr1;
            if constexpr (REGS) {
                bool const c0 = (m0 > maxlog0), c1 = (m1 > maxlog1);
                mn0 = c0 ? m0 : maxlog0; mn1 = c1 ? m1 : maxlog1;
                corr0 = c0 ? exp2f(maxlog0 - mn0) : 1.0f;
                corr1 = c1 ? exp2f(maxlog1 - mn1) : 1.0f;
                maxlog0 = mn0; maxlog1 = mn1;
            } else {
                float om0 = od[0][tid], om1 = od[1][tid];
                bool const c0 = (m0 > om0), c1 = (m1 > om1);
                mn0 = c0 ? m0 : om0; mn1 = c1 ? m1 : om1;
                corr0 = c0 ? exp2f(om0 - mn0) : 1.0f;
                corr1 = c1 ? exp2f(om1 - mn1) : 1.0f;
                if (c0) od[0][tid] = mn0;
                if (c1) od[1][tid] = mn1;
            }

            __half2 mn0_h2 = __float2half2_rn(mn0), mn1_h2 = __float2half2_rn(mn1);
            unsigned const mn0_u = *reinterpret_cast<unsigned*>(&mn0_h2);
            unsigned const mn1_u = *reinterpret_cast<unsigned*>(&mn1_h2);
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
                #pragma unroll
                for (int vj2 = 0; vj2 < 2; ++vj2) {
                    unsigned v0, v1, v2, v3;
                    ldmatrix_x4_trans(v0, v1, v2, v3,
                                      &kv[cur_st][1][kk * 16 + (lane & 15)][8 * swz32_v2(kk * 16 + (lane & 15), vj2 * 2 + (lane >> 4))]);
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
            float2 sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
            float sum0 = sf0.x + sf0.y, sum1 = sf1.x + sf1.y;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

            if constexpr (REGS) {
                denom0 = fmaf(denom0, corr0, sum0); denom1 = fmaf(denom1, corr1, sum1);
            } else {
                od[2][tid] = fmaf(od[2][tid], corr0, sum0); od[3][tid] = fmaf(od[3][tid], corr1, sum1);
            }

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
        } else {
            constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
            float sr0[16], sr1[16];
            float m0 = -1e30f, m1 = -1e30f;
            #pragma unroll
            for (int nj2 = 0; nj2 < NJ / 2; ++nj2) {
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
            float const om0 = od[0][tid], om1 = od[1][tid];
            bool const c0 = (m0 > om0), c1 = (m1 > om1);
            float const mn0 = c0 ? m0 : om0, mn1 = c1 ? m1 : om1;
            float const corr0 = c0 ? exp2f(om0 - mn0) : 1.0f;
            float const corr1 = c1 ? exp2f(om1 - mn1) : 1.0f;
            if (c0) od[0][tid] = mn0;
            if (c1) od[1][tid] = mn1;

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
                    ldmatrix_x4_trans(v0, v1, v2, v3,
                                      &kv[cur_st][1][vr][8 * swz32_v2(vr, vj2 * 2 + (lane >> 4))]);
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
        }

        if (iter + 1 < 16) { cp_async_wait<0>(); __syncthreads(); }
    }

    float inv0, inv1;
    if constexpr (REGS) { inv0 = 1.0f / denom0; inv1 = 1.0f / denom1; }
    else                { inv0 = 1.0f / od[2][tid]; inv1 = 1.0f / od[3][tid]; }

    int const r0 = warp * 16 + (lane >> 2);
    int const r1 = r0 + 8;

    auto gate_store = [&](int r_loc, uint4 yq) FR_LAMBDA_INLINE {
        int const q_org_y = (q_tile / tw) * 16;
        int const q_org_x = (q_tile % tw) * 16;
        int const oy = q_org_y + (r_loc >> 4), ox = q_org_x + (r_loc & 15);
        if (oy >= H || ox >= W) return;
        int const mp = oy * W + ox;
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
        st_u4_cs(out + mp * 128 + ghead * 32 + t4 * 8, yq);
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

    if constexpr (IS_SEED) {
        tsum[t4][r0] = smass0 * inv0;
        tsum[t4][r1] = smass1 * inv1;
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
        iet_v2_pool_desc_kernel<PACK_QK><<<dim3(nt, 2, 1), 256, 0, stream>>>(qkvg, dq, dk, H, W, th, tw);
        iet_far_v2_kernel<0, PACK_QK, V_PERM, HALF_QK><<<dim3(nt, 2, 1), 512, 0, stream>>>(
            qkvg, pq_loc, pk_loc, freq_in, dq, dk, nullptr, nullptr,
            static_cast<int32_t*>(out[1]), static_cast<float*>(out[2]), yo, H, W, th, tw);
    } else if (mode == 1) {
        float* dq = static_cast<float*>(workspace);
        float* dk = dq + static_cast<size_t>(2) * nt * 24;
        iet_v2_pool_desc_kernel<PACK_QK><<<dim3(nt, 2, 1), 256, 0, stream>>>(qkvg, dq, dk, H, W, th, tw);
        iet_far_v2_kernel<1, PACK_QK, V_PERM, HALF_QK><<<dim3(nt, 2, 1), 512, 0, stream>>>(
            qkvg, pq_loc, pk_loc, freq_in, dq, dk,
            static_cast<int32_t const*>(in[6]), static_cast<float const*>(in[7]),
            emit_ids ? static_cast<int32_t*>(out[1]) : nullptr, nullptr, yo, H, W, th, tw);
    } else {
        iet_far_v2_kernel<2, PACK_QK, V_PERM, HALF_QK><<<dim3(nt, 2, 1), 512, 0, stream>>>(
            qkvg, pq_loc, pk_loc, freq_in, nullptr, nullptr,
            static_cast<int32_t const*>(in[6]), nullptr, nullptr, nullptr, yo, H, W, th, tw);
    }
}

static inline void dispatch_iet_far(
    int half_qk, int eff_pack_qk, int v_perm,
    int mode, int emit_ids, int H, int W, int th, int tw,
    __half const* qkvg, __half const* pq_loc, float const* pk_loc, float const* freq_in,
    void* workspace, void const* const* in, void* const* out, __half* yo, cudaStream_t stream) {
    if (half_qk) {
        if (eff_pack_qk && v_perm) launch_iet_far<true,  true,  true >(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
        else if (eff_pack_qk)      launch_iet_far<true,  false, true >(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
        else if (v_perm)           launch_iet_far<false, true,  true >(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
        else                       launch_iet_far<false, false, true >(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
    } else {
        if (eff_pack_qk && v_perm) launch_iet_far<true,  true,  false>(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
        else if (eff_pack_qk)      launch_iet_far<true,  false, false>(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
        else if (v_perm)           launch_iet_far<false, true,  false>(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
        else                       launch_iet_far<false, false, false>(mode, emit_ids, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, stream);
    }
}

class TileRoutedAttnPlugin final : public IPluginV3,
                                    public IPluginV3OneCore,
                                    public IPluginV3OneBuild,
                                    public IPluginV3OneRuntime {
    int near_shift_, mode_, emit_ids_, pack_qk_{0}, v_perm_{0}, hwc8_{0}, half_qk_{1};
    PluginField f_[5];
    PluginFieldCollection fc_{5, f_};
    cudaStream_t aux_stream_{nullptr};
    cudaEvent_t ev_start_{nullptr}, ev_done_{nullptr};

public:
    TileRoutedAttnPlugin(int near_shift, int mode, int emit_ids, int pqk = 0, int vp = 0, int hwc8 = 0, int hq = 1)
        : near_shift_(near_shift), mode_(mode), emit_ids_(emit_ids), pack_qk_(pqk), v_perm_(vp), hwc8_(hwc8), half_qk_(hq) {
        f_[0] = {"near_shift", &near_shift_, PluginFieldType::kINT32, 1};
        f_[1] = {"mode",       &mode_,       PluginFieldType::kINT32, 1};
        f_[2] = {"emit_ids",   &emit_ids_,   PluginFieldType::kINT32, 1};
        f_[3] = {"hwc8",       &hwc8_,       PluginFieldType::kINT32, 1};
        f_[4] = {"half_qk",    &half_qk_,    PluginFieldType::kINT32, 1};
    }
    ~TileRoutedAttnPlugin() noexcept override {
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
        return new (std::nothrow) TileRoutedAttnPlugin(near_shift_, mode_, emit_ids_, pack_qk_, v_perm_, hwc8_, half_qk_);
    }
    char const* getPluginName() const noexcept override {
        if (pack_qk_ && v_perm_) return "FR_TileRoutedAttnFast";
        if (pack_qk_)            return "FR_TileRoutedAttnQK";
        if (v_perm_)             return "FR_TileRoutedAttnV";
        return "FR_TileRoutedAttn";
    }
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
        out[0].d[hwc8_ ? 1 : 3] = eb.constant(128);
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
            if (pos <= 3) return io[pos].desc.type == DataType::kHALF;
            if (pos == 4 || pos == 5) return io[pos].desc.type == DataType::kFLOAT;
            if (pos == 6) return io[pos].desc.type == DataType::kINT32;
            if (pos == 7) return io[pos].desc.type == DataType::kFLOAT;
            return false;
        }
        int const opos = pos - nbIn;
        if (opos == 0) return io[pos].desc.type == DataType::kHALF;
        if (opos == 1) return io[pos].desc.type == DataType::kINT32;
        if (opos == 2) return io[pos].desc.type == DataType::kFLOAT;
        return false;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbIn, DynamicPluginTensorDesc const*, int32_t nbOut) noexcept override {
        int const req_in = (mode_ == 0) ? 6 : (mode_ == 1 ? 8 : 7);
        if (!in || nbIn != req_in || nbOut != getNbOutputs()) return 1;
        if (in[0].desc.dims.nbDims != 4 || in[0].desc.dims.d[0] != 1 || in[0].desc.dims.d[hwc8_ ? 1 : 3] != 448) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        if (mode_ == 2) return 0;
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int64_t maxH = in[0].max.d[hd] > 0 ? in[0].max.d[hd] : in[0].desc.dims.d[hd];
        int64_t maxW = in[0].max.d[wd] > 0 ? in[0].max.d[wd] : in[0].desc.dims.d[wd];
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const max_nt = static_cast<size_t>((maxH + 15) / 16) * static_cast<size_t>((maxW + 15) / 16);
        return align256(2 * 2 * max_nt * 24 * sizeof(float));
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        static int iet_carve_done = 0;
        if (!iet_carve_done) {
            cudaFuncSetAttribute(iet_far_v2_kernel<0, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(iet_far_v2_kernel<1, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(iet_far_v2_kernel<2, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            iet_carve_done = 1;
        }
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
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]), W = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const th = (H + 15) / 16, tw = (W + 15) / 16;
        int const M = H * W;
        int const eff_pack_qk = (pack_qk_ && ((M & 7) == 0)) ? 1 : 0;

        auto const* qkvg    = static_cast<__half const*>(in[0]);
        auto const* pqn     = static_cast<__half const*>(in[1]);
        auto const* pkn     = static_cast<__half const*>(in[2]);
        auto const* pq_loc  = static_cast<__half const*>(in[3]);
        auto const* pk_loc  = static_cast<float const*>(in[4]);
        auto const* freq_in = static_cast<float const*>(in[5]);
        auto* yo = static_cast<__half*>(out[0]);

        if (cudaEventRecord(ev_start_, stream) != cudaSuccess) return 1;
        if (cudaStreamWaitEvent(aux_stream_, ev_start_, 0) != cudaSuccess) return 1;

        dispatch_iet_far(half_qk_, eff_pack_qk, v_perm_, mode_, emit_ids_, H, W, th, tw, qkvg, pq_loc, pk_loc, freq_in, workspace, in, out, yo, aux_stream_);
        int const nsh = near_shift_ ? 4 : 0;
        if (half_qk_) {
            fr_attn_near_host::launch_near_any(2, nsh, eff_pack_qk, v_perm_, qkvg, pqn, pkn, yo, H, W, stream);
        } else {
            int const nwin = ((H + nsh + 7) >> 3) * ((W + nsh + 7) >> 3);
            fr_bifocal_attn::launch_near_fp32qk_band(2, nsh, eff_pack_qk, v_perm_, qkvg, pqn, pkn, yo, H, W, 0, nwin, 0, M, -1, stream);
        }

        if (cudaEventRecord(ev_done_, aux_stream_) != cudaSuccess) return 1;
        if (cudaStreamWaitEvent(stream, ev_done_, 0) != cudaSuccess) return 1;
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
};

class TileRoutedAttnCreator final : public IPluginCreatorV3One {
    PluginField f_[5];
    PluginFieldCollection fc_{5, f_};

public:
    TileRoutedAttnCreator() {
        f_[0] = {"near_shift", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"mode",       nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"emit_ids",   nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"hwc8",       nullptr, PluginFieldType::kINT32, 1};
        f_[4] = {"half_qk",    nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_TileRoutedAttn"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int ns = 0, md = 0, em = 0, hwc8 = 0, hq = 1;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int v = *static_cast<int const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
                else if (!std::strcmp(fc->fields[i].name, "mode")) md = v;
                else if (!std::strcmp(fc->fields[i].name, "emit_ids")) em = v;
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) hwc8 = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) hq = v;
            }
        }
        return new (std::nothrow) TileRoutedAttnPlugin(ns, md, em, 0, 0, hwc8, hq);
    }
};

template <int PQK, int VP>
class TileRoutedAttnPackedCreator final : public IPluginCreatorV3One {
    PluginField f_[5];
    PluginFieldCollection fc_{5, f_};

public:
    TileRoutedAttnPackedCreator() {
        f_[0] = {"near_shift", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"mode",       nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"emit_ids",   nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"hwc8",       nullptr, PluginFieldType::kINT32, 1};
        f_[4] = {"half_qk",    nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override {
        if constexpr (PQK && VP) return "FR_TileRoutedAttnFast";
        else if constexpr (PQK)  return "FR_TileRoutedAttnQK";
        else                     return "FR_TileRoutedAttnV";
    }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int ns = 0, md = 0, em = 1, hwc8 = 0, hq = 1;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int v = *static_cast<int const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
                else if (!std::strcmp(fc->fields[i].name, "mode")) md = v;
                else if (!std::strcmp(fc->fields[i].name, "emit_ids")) em = v;
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) hwc8 = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) hq = v;
            }
        }
        return new (std::nothrow) TileRoutedAttnPlugin(ns, md, em, PQK, VP, hwc8, hq);
    }
};

static TileRoutedAttnCreator g_iet_v2_creator;
static TileRoutedAttnPackedCreator<1, 0> g_iet_qk_creator;
static TileRoutedAttnPackedCreator<0, 1> g_iet_v_creator;
static TileRoutedAttnPackedCreator<1, 1> g_iet_fast_creator;


// Fused NormGemm + IETv2 Bifocal plugin (FR_TileRoutedBlock):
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
    char const* getPluginName() const noexcept override { return "FR_TileRoutedBlock"; }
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
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int64_t maxH = in[0].max.d[hd] > 0 ? in[0].max.d[hd] : in[0].desc.dims.d[hd];
        int64_t maxW = in[0].max.d[wd] > 0 ? in[0].max.d[wd] : in[0].desc.dims.d[wd];
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const qkvg_bytes = align256(static_cast<size_t>(maxH) * static_cast<size_t>(maxW) * 448u * sizeof(__half));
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
        if (fr_norm_gemm_host::init_norm_gemm_attn() != 0) return 1;
        static int siet_carve_done = 0;
        if (!siet_carve_done) {
            cudaFuncSetAttribute(iet_far_v2_kernel<0, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(iet_far_v2_kernel<1, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(iet_far_v2_kernel<2, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            siet_carve_done = 1;
        }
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

        size_t const qkvg_bytes = align256(static_cast<size_t>(M) * 448u * sizeof(__half));
        auto* qkvg_ws = static_cast<__half*>(workspace);
        void* desc_ws = static_cast<char*>(workspace) + qkvg_bytes;

        void const* iet_in[8] = {
            qkvg_ws, in[5], in[6], in[7], in[8], in[9],
            (mode_ != 0) ? in[10] : nullptr,
            (mode_ == 1) ? in[11] : nullptr
        };

        bool const use_ng_near2 = (l2_bytes_ < 16 * 1024 * 1024) && (sm_major_ >= 8) && eff_pack_qk && v_perm_ && half_qk_ && !qk_norm_;
        if (use_ng_near2) {
            if (fr_norm_gemm_host::launch_norm_gemm_near2(
                    near_shift_ ? 4 : 0, X, ng_lw, ng_lb, ng_W, ng_B, pqn, pkn, qkvg_ws, yo, H, W, stream) != 0) {
                return 1;
            }
            launch_iet_far<true, true, true>(mode_, emit_ids_, H, W, th, tw, qkvg_ws, pq_loc, pk_loc, freq_in, desc_ws, iet_in, out, yo, stream);
            return cudaGetLastError() == cudaSuccess ? 0 : 1;
        }

        if (fr_norm_gemm_host::launch_norm_gemm_attn(X, ng_lw, ng_lb, ng_W, ng_B, qkvg_ws, M, eff_pack_qk, stream, qk_norm_) != 0) {
            return 1;
        }
        if (cudaEventRecord(ev_start_, stream) != cudaSuccess) return 1;
        if (cudaStreamWaitEvent(aux_stream_, ev_start_, 0) != cudaSuccess) return 1;

        dispatch_iet_far(half_qk_, eff_pack_qk, v_perm_, mode_, emit_ids_, H, W, th, tw, qkvg_ws, pq_loc, pk_loc, freq_in, desc_ws, iet_in, out, yo, aux_stream_);
        int const nsh = near_shift_ ? 4 : 0;
        if (half_qk_) {
            fr_attn_near_host::launch_near_any(2, nsh, eff_pack_qk, v_perm_, qkvg_ws, pqn, pkn, yo, H, W, stream);
        } else {
            int const nwin = ((H + nsh + 7) >> 3) * ((W + nsh + 7) >> 3);
            fr_bifocal_attn::launch_near_fp32qk_band(2, nsh, eff_pack_qk, v_perm_, qkvg_ws, pqn, pkn, yo, H, W, 0, nwin, 0, M, -1, stream);
        }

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
    char const* getPluginName() const noexcept override { return "FR_TileRoutedBlock"; }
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
    dst[idx++] = &g_iet_v2_creator;
    dst[idx++] = &g_iet_qk_creator;
    dst[idx++] = &g_iet_v_creator;
    dst[idx++] = &g_iet_fast_creator;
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
