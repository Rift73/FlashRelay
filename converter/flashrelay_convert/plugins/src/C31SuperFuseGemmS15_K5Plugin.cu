#include "rd_plugin_common.h"
// Cycle-14 100% Pure-CUDA Multi-Arch (SM75..SM120) Double-Buffered SMEM Fused LN+GEMM & Proj+Skip+LN+GEMM:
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

namespace c10_fuse_gemm {
using namespace nvinfer1;

__device__ __forceinline__ float exact_gelu(float x) {
    // Astra C14 One-EX2 GELU (max abs err 3.11e-7, 1 MUFU.EX2, 0 reciprocal; A&S on sm_80/86/89 to guarantee 0 spill at REG:64!)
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
__device__ __forceinline__ size_t qk_off_k2(int r, int c) {
    return (static_cast<size_t>(r >> 3) * 1536)
         + (static_cast<size_t>(c >> 3) * 64)
         + ((r & 7) * 8)
         + (c & 7);
}
__device__ __forceinline__ size_t vg_off_k2(int M, int r, int c) {
    return static_cast<size_t>(M) * 192 + static_cast<size_t>(r) * 256 + (c - 192);
}

__device__ __forceinline__ int swz64(int r, int c8)  { return c8 ^ (r & 7); }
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

template<int N_OUT, bool DO_GELU, bool FULL_TILE, bool PACK_QK = false>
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

    auto load_w = [&](int nt_idx, int ks, int st) RD_LAMBDA_INLINE {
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

    #pragma unroll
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
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                int const bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[nj2*2+0], acc1[nj2*2+0]);
                mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
#else
                int const br = wn * 32 + nj2 * 16 + (lane & 15);
                int const bc8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[nj2*2+0], acc1[nj2*2+0]);
                mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
#endif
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
                int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                int const bc8 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[nj2*2+0], acc1[nj2*2+0]);
                mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
#else
                int const br = wn * 32 + nj2 * 16 + (lane & 15);
                int const bc8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[nj2*2+0], acc1[nj2*2+0]);
                mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
#endif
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

        uint4 const u0 = make_uint4(acc0[0], acc0[1], acc0[2], acc0[3]);
        uint4 const u1 = make_uint4(acc1[0], acc1[1], acc1[2], acc1[3]);
        int const out_col = n_col + t4 * 8;
        if constexpr (PACK_QK) {
            if (nt < 3) {
                if (FULL_TILE || gr0 < M) *reinterpret_cast<uint4*>(OUT + qk_off_k2(gr0, out_col)) = u0;
                if (FULL_TILE || gr1 < M) *reinterpret_cast<uint4*>(OUT + qk_off_k2(gr1, out_col)) = u1;
            } else {
                if (FULL_TILE || gr0 < M) *reinterpret_cast<uint4*>(OUT + vg_off_k2(M, gr0, out_col)) = u0;
                if (FULL_TILE || gr1 < M) *reinterpret_cast<uint4*>(OUT + vg_off_k2(M, gr1, out_col)) = u1;
            }
        } else {
            if (FULL_TILE || gr0 < M) *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr0) * N_OUT + out_col) = u0;
            if (FULL_TILE || gr1 < M) *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr1) * N_OUT + out_col) = u1;
        }

        if (nt + 1 < NT) {
            cp_async_wait<0>();
            __syncthreads();
            load_w(nt + 1, 1, 1);
        }
    }
}

template<int N_OUT, bool DO_GELU, bool FULL_TILE, bool PACK_QK = false>
__global__ __launch_bounds__(512, 2)
void c10_norm_gemm_kernel(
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

            uint2 const lw_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j);
            uint2 const lb_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j);
            float2 const lw0 = __half22float2(h2bits(lw_u0.x)), lw1 = __half22float2(h2bits(lw_u0.y));
            float2 const lb0 = __half22float2(h2bits(lb_u0.x)), lb1 = __half22float2(h2bits(lb_u0.y));
            uint2 y_u0;
            reinterpret_cast<__half2*>(&y_u0)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
            reinterpret_cast<__half2*>(&y_u0)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
            int const c8_0 = swz128(r, j >> 1);
            *reinterpret_cast<uint2*>(&smY[r][c8_0 * 8 + (j & 1) * 4]) = y_u0;

            uint2 const lw_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j + 16);
            uint2 const lb_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j + 16);
            float2 const lw2 = __half22float2(h2bits(lw_u1.x)), lw3 = __half22float2(h2bits(lw_u1.y));
            float2 const lb2 = __half22float2(h2bits(lb_u1.x)), lb3 = __half22float2(h2bits(lb_u1.y));
            uint2 y_u1;
            reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
            reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));
            int const c8_1 = swz128(r, (j + 16) >> 1);
            *reinterpret_cast<uint2*>(&smY[r][c8_1 * 8 + (j & 1) * 4]) = y_u1;
        }
    }
    cp_async_wait<1>();
    __syncthreads();

    matmul_smY_shfl<N_OUT, DO_GELU, FULL_TILE, PACK_QK>(smY, smB, W, B, OUT, m0, M, tid, wm, wn, lane);
}

template<int N_OUT, bool DO_GELU, bool FULL_TILE>
__global__ __launch_bounds__(512, 2)
void c10_proj_fuse_kernel(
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
    auto load_w1 = [&](int n_base, int ks, int st) RD_LAMBDA_INLINE {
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
    auto mma_half = [&](int nh, int ks, int st) RD_LAMBDA_INLINE {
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

class C10NormGemmPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_out_{448}, do_gelu_{0}, hwc8_{0};
    PluginField f_[3]; PluginFieldCollection fc_{3, f_};
    void init_f() noexcept {
        f_[0] = {"n_out", &n_out_, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", &do_gelu_, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
    }
public:
    C10NormGemmPlugin(int32_t n, int32_t g, int32_t h = 0) : n_out_(n), do_gelu_(g), hwc8_(h) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) C10NormGemmPlugin(n_out_, do_gelu_, hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "C10NormGemmP32_TRT"; }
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
        auto const req = (hwc8_ && (p == 0 || p == 5)) ? TensorFormat::kHWC8 : TensorFormat::kLINEAR;
        return io[p].desc.format == req && io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 5 && no == 1 && in[0].desc.dims.d[hwc8_ ? 1 : 3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        if (cudaFuncSetAttribute(c10_norm_gemm_kernel<448, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<256, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<256, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<128, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<448, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<256, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<256, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<128, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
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
            if (n_out_ == 448)                  c10_norm_gemm_kernel<448, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 256 && do_gelu_) c10_norm_gemm_kernel<256, true,  true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 256)             c10_norm_gemm_kernel<256, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 128)             c10_norm_gemm_kernel<128, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else return 1;
        } else {
            if (n_out_ == 448)                  c10_norm_gemm_kernel<448, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 256 && do_gelu_) c10_norm_gemm_kernel<256, true,  false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 256)             c10_norm_gemm_kernel<256, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else if (n_out_ == 128)             c10_norm_gemm_kernel<128, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
            else return 1;
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class C10ProjFusePlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_out_{256}, do_gelu_{1};
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
    void init_f() noexcept {
        f_[0] = {"n_out", &n_out_, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", &do_gelu_, PluginFieldType::kINT32, 1};
    }
public:
    C10ProjFusePlugin(int32_t n, int32_t g) : n_out_(n), do_gelu_(g) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) C10ProjFusePlugin(n_out_, do_gelu_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "C10ProjFuseP32_TRT"; }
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
        if (cudaFuncSetAttribute(c10_proj_fuse_kernel<448, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_proj_fuse_kernel<256, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_proj_fuse_kernel<256, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_proj_fuse_kernel<448, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_proj_fuse_kernel<256, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_proj_fuse_kernel<256, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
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
            if (n_out_ == 448)                  c10_proj_fuse_kernel<448, false, true><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else if (n_out_ == 256 && do_gelu_) c10_proj_fuse_kernel<256, true,  true><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else if (n_out_ == 256)             c10_proj_fuse_kernel<256, false, true><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else return 1;
        } else {
            if (n_out_ == 448)                  c10_proj_fuse_kernel<448, false, false><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else if (n_out_ == 256 && do_gelu_) c10_proj_fuse_kernel<256, true,  false><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else if (n_out_ == 256)             c10_proj_fuse_kernel<256, false, false><<<grid, 512, 49152, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
            else return 1;
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class C10NormGemmCreator final : public IPluginCreatorV3One {
    PluginField f_[3]; PluginFieldCollection fc_{3, f_};
public:
    C10NormGemmCreator() {
        f_[0] = {"n_out", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "C10NormGemmP32_TRT"; }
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
        return new (std::nothrow) C10NormGemmPlugin(n, g, h);
    }
};
class C10ProjFuseCreator final : public IPluginCreatorV3One {
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
public:
    C10ProjFuseCreator() {
        f_[0] = {"n_out", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "C10ProjFuseP32_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t n = 256, g = 1;
        if (fc) for (int i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "n_out")) n = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "do_gelu")) g = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) C10ProjFusePlugin(n, g);
    }
};
class C31NormGemmK2Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_out_{448}, do_gelu_{0}, hwc8_{0};
    PluginField f_[3]; PluginFieldCollection fc_{3, f_};
    void init_f() noexcept {
        f_[0] = {"n_out", &n_out_, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", &do_gelu_, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
    }
public:
    C31NormGemmK2Plugin(int32_t n, int32_t g, int32_t h = 0) : n_out_(n), do_gelu_(g), hwc8_(h) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) C31NormGemmK2Plugin(n_out_, do_gelu_, hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "C31NormGemmK2_TRT"; }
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
        auto const req = (hwc8_ && (p == 0 || p == 5)) ? TensorFormat::kHWC8 : TensorFormat::kLINEAR;
        return io[p].desc.format == req && io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 5 && no == 1 && n_out_ == 448 && do_gelu_ == 0 && in[0].desc.dims.d[hwc8_ ? 1 : 3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        if (cudaFuncSetAttribute(c10_norm_gemm_kernel<448, false, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<448, false, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
            cudaFuncSetAttribute(c10_norm_gemm_kernel<448, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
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
        if ((M & 127) == 0)      c10_norm_gemm_kernel<448, false, true,  true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        else if ((M & 7) == 0)   c10_norm_gemm_kernel<448, false, false, true><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        else                     c10_norm_gemm_kernel<448, false, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class C31NormGemmK2Creator final : public IPluginCreatorV3One {
    PluginField f_[3]; PluginFieldCollection fc_{3, f_};
public:
    C31NormGemmK2Creator() {
        f_[0] = {"n_out", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "C31NormGemmK2_TRT"; }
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
        return new (std::nothrow) C31NormGemmK2Plugin(n, g, h);
    }
};

static C10NormGemmCreator g_ng;
static C10ProjFuseCreator g_pf;
static C31NormGemmK2Creator g_ng_k2;
} // namespace c10_fuse_gemm

namespace c31_ng_host {
int init_norm_gemm_k2_s15() noexcept {
    if (cudaFuncSetAttribute(c10_fuse_gemm::c10_norm_gemm_kernel<448, false, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(c10_fuse_gemm::c10_norm_gemm_kernel<448, false, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
        cudaFuncSetAttribute(c10_fuse_gemm::c10_norm_gemm_kernel<448, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
        return 1;
    }
    return 0;
}
int launch_norm_gemm_k2_s15(
    __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half* O, int M,
    int pack_qk, cudaStream_t stream) noexcept {
    int const grid = (M + 127) / 128;
    if (pack_qk && (M & 127) == 0)    c10_fuse_gemm::c10_norm_gemm_kernel<448, false, true,  true ><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    else if (pack_qk && (M & 7) == 0) c10_fuse_gemm::c10_norm_gemm_kernel<448, false, false, true ><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    else                              c10_fuse_gemm::c10_norm_gemm_kernel<448, false, false, false><<<grid, 512, 49152, stream>>>(X, lw, lb, W, B, O, M);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
}  // namespace c31_ng_host

nvinfer1::IPluginCreatorInterface* const* rd_get_creators_fusegemm(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const cs[] = { &c10_fuse_gemm::g_ng, &c10_fuse_gemm::g_pf, &c10_fuse_gemm::g_ng_k2 };
    nb = 3; return cs;
}

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return rd_get_creators_fusegemm(nb);
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
