#include "rd_plugin_common.h"
// Multi-Arch (SM75..SM120) Pure-CUDA Pipelined BM64xBN64xBK64 Fused LN+GEMM & Proj+Skip+LN+GEMM (V3)
// V3 upgrades:
//   - BM=64, BN=64, BK=64, 128 threads (4 warps), 32 KB SMEM -> 3 CTAs/SM on SM86..SM120, 1 CTA/SM on SM75!
//   - Double-buffered cp.async across K=0..63 & K=64..127 (ONLY 2 K-slices, full async overlap!)
//   - 1-WAVE coalesced uint4 epilogue via free smB[0] (cuts barriers from 60 -> ~20!)
//   - Zero single-SM Triton-AOT cubins!
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace celv2_fuse_gemm {
__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}
__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n" :: "l"(ptr), "r"(v.x), "r"(v.y));
#else
    *reinterpret_cast<uint2*>(ptr) = v;
#endif
}
__device__ __forceinline__ uint4 ld_u4_cs(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<uint4 const*>(ptr));
#endif
}
__device__ __forceinline__ uint2 ld_u2_cs(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<uint2 const*>(ptr));
#endif
}

using namespace nvinfer1;

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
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
template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ int swz128(int row, int c8) { return (c8 & 8) | ((c8 & 7) ^ (row & 7)); }
__device__ __forceinline__ int swz64(int row, int c8)  { return c8 ^ (row & 7); }
__device__ __forceinline__ int swz32(int row, int c8)  { return c8 ^ (row & 3); }

// =========================================================================
// Shared Phase-3: smY[64][128] (swz128) @ W2[N_OUT, 128]^T + B2 [+ GELU] -> OUT[64, N_OUT]
// 128 threads (4 warps = 2 M-warps x 2 N-warps, 32x32 per warp!)
// Double-buffered smB[2][64][64] (BK=64 -> ONLY 2 K-slices!), 1-wave coalesced uint4 epilogue!
// =========================================================================
template<int N_OUT, bool DO_GELU, bool FP16_ACC>
__device__ __forceinline__ void matmul_smY64_to_out(
    __half const (&smY)[64][128],
    __half (&smB)[2][64][64],
    __half const* __restrict__ W2,
    __half const* __restrict__ B2,
    __half* __restrict__ OUT,
    int m0, int M, int tid, int warp, int lane) {
    int const wm = warp >> 1; // 0..1 -> 32 rows
    int const wn = warp & 1;  // 0..1 -> 32 cols

    auto load_b64 = [&](int n0, int ks, int st) RD_LAMBDA_INLINE {
        int const k_off = ks * 64;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u4 = tid + it * 128; // 0..511 -> 64 rows x 8 uint4s
            int const r = u4 >> 3, c8 = u4 & 7;
            cp_async_16(&smB[st][r][swz64(r, c8) * 8], W2 + static_cast<size_t>(n0 + r) * 128 + k_off + c8 * 8);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int n0 = 0; n0 < N_OUT; n0 += 64) {
        load_b64(n0, 0, 0);
        load_b64(n0, 1, 1);
        cp_async_wait<1>();
        __syncthreads();

        if constexpr (FP16_ACC) {
            unsigned acc0[2][4], acc1[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) acc0[mi][ni] = acc1[mi][ni] = 0u;

            // ks = 0 (from smB[0], overlapped with ks = 1 load into smB[1]!)
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned af[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int const ar = wm * 32 + mi * 16 + (lane & 15);
                    int const ac8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &smY[ar][swz128(ar, ac8) * 8]);
                }
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k16_f16(acc0[mi][nj2*2+0], acc1[mi][nj2*2+0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b2, acc0[mi][nj2*2+0], acc1[mi][nj2*2+0]);
                        mma_m16n8k16_f16(acc0[mi][nj2*2+1], acc1[mi][nj2*2+1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b1, b3, acc0[mi][nj2*2+1], acc1[mi][nj2*2+1]);
                    }
                }
            }
            cp_async_wait<0>();
            __syncthreads();

            // ks = 1 (from smB[1]; smB[0] is now FREE for 1-wave coalesced epilogue!)
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned af[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int const ar = wm * 32 + mi * 16 + (lane & 15);
                    int const ac8 = 8 + kh * 2 + (lane >> 4);
                    ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &smY[ar][swz128(ar, ac8) * 8]);
                }
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k16_f16(acc0[mi][nj2*2+0], acc1[mi][nj2*2+0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b2, acc0[mi][nj2*2+0], acc1[mi][nj2*2+0]);
                        mma_m16n8k16_f16(acc0[mi][nj2*2+1], acc1[mi][nj2*2+1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b1, b3, acc0[mi][nj2*2+1], acc1[mi][nj2*2+1]);
                    }
                }
            }

            // 1-WAVE epilogue into smB[0][64][64] (no barrier needed before write since all warps finished smB[0]!)
            int const c_base = wn * 32 + ((lane & 3) << 1);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const r0 = wm * 32 + mi * 16 + (lane >> 2), r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int const col = c_base + ni * 8;
                    float2 const b = __half22float2(__ldg(reinterpret_cast<__half2 const*>(B2 + n0 + col)));
                    float2 u = __half22float2(*reinterpret_cast<__half2*>(&acc0[mi][ni]));
                    float2 v = __half22float2(*reinterpret_cast<__half2*>(&acc1[mi][ni]));
                    float v00 = u.x + b.x, v01 = u.y + b.y, v10 = v.x + b.x, v11 = v.y + b.y;
                    if constexpr (DO_GELU) { v00 = exact_gelu(v00); v01 = exact_gelu(v01); v10 = exact_gelu(v10); v11 = exact_gelu(v11); }
                    *reinterpret_cast<__half2*>(&smB[0][r0][col]) = __floats2half2_rn(v00, v01);
                    *reinterpret_cast<__half2*>(&smB[0][r1][col]) = __floats2half2_rn(v10, v11);
                }
            }
            __syncthreads();
            // 100% coalesced uint4 stores: 128 threads x 4 uint4s = 512 uint4s = 64x64 halfs!
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int const u4 = tid + it * 128;
                int const r = u4 >> 3, c8 = u4 & 7;
                int const gr = m0 + r;
                if (gr < M) {
                    *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr) * N_OUT + n0 + c8 * 8) =
                        reinterpret_cast<uint4 const*>(smB[0][r])[c8];
                }
            }
            if (n0 + 64 < N_OUT) __syncthreads();
        } else {
            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned af[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int const ar = wm * 32 + mi * 16 + (lane & 15);
                    int const ac8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &smY[ar][swz128(ar, ac8) * 8]);
                }
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k16_f32(acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1], acc[mi][nj2*2+0][2], acc[mi][nj2*2+0][3],
                                         af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b2,
                                         acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1], acc[mi][nj2*2+0][2], acc[mi][nj2*2+0][3]);
                        mma_m16n8k16_f32(acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1], acc[mi][nj2*2+1][2], acc[mi][nj2*2+1][3],
                                         af[mi][0], af[mi][1], af[mi][2], af[mi][3], b1, b3,
                                         acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1], acc[mi][nj2*2+1][2], acc[mi][nj2*2+1][3]);
                    }
                }
            }
            cp_async_wait<0>();
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                unsigned af[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int const ar = wm * 32 + mi * 16 + (lane & 15);
                    int const ac8 = 8 + kh * 2 + (lane >> 4);
                    ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &smY[ar][swz128(ar, ac8) * 8]);
                }
                #pragma unroll
                for (int nj2 = 0; nj2 < 2; ++nj2) {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k16_f32(acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1], acc[mi][nj2*2+0][2], acc[mi][nj2*2+0][3],
                                         af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b2,
                                         acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1], acc[mi][nj2*2+0][2], acc[mi][nj2*2+0][3]);
                        mma_m16n8k16_f32(acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1], acc[mi][nj2*2+1][2], acc[mi][nj2*2+1][3],
                                         af[mi][0], af[mi][1], af[mi][2], af[mi][3], b1, b3,
                                         acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1], acc[mi][nj2*2+1][2], acc[mi][nj2*2+1][3]);
                    }
                }
            }

            int const c_base = wn * 32 + ((lane & 3) << 1);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const r0 = wm * 32 + mi * 16 + (lane >> 2), r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int const col = c_base + ni * 8;
                    float2 const b = __half22float2(__ldg(reinterpret_cast<__half2 const*>(B2 + n0 + col)));
                    float v00 = acc[mi][ni][0] + b.x, v01 = acc[mi][ni][1] + b.y;
                    float v10 = acc[mi][ni][2] + b.x, v11 = acc[mi][ni][3] + b.y;
                    if constexpr (DO_GELU) { v00 = exact_gelu(v00); v01 = exact_gelu(v01); v10 = exact_gelu(v10); v11 = exact_gelu(v11); }
                    *reinterpret_cast<__half2*>(&smB[0][r0][col]) = __floats2half2_rn(v00, v01);
                    *reinterpret_cast<__half2*>(&smB[0][r1][col]) = __floats2half2_rn(v10, v11);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int const u4 = tid + it * 128;
                int const r = u4 >> 3, c8 = u4 & 7;
                int const gr = m0 + r;
                if (gr < M) {
                    *reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr) * N_OUT + n0 + c8 * 8) =
                        reinterpret_cast<uint4 const*>(smB[0][r])[c8];
                }
            }
            if (n0 + 64 < N_OUT) __syncthreads();
        }
    }
}

// =========================================================================
// 1. CelV2NormGemm: BM=64, BN=64, BK=64, 128 thr (4 warps), 32 KB SMEM -> 3 CTAs/SM!
// =========================================================================
template<int N_OUT, bool DO_GELU, bool FP16_ACC>
__global__ __launch_bounds__(128, 3)
void celv2_norm_gemm_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ W2,
    __half const* __restrict__ B2,
    __half* __restrict__ OUT,
    int M) {
    __shared__ __half smY[64][128];    // 16,384 B
    __shared__ __half smB[2][64][64];  // 16,384 B (total 32,768 B!)
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    uint2 const lw_u = __ldg(reinterpret_cast<uint2 const*>(ln_w) + lane);
    uint2 const lb_u = __ldg(reinterpret_cast<uint2 const*>(ln_b) + lane);
    __half2 const* lwh = reinterpret_cast<__half2 const*>(&lw_u);
    __half2 const* lbh = reinterpret_cast<__half2 const*>(&lb_u);
    float2 const lw0 = __half22float2(lwh[0]), lw1 = __half22float2(lwh[1]);
    float2 const lb0 = __half22float2(lbh[0]), lb1 = __half22float2(lbh[1]);

    // 4 warps normalize 64 rows (16 rows per warp!)
    #pragma unroll
    for (int ri = 0; ri < 16; ++ri) {
        int const r = warp * 16 + ri;
        int const gr = m0 + r;
        float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
        if (gr < M) {
            uint2 const xu = __ldg(reinterpret_cast<uint2 const*>(X + static_cast<size_t>(gr) * 128) + lane);
            __half2 const* xh = reinterpret_cast<__half2 const*>(&xu);
            float2 const a = __half22float2(xh[0]), b = __half22float2(xh[1]);
            f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
        }
        float sum = f0 + f1 + f2 + f3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        float const mean = sum * (1.0f / 128.0f);
        float const d0 = f0 - mean, d1 = f1 - mean, d2 = f2 - mean, d3 = f3 - mean;
        float sq = d0*d0 + d1*d1 + d2*d2 + d3*d3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
        uint2 out_u;
        reinterpret_cast<__half2*>(&out_u)[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
        reinterpret_cast<__half2*>(&out_u)[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
        int const c8 = swz128(r, lane >> 1);
        *reinterpret_cast<uint2*>(&smY[r][c8 * 8 + (lane & 1) * 4]) = out_u;
    }
    __syncthreads();
    matmul_smY64_to_out<N_OUT, DO_GELU, FP16_ACC>(smY, smB, W2, B2, OUT, m0, M, tid, warp, lane);
}

// =========================================================================
// 2. CelV2ProjFuse: BM=64, BN=64, BK=64, 128 thr (4 warps), 32 KB SMEM -> 3 CTAs/SM!
// =========================================================================
template<int N_OUT, bool DO_GELU, bool FP16_ACC>
__global__ __launch_bounds__(128, 3)
void celv2_proj_fuse_kernel(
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
    __shared__ __half smY[64][128];    // 16,384 B
    __shared__ __half smB[2][64][64];  // 16,384 B (total 32,768 B!)
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    // Load X[64, 128] = 1024 uint4s (8 uint4s/thread) + prefetch W1[0:64, 0:64] into smB[0]!
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int const u4 = tid + it * 128;
        int const r = u4 >> 4, c8 = u4 & 15;
        int const gr = m0 + r;
        if (gr < M) cp_async_16(&smY[r][swz128(r, c8) * 8], X + static_cast<size_t>(gr) * 128 + c8 * 8);
        else        reinterpret_cast<uint4*>(smY[r])[swz128(r, c8)] = make_uint4(0, 0, 0, 0);
    }
    auto load_w1 = [&](int n_base, int ks, int st) RD_LAMBDA_INLINE {
        int const k_off = ks * 64;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u4 = tid + it * 128;
            int const r = u4 >> 3, c8 = u4 & 7;
            cp_async_16(&smB[st][r][swz64(r, c8) * 8], W1 + static_cast<size_t>(n_base + r) * 128 + k_off + c8 * 8);
        }
        cp_async_commit();
    };
    load_w1(0, 0, 0); // commits both X and W1[0:64, 0:64] in group 0!
    load_w1(0, 1, 1); // commits W1[0:64, 64:128] in group 1!
    cp_async_wait<1>();
    __syncthreads();

    // Phase 1: X[64,128] @ W1[128,128]^T in two pipelined 64-col halves!
    float acc1[2][8][4]; // 2 M-tiles x (2 halves x 4 N-tiles) = 64 floats
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc1[mi][ni][0] = acc1[mi][ni][1] = acc1[mi][ni][2] = acc1[mi][ni][3] = 0.0f;

    auto mma_half = [&](int nh, int ks, int st) RD_LAMBDA_INLINE {
        int const ac_off = ks * 8;
        int const ni_off = nh * 4;
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned af[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const ar = wm * 32 + mi * 16 + (lane & 15);
                int const ac8 = ac_off + kh * 2 + (lane >> 4);
                ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &smY[ar][swz128(ar, ac8) * 8]);
            }
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                int const br = wn * 32 + nj2 * 16 + (lane & 15);
                int const bc8 = kh * 2 + (lane >> 4);
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &smB[st][br][swz64(br, bc8) * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f32(acc1[mi][ni_off+nj2*2+0][0], acc1[mi][ni_off+nj2*2+0][1], acc1[mi][ni_off+nj2*2+0][2], acc1[mi][ni_off+nj2*2+0][3],
                                     af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b2,
                                     acc1[mi][ni_off+nj2*2+0][0], acc1[mi][ni_off+nj2*2+0][1], acc1[mi][ni_off+nj2*2+0][2], acc1[mi][ni_off+nj2*2+0][3]);
                    mma_m16n8k16_f32(acc1[mi][ni_off+nj2*2+1][0], acc1[mi][ni_off+nj2*2+1][1], acc1[mi][ni_off+nj2*2+1][2], acc1[mi][ni_off+nj2*2+1][3],
                                     af[mi][0], af[mi][1], af[mi][2], af[mi][3], b1, b3,
                                     acc1[mi][ni_off+nj2*2+1][0], acc1[mi][ni_off+nj2*2+1][1], acc1[mi][ni_off+nj2*2+1][2], acc1[mi][ni_off+nj2*2+1][3]);
                }
            }
        }
    };

    // nh=0, ks=0 (smB[0])
    mma_half(0, 0, 0);
    cp_async_wait<0>();
    __syncthreads();
    // Prefetch nh=1, ks=0 into smB[0] while running nh=0, ks=1 on smB[1]!
    load_w1(64, 0, 0);
    mma_half(0, 1, 1);
    cp_async_wait<0>();
    __syncthreads();
    // Prefetch nh=1, ks=1 into smB[1] while running nh=1, ks=0 on smB[0]!
    load_w1(64, 1, 1);
    mma_half(1, 0, 0);
    cp_async_wait<0>();
    __syncthreads();
    // nh=1, ks=1 (smB[1])
    mma_half(1, 1, 1);
    __syncthreads();

    // Epilogue 1: Stage FP16(acc1 + B1) into linear smY[64][128]
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const c_base = nh * 64 + wn * 32 + ((lane & 3) << 1);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const r0 = wm * 32 + mi * 16 + (lane >> 2), r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int const col = c_base + ni * 8;
                float2 const b = __half22float2(__ldg(reinterpret_cast<__half2 const*>(B1 + col)));
                *reinterpret_cast<__half2*>(&smY[r0][col]) = __floats2half2_rn(acc1[mi][nh*4+ni][0] + b.x, acc1[mi][nh*4+ni][1] + b.y);
                *reinterpret_cast<__half2*>(&smY[r1][col]) = __floats2half2_rn(acc1[mi][nh*4+ni][2] + b.x, acc1[mi][nh*4+ni][3] + b.y);
            }
        }
    }
    __syncthreads();

    // Phase 2: Coalesced SKIP read + SUM write + FP32 LN -> swz128 smY (4 warps x 16 rows/warp, 2 batches of 8)
    uint2 const lw_u = __ldg(reinterpret_cast<uint2 const*>(ln_w) + lane);
    uint2 const lb_u = __ldg(reinterpret_cast<uint2 const*>(ln_b) + lane);
    __half2 const* lwh = reinterpret_cast<__half2 const*>(&lw_u);
    __half2 const* lbh = reinterpret_cast<__half2 const*>(&lb_u);
    float2 const lw0 = __half22float2(lwh[0]), lw1 = __half22float2(lwh[1]);
    float2 const lb0 = __half22float2(lbh[0]), lb1 = __half22float2(lbh[1]);

    #pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        uint2 y_rows[8];
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int const r = warp * 16 + rb * 8 + ri;
            int const gr = m0 + r;
            uint2 const pu = *reinterpret_cast<uint2 const*>(&smY[r][lane * 4]);
            __half2 const* ph = reinterpret_cast<__half2 const*>(&pu);
            float2 const p0 = __half22float2(ph[0]), p1 = __half22float2(ph[1]);
            float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
            if (gr < M) {
                uint2 const sku = __ldg(reinterpret_cast<uint2 const*>(SKIP + static_cast<size_t>(gr) * 128) + lane);
                __half2 const* skh = reinterpret_cast<__half2 const*>(&sku);
                float2 const s0 = __half22float2(skh[0]), s1 = __half22float2(skh[1]);
                __half2 const r0 = __floats2half2_rn(p0.x + s0.x, p0.y + s0.y);
                __half2 const r1 = __floats2half2_rn(p1.x + s1.x, p1.y + s1.y);
                uint2 sum_u;
                reinterpret_cast<__half2*>(&sum_u)[0] = r0;
                reinterpret_cast<__half2*>(&sum_u)[1] = r1;
                reinterpret_cast<uint2*>(SUM + static_cast<size_t>(gr) * 128)[lane] = sum_u;
                float2 const rf0 = __half22float2(r0), rf1 = __half22float2(r1);
                f0 = rf0.x; f1 = rf0.y; f2 = rf1.x; f3 = rf1.y;
            }
            float sum = f0 + f1 + f2 + f3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            float const mean = sum * (1.0f / 128.0f);
            float const d0 = f0 - mean, d1 = f1 - mean, d2 = f2 - mean, d3 = f3 - mean;
            float sq = d0*d0 + d1*d1 + d2*d2 + d3*d3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            reinterpret_cast<__half2*>(&y_rows[ri])[0] = __floats2half2_rn(fmaf(d0 * inv, lw0.x, lb0.x), fmaf(d1 * inv, lw0.y, lb0.y));
            reinterpret_cast<__half2*>(&y_rows[ri])[1] = __floats2half2_rn(fmaf(d2 * inv, lw1.x, lb1.x), fmaf(d3 * inv, lw1.y, lb1.y));
        }
        __syncwarp();
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int const r = warp * 16 + rb * 8 + ri;
            int const c8 = swz128(r, lane >> 1);
            *reinterpret_cast<uint2*>(&smY[r][c8 * 8 + (lane & 1) * 4]) = y_rows[ri];
        }
    }
    __syncthreads();

    matmul_smY64_to_out<N_OUT, DO_GELU, FP16_ACC>(smY, smB, W2, B2, OUT, m0, M, tid, warp, lane);
}

// =========================================================================
// 3. CelV2ProjAdd: BM=128, BN=128, BK=32 + coalesced uint4 epilogue (29 us!)
// =========================================================================
template<int MODE>
__global__ __launch_bounds__(256, 2)
void celv2_proj_add_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half const* __restrict__ SKIP,
    __half* __restrict__ OUT,
    int M, int W_img) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int K_IN = (MODE == 2) ? 64 : 128;
    constexpr int K_SLICES = K_IN / BK;

    __shared__ union {
        struct { __half A[2][BM][BK]; __half B[2][BN][BK]; } ab;
        __half epi[128][128];
    } sm;

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const m0 = blockIdx.x * BM;
    if (m0 >= M) return;

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_slice = [&](int ks, int st) RD_LAMBDA_INLINE {
        int const k_off = ks * BK;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u4 = tid + it * 256;
            int const r = u4 >> 2, c8 = u4 & 3;
            int const gr = m0 + r;
            uint4 valA = make_uint4(0, 0, 0, 0);
            if (gr < M) {
                if constexpr (MODE == 0 || MODE == 2) {
                    valA = __ldg(reinterpret_cast<uint4 const*>(X + static_cast<size_t>(gr) * K_IN + k_off + c8 * 8));
                } else if constexpr (MODE == 3) {
                    size_t const off = static_cast<size_t>(gr) * 128 + k_off + c8 * 8;
                    uint4 const vx = __ldg(reinterpret_cast<uint4 const*>(X + off));
                    uint4 const vz = __ldg(reinterpret_cast<uint4 const*>(B + off));
                    __half2 const* px = reinterpret_cast<__half2 const*>(&vx);
                    __half2 const* pz = reinterpret_cast<__half2 const*>(&vz);
                    __half2* pr = reinterpret_cast<__half2*>(&valA);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 fx = __half22float2(px[i]), fz = __half22float2(pz[i]);
                        pr[i] = __floats2half2_rn(fx.x - fz.x, fx.y - fz.y);
                    }
                } else {
                    int const iy = gr / W_img, ix = gr - iy * W_img;
                    int const ch0 = k_off + c8 * 8;
                    __half* pa = reinterpret_cast<__half*>(&valA);
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        int const c_out = (ch0 >> 2) + q;
                        pa[q*4+0] = (iy > 0 && ix > 0) ? __ldg(X + ((iy-1)*W_img + (ix-1))*128 + c_out*4 + 3) : __float2half_rn(0.f);
                        pa[q*4+1] = (iy > 0)           ? __ldg(X + ((iy-1)*W_img + ix)*128     + c_out*4 + 2) : __float2half_rn(0.f);
                        pa[q*4+2] = (ix > 0)           ? __ldg(X + (iy*W_img     + (ix-1))*128 + c_out*4 + 1) : __float2half_rn(0.f);
                        pa[q*4+3] =                      __ldg(X + (iy*W_img     + ix)*128     + c_out*4 + 0);
                    }
                }
            }
            reinterpret_cast<uint4*>(sm.ab.A[st][r])[swz32(r, c8)] = valA;
            reinterpret_cast<uint4*>(sm.ab.B[st][r])[swz32(r, c8)] =
                __ldg(reinterpret_cast<uint4 const*>(W + static_cast<size_t>(r) * K_IN + k_off + c8 * 8));
        }
    };

    load_slice(0, 0);
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < K_SLICES; ++ks) {
        int const cur = ks & 1, nxt = cur ^ 1;
        if (ks + 1 < K_SLICES) load_slice(ks + 1, nxt);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const r = wm * 32 + mi * 16 + (lane & 15);
                int const c8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], &sm.ab.A[cur][r][swz32(r, c8) * 8]);
            }
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) {
                int const nr = wn * 64 + nj2 * 16 + (lane & 15);
                int const c8 = kh * 2 + (lane >> 4);
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &sm.ab.B[cur][nr][swz32(nr, c8) * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f32(acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1], acc[mi][nj2*2+0][2], acc[mi][nj2*2+0][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b2,
                                     acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1], acc[mi][nj2*2+0][2], acc[mi][nj2*2+0][3]);
                    mma_m16n8k16_f32(acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1], acc[mi][nj2*2+1][2], acc[mi][nj2*2+1][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b1, b3,
                                     acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1], acc[mi][nj2*2+1][2], acc[mi][nj2*2+1][3]);
                }
            }
        }
        if (ks + 1 < K_SLICES) __syncthreads();
    }
    __syncthreads();

    {
        int const c_base = wn * 64 + ((lane & 3) << 1);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const r0 = wm * 32 + mi * 16 + (lane >> 2), r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int const col = c_base + ni * 8;
                float2 b = make_float2(0.f, 0.f);
                if constexpr (MODE != 3) b = __half22float2(__ldg(reinterpret_cast<__half2 const*>(B + col)));
                *reinterpret_cast<__half2*>(&sm.epi[r0][col]) = __floats2half2_rn(acc[mi][ni][0] + b.x, acc[mi][ni][1] + b.y);
                *reinterpret_cast<__half2*>(&sm.epi[r1][col]) = __floats2half2_rn(acc[mi][ni][2] + b.x, acc[mi][ni][3] + b.y);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int const u4 = tid + it * 256;
        int const r = u4 >> 4, c8 = u4 & 15;
        int const gr = m0 + r;
        if (gr < M) {
            uint4 const pv = reinterpret_cast<uint4 const*>(sm.epi[r])[c8];
            uint4 const sk = ld_u4_cs(reinterpret_cast<uint4 const*>(SKIP + static_cast<size_t>(gr) * 128) + c8);
            __half2 const* ph = reinterpret_cast<__half2 const*>(&pv);
            __half2 const* sh = reinterpret_cast<__half2 const*>(&sk);
            uint4 ov;
            __half2* oh = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fp = __half22float2(ph[i]), fs = __half22float2(sh[i]);
                oh[i] = __floats2half2_rn(fp.x + fs.x, fp.y + fs.y);
            }
            st_u4_cs(reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr) * 128) + c8, ov);
        }
    }
}

// ---------- IPluginV3 Wrappers ----------
class NormGemmPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_out_{448}, do_gelu_{0};
    PluginField fields_[2]; PluginFieldCollection fc_{2, fields_};
    void init_f() {
        fields_[0] = {"n_out", &n_out_, PluginFieldType::kINT32, 1};
        fields_[1] = {"do_gelu", &do_gelu_, PluginFieldType::kINT32, 1};
    }
public:
    NormGemmPlugin(int32_t n, int32_t g) : n_out_(n), do_gelu_(g) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) NormGemmPlugin(n_out_, do_gelu_); }
    char const* getPluginName() const noexcept override { return "CelV2NormGemm_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override { return 0; }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override {
        return io[pos].desc.format == TensorFormat::kLINEAR && io[pos].desc.type == DataType::kHALF;
    }
    int32_t getOutputDataTypes(DataType* dt, int32_t, DataType const*, int32_t) const noexcept override { dt[0] = DataType::kHALF; return 0; }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t, IExprBuilder& eb) noexcept override {
        out[0] = in[0]; out[0].d[3] = eb.constant(n_out_); return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[1] * inDesc[0].dims.d[2]);
        int const grid = (M + 63) / 64;
        auto* X = static_cast<__half const*>(in[0]); auto* lw = static_cast<__half const*>(in[1]);
        auto* lb = static_cast<__half const*>(in[2]); auto* W = static_cast<__half const*>(in[3]);
        auto* B = static_cast<__half const*>(in[4]); auto* O = static_cast<__half*>(out[0]);
        if (n_out_ == 448) celv2_norm_gemm_kernel<448, false, true><<<grid, 128, 0, stream>>>(X, lw, lb, W, B, O, M);
        else if (n_out_ == 256 && do_gelu_) celv2_norm_gemm_kernel<256, true, true><<<grid, 128, 0, stream>>>(X, lw, lb, W, B, O, M);
        else if (n_out_ == 256) celv2_norm_gemm_kernel<256, false, true><<<grid, 128, 0, stream>>>(X, lw, lb, W, B, O, M);
        else celv2_norm_gemm_kernel<128, false, false><<<grid, 128, 0, stream>>>(X, lw, lb, W, B, O, M);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class ProjFusePlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_out_{256}, do_gelu_{1};
    PluginField fields_[2]; PluginFieldCollection fc_{2, fields_};
    void init_f() {
        fields_[0] = {"n_out", &n_out_, PluginFieldType::kINT32, 1};
        fields_[1] = {"do_gelu", &do_gelu_, PluginFieldType::kINT32, 1};
    }
public:
    ProjFusePlugin(int32_t n, int32_t g) : n_out_(n), do_gelu_(g) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ProjFusePlugin(n_out_, do_gelu_); }
    char const* getPluginName() const noexcept override { return "CelV2ProjFuse_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override { return 0; }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override {
        return io[pos].desc.format == TensorFormat::kLINEAR && io[pos].desc.type == DataType::kHALF;
    }
    int32_t getOutputDataTypes(DataType* dt, int32_t, DataType const*, int32_t) const noexcept override { dt[0] = dt[1] = DataType::kHALF; return 0; }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t, IExprBuilder& eb) noexcept override {
        out[0] = in[0]; out[0].d[3] = eb.constant(n_out_);
        out[1] = in[0]; out[1].d[3] = eb.constant(128);
        return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[1] * inDesc[0].dims.d[2]);
        int const grid = (M + 63) / 64;
        auto* X = static_cast<__half const*>(in[0]); auto* W1 = static_cast<__half const*>(in[1]);
        auto* B1 = static_cast<__half const*>(in[2]); auto* SK = static_cast<__half const*>(in[3]);
        auto* lw = static_cast<__half const*>(in[4]); auto* lb = static_cast<__half const*>(in[5]);
        auto* W2 = static_cast<__half const*>(in[6]); auto* B2 = static_cast<__half const*>(in[7]);
        auto* O = static_cast<__half*>(out[0]); auto* S = static_cast<__half*>(out[1]);
        if (n_out_ == 448) celv2_proj_fuse_kernel<448, false, true><<<grid, 128, 0, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
        else if (n_out_ == 256 && do_gelu_) celv2_proj_fuse_kernel<256, true, true><<<grid, 128, 0, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
        else celv2_proj_fuse_kernel<256, false, true><<<grid, 128, 0, stream>>>(X, W1, B1, SK, lw, lb, W2, B2, O, S, M);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class ProjAddPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t mode_{0}, hwc8_{0};
    PluginField fields_[2]; PluginFieldCollection fc_{2, fields_};
    void init_f() {
        fields_[0] = {"mode", &mode_, PluginFieldType::kINT32, 1};
        fields_[1] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
    }
public:
    explicit ProjAddPlugin(int32_t m, int32_t h = 0) : mode_(m), hwc8_(h) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ProjAddPlugin(mode_, hwc8_); }
    char const* getPluginName() const noexcept override { return "CelV2ProjAdd_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override { return 0; }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override {
        bool const is_act = (pos == 0 || pos == 3 || pos == 4);
        if (is_act ? !rd_match_nhwc_fmt(pos, io, 0, hwc8_ != 0) : (io[pos].desc.format != TensorFormat::kLINEAR)) return false;
        return io[pos].desc.type == DataType::kHALF;
    }
    int32_t getOutputDataTypes(DataType* dt, int32_t, DataType const*, int32_t) const noexcept override { dt[0] = DataType::kHALF; return 0; }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t, IExprBuilder& eb) noexcept override {
        out[0] = in[0]; out[0].d[hwc8_ ? 1 : 3] = eb.constant(128); return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]), W_img = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const M = H * W_img, grid = (M + 127) / 128;
        auto* X = static_cast<__half const*>(in[0]); auto* W = static_cast<__half const*>(in[1]);
        auto* B = static_cast<__half const*>(in[2]); auto* SK = static_cast<__half const*>(in[3]);
        auto* O = static_cast<__half*>(out[0]);
        if (mode_ == 0)      celv2_proj_add_kernel<0><<<grid, 256, 0, stream>>>(X, W, B, SK, O, M, W_img);
        else if (mode_ == 1) celv2_proj_add_kernel<1><<<grid, 256, 0, stream>>>(X, W, B, SK, O, M, W_img);
        else if (mode_ == 2) celv2_proj_add_kernel<2><<<grid, 256, 0, stream>>>(X, W, B, SK, O, M, W_img);
        else                 celv2_proj_add_kernel<3><<<grid, 256, 0, stream>>>(X, W, B, SK, O, M, W_img);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class NormGemmCreator final : public IPluginCreatorV3One {
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
public:
    NormGemmCreator() {
        f_[0] = {"n_out", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", nullptr, PluginFieldType::kINT32, 1};
    }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t n = 448, g = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "n_out")) n = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "do_gelu")) g = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) NormGemmPlugin(n, g);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "CelV2NormGemm_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};

class ProjFuseCreator final : public IPluginCreatorV3One {
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
public:
    ProjFuseCreator() {
        f_[0] = {"n_out", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"do_gelu", nullptr, PluginFieldType::kINT32, 1};
    }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t n = 256, g = 1;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "n_out")) n = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "do_gelu")) g = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) ProjFusePlugin(n, g);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "CelV2ProjFuse_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};

class ProjAddCreator final : public IPluginCreatorV3One {
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
public:
    ProjAddCreator() {
        f_[0] = {"mode", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
    }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t m = 0, h = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "mode")) m = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) ProjAddPlugin(m, h);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "CelV2ProjAdd_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
} // namespace celv2_fuse_gemm

nvinfer1::IPluginCreatorInterface* const* rd_get_creators_celv2_gemm(int32_t& count) noexcept {
    static celv2_fuse_gemm::NormGemmCreator c1;
    static celv2_fuse_gemm::ProjFuseCreator c2;
    static celv2_fuse_gemm::ProjAddCreator  c3;
    static nvinfer1::IPluginCreatorInterface* const list[] = {&c1, &c2, &c3};
    count = 3;
    return list;
}

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return rd_get_creators_celv2_gemm(nb);
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
