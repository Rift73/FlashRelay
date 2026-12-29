#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>

// First pre-shuffle Pixel Attention, SM120. Both branches are already in
// MIX6 physical order: x_phys[..., j] = x_logical[..., q[j]]. No origin shift.
//
// CPU pack from a logical Conv2d weight A[out,in] (strip the two 1x1 axes)
// and logical bias a. Each packed array is shared by both branches:
//   q = np.arange(128).reshape(2,2,2,4,4).transpose(4,0,2,1,3).reshape(-1)
//   p = np.arange(128).reshape(4,4,4,2).transpose(0,2,1,3).reshape(-1)
//   W = np.ascontiguousarray(A[np.ix_(q[p], q)], dtype=np.float16)
//   b = np.ascontiguousarray(a[q], dtype=np.float16)
// Alternatively, from MIX6's already q-permuted MatMul matrix T[in,out]
// and physical bias: W = np.ascontiguousarray(T.T[p]); b stays unchanged.
namespace fr_pa128_detail {

__device__ __forceinline__ int swizzle(int row, int vec) {
    // The eight rows of an ldmatrix octet touch distinct 16-byte bank
    // groups. Adjacent rows also select opposite halves for 4-vector reads.
    return vec ^ (((row & 1) << 2) | ((row >> 1) & 3));
}

template<int Rows>
__device__ __forceinline__ void stage(uint4 (*dst)[16], half const* src) {
    int const t = threadIdx.x;
    int const r = t >> 4, c = t & 15;
    unsigned const sm = static_cast<unsigned>(__cvta_generic_to_shared(&dst[r][swizzle(r, c)]));
    #pragma unroll
    for (int i = 0; i < Rows / 16; ++i) {
        // 16 rows = 4096 bytes. Row swizzle repeats every eight rows.
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(sm + i * 4096), "l"(src + (t + i * 256) * 8) : "memory");
    }
}

__device__ __forceinline__ uint4 matrix(uint4 const* ptr) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(ptr))) : "memory");
    return v;
}

__device__ __forceinline__ void mma(uint4 a, unsigned b0, unsigned b1, float4& d) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float2 unpack(unsigned u) {
    __half2_raw const h{static_cast<unsigned short>(u), static_cast<unsigned short>(u >> 16)};
    return __half22float2(__half2(h));
}

__device__ __forceinline__ float gate(float x, float dot, float bias) {
    float const z = __fadd_rn(dot, bias);
    float const sig = __frcp_rn(__fadd_rn(1.0f, expf(-z)));
    return (2.0f * x) * sig;
}

template<bool Bottom>
__device__ __forceinline__ unsigned gate_pair(unsigned x, unsigned b, float4 d) {
    float2 const v = unpack(x), bias = unpack(b);
    float const lo = gate(v.x, Bottom ? d.z : d.x, bias.x);
    float const hi = gate(v.y, Bottom ? d.w : d.y, bias.y);
    __half2_raw const y = __floats2half2_rn(lo, hi);
    return static_cast<unsigned>(y.x) | (static_cast<unsigned>(y.y) << 16);
}

template<bool Bottom>
__device__ __forceinline__ uint4 gate_vector(uint4 v, uint4 bias, float4 const (&d)[4]) {
    return make_uint4(gate_pair<Bottom>(v.x, bias.x, d[0]),
                      gate_pair<Bottom>(v.y, bias.y, d[1]),
                      gate_pair<Bottom>(v.z, bias.z, d[2]),
                      gate_pair<Bottom>(v.w, bias.w, d[3]));
}

// One CTA owns 64 complete pixels from each branch. Each warp computes
// a 32x32 tile, reusing both operands across two 16-row/column panels.
static __global__ __launch_bounds__(256, 2)
void pixel128(half const* __restrict__ body, half const* __restrict__ side,
              half const* __restrict__ W, half const* __restrict__ b,
              half* __restrict__ out0, half* __restrict__ out1) {
    __shared__ uint4 sx[64][16];
    __shared__ uint4 sw[128][16];
    int const tile = blockIdx.x * 64;
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const m = (warp >> 2) * 32, n = (warp & 3) * 32;
    int const row = m + (lane >> 2), vec = (n >> 3) + (lane & 3);

    stage<64>(sx, body + tile * 128);
    stage<128>(sw, W);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    uint4 const bias = reinterpret_cast<uint4 const*>(b)[vec];

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        float4 acc[2][4] = {};
        int const r = lane & 15;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int const col = swizzle(r, k * 2 + (lane >> 4));
            uint4 const a0 = matrix(&sx[m + r][col]);
            uint4 const a1 = matrix(&sx[m + r + 16][col]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 const w = matrix(&sw[n + j * 16 + r][col]);
                mma(a0, w.x, w.z, acc[0][j * 2]);
                mma(a1, w.x, w.z, acc[1][j * 2]);
                mma(a0, w.y, w.w, acc[0][j * 2 + 1]);
                mma(a1, w.y, w.w, acc[1][j * 2 + 1]);
            }
        }

        // Save the four multiplicands before reusing sx. No warp may start
        // the side copy until all body ldmatrix and gate reads have finished.
        int const c = swizzle(row, vec);
        uint4 const x0 = sx[row][c],      x1 = sx[row + 8][c];
        uint4 const x2 = sx[row + 16][c], x3 = sx[row + 24][c];
        if (pass == 0) {
            __syncthreads();
            stage<64>(sx, side + tile * 128);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        // Weight rows p[8*j + 2*t + u] = 8*t + 2*j + u within each
        // 32-channel group, so lane t stores all four pairs in one vector.
        auto* dst = reinterpret_cast<uint4*>(pass == 0 ? out0 : out1)
                  + (tile + row) * 16 + vec;
        dst[ 0 * 16] = gate_vector<false>(x0, bias, acc[0]);
        dst[ 8 * 16] = gate_vector<true >(x1, bias, acc[0]);
        dst[16 * 16] = gate_vector<false>(x2, bias, acc[1]);
        dst[24 * 16] = gate_vector<true >(x3, bias, acc[1]);
    }
}

} // namespace fr_pa128_detail

// Contiguous FP16 NHWC [1,288,288,128], W[128,128] and b[128] as above.
// All bases 16-byte aligned; outputs disjoint from inputs and each other.
// Enqueue only; the caller owns CUDA error checks and stream synchronization.
static inline void launch_pa128(half const* body, half const* side, half const* W, half const* b,
                                half* out0, half* out1, cudaStream_t s) {
    fr_pa128_detail::pixel128<<<288 * 288 / 64, 256, 0, s>>>(body, side, W, b, out0, out1);
}
