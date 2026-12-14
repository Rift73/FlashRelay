#include "rd_plugin_common.h"
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

// =========================================================================
// Flash-ATD (Zero-Sort Regional 32x32 + 3x3 M=64 Adaptive Dictionary)
// Pure-CUDA Multi-Arch (SM75, SM80, SM86, SM89, SM120 + PTX) Zero-Spill TRT Plugin
//   - Unified all-resolution dynamic shape path (no fixed-size specialization)
// =========================================================================
using namespace nvinfer1;

namespace c22_atd {

static inline size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }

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
__device__ __forceinline__ int swz128(int r, int c8) { return c8 ^ (r & 7); }

__global__ __launch_bounds__(256, 2) void atd_pool_tile_kernel(
    __half const* __restrict__ x_in,
    __half const* __restrict__ dk_hat,
    float const* __restrict__ s_pool_ptr,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int H,
    int W,
    int th,
    int tw) {
    int const pb = th * 32 - H;
    int const pr = tw * 32 - W;

    int const tile = blockIdx.x;
    int const shalf = blockIdx.y;
    int const slot_base = shalf * 32;
    int const ty = tile / tw, tx = tile - ty * tw;
    int const org_y = ty * 32, org_x = tx * 32;

    int const tid = threadIdx.x;
    int const warp = tid >> 5, lane = tid & 31;
    int const g = lane >> 2, t4 = lane & 3;
    int const w_s = warp >> 2;
    int const w_c = warp & 3;
    float const s_pool = __ldg(s_pool_ptr);

    __shared__ __align__(16) __half sm_dk[32][128];
    __shared__ __align__(16) __half sm_x[32][128];
    __shared__ __align__(16) __half sm_wT[32][32];
    __shared__ float sm_invn[32];
    __shared__ float sm_den[32];

    #pragma unroll
    for (int i = tid; i < 32 * 16; i += 256) {
        int const r = i >> 4, c8 = i & 15;
        uint4 v = __ldg(reinterpret_cast<uint4 const*>(dk_hat + (slot_base + r) * 128 + c8 * 8));
        *reinterpret_cast<uint4*>(&sm_dk[r][swz128(r, c8) * 8]) = v;
    }
    if (tid < 32) sm_den[tid] = 0.f;
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) { acc[n][0] = 0.f; acc[n][1] = 0.f; acc[n][2] = 0.f; acc[n][3] = 0.f; }
    float den_r0 = 0.f, den_r1 = 0.f;

    #pragma unroll 1
    for (int panel = 0; panel < 32; ++panel) {
        int const tok_base = panel * 32;
        int const tr = tid >> 3;
        int const tc = tid & 7;
        int const ry = org_y + ((tok_base + tr) >> 5);
        int const rx = org_x + ((tok_base + tr) & 31);
        int const py = rd_mirror_idx_pad(ry, H, 0, pb);
        int const px = rd_mirror_idx_pad(rx, W, 0, pr);
        __half const* xp = x_in + (static_cast<size_t>(py) * W + px) * 128;
        float sq = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int const c8 = tc * 2 + p;
            uint4 v = __ldg(reinterpret_cast<uint4 const*>(xp + c8 * 8));
            *reinterpret_cast<uint4*>(&sm_x[tr][swz128(tr, c8) * 8]) = v;
            __half2 const* h2 = reinterpret_cast<__half2 const*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h2[k]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        if (tc == 0) sm_invn[tr] = 1.0f / fmaxf(sqrtf(sq), 1e-6f);
        __syncthreads();

        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        int const s_off = w_s * 16;
        int const t_off = w_c * 8;
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            unsigned a0, a1, a2, a3, b0, b1, b2, b3;
            int const ar = s_off + (lane & 15);
            int const ac8 = swz128(ar, k16 * 2 + (lane >> 4));
            ldmatrix_x4(a0, a1, a2, a3, &sm_dk[ar][ac8 * 8]);
            int const br = (t_off & ~15) + (lane & 15);
            int const bc8 = swz128(br, k16 * 2 + (lane >> 4));
            ldmatrix_x4(b0, b1, b2, b3, &sm_x[br][bc8 * 8]);
            if ((t_off & 8) == 0)
                mma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b2, c0, c1, c2, c3);
            else
                mma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b1, b3, c0, c1, c2, c3);
        }
        float const in0 = sm_invn[t_off + 2 * t4 + 0];
        float const in1 = sm_invn[t_off + 2 * t4 + 1];
        float const w00 = __expf(s_pool * (c0 * in0 - 1.0f));
        float const w01 = __expf(s_pool * (c1 * in1 - 1.0f));
        float const w10 = __expf(s_pool * (c2 * in0 - 1.0f));
        float const w11 = __expf(s_pool * (c3 * in1 - 1.0f));

        den_r0 += w00 + w01;
        den_r1 += w10 + w11;

        int const r_w0 = s_off + g;
        int const r_w1 = s_off + g + 8;
        int const lc_w = t_off + 2 * t4;
        *reinterpret_cast<__half2*>(&sm_wT[r_w0][lc_w ^ (((r_w0 >> 1) & 3) << 3)]) = __floats2half2_rn(w00, w01);
        *reinterpret_cast<__half2*>(&sm_wT[r_w1][lc_w ^ (((r_w1 >> 1) & 3) << 3)]) = __floats2half2_rn(w10, w11);
        __syncthreads();

        int const c_off = w_c * 32;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            unsigned a0, a1, a2, a3;
            int const ar_w = s_off + (lane & 15);
            int const ac_w = (kt * 16 + ((lane >> 4) << 3)) ^ (((ar_w >> 1) & 3) << 3);
            ldmatrix_x4(a0, a1, a2, a3, &sm_wT[ar_w][ac_w]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned v0, v1, v2, v3;
                int const vr = kt * 16 + (lane & 15);
                int const vc8 = swz128(vr, (c_off >> 3) + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(v0, v1, v2, v3, &sm_x[vr][vc8 * 8]);
                mma_m16n8k16_f32(acc[nj2 * 2 + 0][0], acc[nj2 * 2 + 0][1], acc[nj2 * 2 + 0][2], acc[nj2 * 2 + 0][3],
                                 a0, a1, a2, a3, v0, v1,
                                 acc[nj2 * 2 + 0][0], acc[nj2 * 2 + 0][1], acc[nj2 * 2 + 0][2], acc[nj2 * 2 + 0][3]);
                mma_m16n8k16_f32(acc[nj2 * 2 + 1][0], acc[nj2 * 2 + 1][1], acc[nj2 * 2 + 1][2], acc[nj2 * 2 + 1][3],
                                 a0, a1, a2, a3, v2, v3,
                                 acc[nj2 * 2 + 1][0], acc[nj2 * 2 + 1][1], acc[nj2 * 2 + 1][2], acc[nj2 * 2 + 1][3]);
            }
        }
        __syncthreads();
    }

    int const s_off = w_s * 16;
    int const c_off = w_c * 32;
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        size_t const b0 = (static_cast<size_t>(tile) * 64 + (slot_base + s_off + g)) * 128 + c_off + nj * 8 + 2 * t4;
        size_t const b1 = b0 + 8 * 128;
        num_out[b0 + 0] = acc[nj][0]; num_out[b0 + 1] = acc[nj][1];
        num_out[b1 + 0] = acc[nj][2]; num_out[b1 + 1] = acc[nj][3];
    }

    den_r0 += __shfl_xor_sync(0xffffffffu, den_r0, 1); den_r0 += __shfl_xor_sync(0xffffffffu, den_r0, 2);
    den_r1 += __shfl_xor_sync(0xffffffffu, den_r1, 1); den_r1 += __shfl_xor_sync(0xffffffffu, den_r1, 2);
    __shared__ float sm_den_w[4][32];
    if (t4 == 0) {
        sm_den_w[w_c][s_off + g] = den_r0;
        sm_den_w[w_c][s_off + g + 8] = den_r1;
    }
    __syncthreads();
    if (tid < 32) {
        float dtot = sm_den_w[0][tid] + sm_den_w[1][tid] + sm_den_w[2][tid] + sm_den_w[3][tid];
        den_out[static_cast<size_t>(tile) * 64 + slot_base + tid] = dtot;
    }
}

__global__ __launch_bounds__(128, 4) void atd_merge3x3_kernel(
    float const* __restrict__ num_in,
    float const* __restrict__ den_in,
    float const* __restrict__ dv_in,
    __half* __restrict__ vtab_out,
    int th,
    int tw) {
    int const tile = blockIdx.x;
    int const slot = blockIdx.y;
    int const ch = threadIdx.x;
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
    vtab_out[(static_cast<size_t>(tile) * 64 + slot) * 128 + ch] = __float2half_rn(val);
}

__global__ __launch_bounds__(128, 2) void atd_broadcast_kernel(
    __half const* __restrict__ x_in,
    __half const* __restrict__ dk_hat,
    __half const* __restrict__ vtab_in,
    float const* __restrict__ gate_in,
    float const* __restrict__ s_read_ptr,
    __half* __restrict__ y_out,
    int H,
    int W,
    int th,
    int tw) {
    int const pb = th * 32 - H;
    int const pr = tw * 32 - W;

    int const bid = blockIdx.x;
    int const tile = bid >> 4;
    int const slab = bid & 15;
    int const ty = tile / tw, tx = tile - ty * tw;
    int const org_y = ty * 32 + slab * 2;
    int const org_x = tx * 32;

    int const tid = threadIdx.x;
    int const warp = tid >> 5, lane = tid & 31;
    int const g = lane >> 2, t4 = lane & 3;
    float const s_read = __ldg(s_read_ptr);

    __shared__ __align__(16) __half sm_x[64][128];
    __shared__ __align__(16) __half sm_tab[64][128];
    __shared__ float sm_invn[64];
    __shared__ float sm_gate[128];

    sm_gate[tid] = __ldg(gate_in + tid);

    {
        int const tr = tid >> 1;
        int const th_lane = tid & 1;
        int const ry = org_y + (tr >> 5);
        int const rx = org_x + (tr & 31);
        int const py = rd_mirror_idx_pad(ry, H, 0, pb);
        int const px = rd_mirror_idx_pad(rx, W, 0, pr);
        __half const* xp = x_in + (static_cast<size_t>(py) * W + px) * 128;
        float sq = 0.f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int const c8 = th_lane * 8 + p;
            uint4 v = __ldg(reinterpret_cast<uint4 const*>(xp + c8 * 8));
            *reinterpret_cast<uint4*>(&sm_x[tr][swz128(tr, c8) * 8]) = v;
            __half2 const* h2 = reinterpret_cast<__half2 const*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h2[k]);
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
            int const ar = tok0 + (lane & 15);
            int const br = m16 * 16 + (lane & 15);
            ldmatrix_x4(a0, a1, a2, a3, &sm_x[ar][swz128(ar, k16 * 2 + (lane >> 4)) * 8]);
            ldmatrix_x4(b0, b1, b2, b3, &sm_tab[br][swz128(br, k16 * 2 + (lane >> 4)) * 8]);
            mma_m16n8k16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b2, d0a, d1a, d2a, d3a);
            mma_m16n8k16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b1, b3, d0b, d1b, d2b, d3b);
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
        l0[i] = __expf(l0[i] - m0);
        l1[i] = __expf(l1[i] - m1);
        sum0 += l0[i];
        sum1 += l1[i];
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    float const inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;

    unsigned r_reg[4][4];
    #pragma unroll
    for (int m16 = 0; m16 < 4; ++m16) {
        __half2 h0 = __floats2half2_rn(l0[m16 * 4 + 0] * inv0, l0[m16 * 4 + 1] * inv0);
        __half2 h1 = __floats2half2_rn(l1[m16 * 4 + 0] * inv1, l1[m16 * 4 + 1] * inv1);
        __half2 h2 = __floats2half2_rn(l0[m16 * 4 + 2] * inv0, l0[m16 * 4 + 3] * inv0);
        __half2 h3 = __floats2half2_rn(l1[m16 * 4 + 2] * inv1, l1[m16 * 4 + 3] * inv1);
        r_reg[m16][0] = *reinterpret_cast<unsigned*>(&h0);
        r_reg[m16][1] = *reinterpret_cast<unsigned*>(&h1);
        r_reg[m16][2] = *reinterpret_cast<unsigned*>(&h2);
        r_reg[m16][3] = *reinterpret_cast<unsigned*>(&h3);
    }

    __syncthreads();
    __half const* vt_base = vtab_in + static_cast<size_t>(tile) * 64 * 128;
    #pragma unroll
    for (int i = tid; i < 64 * 16; i += 128) {
        int const r = i >> 4, c8 = i & 15;
        uint4 v = __ldg(reinterpret_cast<uint4 const*>(vt_base + r * 128 + c8 * 8));
        *reinterpret_cast<uint4*>(&sm_tab[r][swz128(r, c8) * 8]) = v;
    }
    __syncthreads();

    int const tr0 = tok0 + g;
    int const tr1 = tr0 + 8;
    int const oy0 = org_y + (tr0 >> 5), ox0 = org_x + (tr0 & 31);
    int const oy1 = org_y + (tr1 >> 5), ox1 = org_x + (tr1 & 31);
    bool const v0_ok = (oy0 < H && ox0 < W);
    bool const v1_ok = (oy1 < H && ox1 < W);
    size_t const mp0 = static_cast<size_t>(oy0) * W + ox0;
    size_t const mp1 = static_cast<size_t>(oy1) * W + ox1;

    #pragma unroll
    for (int cj = 0; cj < 8; ++cj) {
        float o0a = 0.f, o1a = 0.f, o2a = 0.f, o3a = 0.f;
        float o0b = 0.f, o1b = 0.f, o2b = 0.f, o3b = 0.f;
        #pragma unroll
        for (int m16 = 0; m16 < 4; ++m16) {
            unsigned v0, v1, v2, v3;
            int const vr = m16 * 16 + (lane & 15);
            int const vc8 = swz128(vr, cj * 2 + (lane >> 4));
            ldmatrix_x4_trans(v0, v1, v2, v3, &sm_tab[vr][vc8 * 8]);
            mma_m16n8k16_f32(o0a, o1a, o2a, o3a, r_reg[m16][0], r_reg[m16][1], r_reg[m16][2], r_reg[m16][3], v0, v1, o0a, o1a, o2a, o3a);
            mma_m16n8k16_f32(o0b, o1b, o2b, o3b, r_reg[m16][0], r_reg[m16][1], r_reg[m16][2], r_reg[m16][3], v2, v3, o0b, o1b, o2b, o3b);
        }
        int const c_a = cj * 16 + 2 * t4;
        int const c_b = c_a + 8;
        __half2 x0a = *reinterpret_cast<__half2 const*>(&sm_x[tr0][swz128(tr0, cj * 2 + 0) * 8 + 2 * t4]);
        __half2 x1a = *reinterpret_cast<__half2 const*>(&sm_x[tr1][swz128(tr1, cj * 2 + 0) * 8 + 2 * t4]);
        __half2 x0b = *reinterpret_cast<__half2 const*>(&sm_x[tr0][swz128(tr0, cj * 2 + 1) * 8 + 2 * t4]);
        __half2 x1b = *reinterpret_cast<__half2 const*>(&sm_x[tr1][swz128(tr1, cj * 2 + 1) * 8 + 2 * t4]);
        float2 fx0a = __half22float2(x0a), fx1a = __half22float2(x1a);
        float2 fx0b = __half22float2(x0b), fx1b = __half22float2(x1b);
        float ga0 = sm_gate[c_a + 0], ga1 = sm_gate[c_a + 1];
        float gb0 = sm_gate[c_b + 0], gb1 = sm_gate[c_b + 1];
        if (v0_ok) {
            *reinterpret_cast<__half2*>(y_out + mp0 * 128 + c_a) = __floats2half2_rn(fmaf(ga0, o0a, fx0a.x), fmaf(ga1, o1a, fx0a.y));
            *reinterpret_cast<__half2*>(y_out + mp0 * 128 + c_b) = __floats2half2_rn(fmaf(gb0, o0b, fx0b.x), fmaf(gb1, o1b, fx0b.y));
        }
        if (v1_ok) {
            *reinterpret_cast<__half2*>(y_out + mp1 * 128 + c_a) = __floats2half2_rn(fmaf(ga0, o2a, fx1a.x), fmaf(ga1, o3a, fx1a.y));
            *reinterpret_cast<__half2*>(y_out + mp1 * 128 + c_b) = __floats2half2_rn(fmaf(gb0, o2b, fx1b.x), fmaf(gb1, o3b, fx1b.y));
        }
    }
}

class C22AgentATDPlugin final : public IPluginV3,
                                public IPluginV3OneCore,
                                public IPluginV3OneBuild,
                                public IPluginV3OneRuntime {
    int32_t hwc8_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1}; }

public:
    explicit C22AgentATDPlugin(int32_t h = 0) : hwc8_(h) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) C22AgentATDPlugin(hwc8_); }
    char const* getPluginName() const noexcept override { return "C22AgentATD_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }

    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t nb, DataType const*, int32_t) const noexcept override {
        if (nb < 1) return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t,
                            DimsExprs* out, int32_t, IExprBuilder&) noexcept override {
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t nbIn, int32_t) noexcept override {
        auto const req = (hwc8_ && (pos == 0 || pos == nbIn)) ? TensorFormat::kHWC8 : TensorFormat::kLINEAR;
        if (io[pos].desc.format != req) return false;
        if (pos == 0 || pos == 1 || pos == nbIn) return io[pos].desc.type == DataType::kHALF;
        if (pos >= 2 && pos < nbIn) return io[pos].desc.type == DataType::kFLOAT;
        return false;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbIn, DynamicPluginTensorDesc const*, int32_t nbOut) noexcept override {
        if (!in || nbIn != 6 || nbOut != 1) return 1;
        if (in[0].desc.dims.nbDims != 4 || in[0].desc.dims.d[0] != 1 || in[0].desc.dims.d[hwc8_ ? 1 : 3] != 128) return 1;
        if (in[1].desc.dims.nbDims != 2 || in[1].desc.dims.d[0] != 64 || in[1].desc.dims.d[1] != 128) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int64_t maxH = in[0].max.d[hd] > 0 ? in[0].max.d[hd] : in[0].desc.dims.d[hd];
        int64_t maxW = in[0].max.d[wd] > 0 ? in[0].max.d[wd] : in[0].desc.dims.d[wd];
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const max_nt = static_cast<size_t>((maxH + 31) / 32) * static_cast<size_t>((maxW + 31) / 32);
        return align256(max_nt * 64 * 128 * sizeof(float))
             + align256(max_nt * 64 * sizeof(float))
             + align256(max_nt * 64 * 128 * sizeof(__half));
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]), W = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const th = (H + 31) / 32, tw = (W + 31) / 32, nt = th * tw;
        auto const* x_in   = static_cast<__half const*>(in[0]);
        auto const* dk_hat = static_cast<__half const*>(in[1]);
        auto const* dv_in  = static_cast<float const*>(in[2]);
        auto const* gate   = static_cast<float const*>(in[3]);
        auto const* s_pool = static_cast<float const*>(in[4]);
        auto const* s_read = static_cast<float const*>(in[5]);
        auto* y_out        = static_cast<__half*>(out[0]);

        auto* ws_bytes = static_cast<uint8_t*>(workspace);
        size_t const num_bytes = align256(static_cast<size_t>(nt) * 64 * 128 * sizeof(float));
        size_t const den_bytes = align256(static_cast<size_t>(nt) * 64 * sizeof(float));
        float* num_buf = reinterpret_cast<float*>(ws_bytes);
        float* den_buf = reinterpret_cast<float*>(ws_bytes + num_bytes);
        __half* vtab   = reinterpret_cast<__half*>(ws_bytes + num_bytes + den_bytes);

        atd_pool_tile_kernel<<<dim3(nt, 2, 1), 256, 0, stream>>>(x_in, dk_hat, s_pool, num_buf, den_buf, H, W, th, tw);
        atd_merge3x3_kernel<<<dim3(nt, 64, 1), 128, 0, stream>>>(num_buf, den_buf, dv_in, vtab, th, tw);
        atd_broadcast_kernel<<<dim3(nt * 16, 1, 1), 128, 0, stream>>>(x_in, dk_hat, vtab, gate, s_read, y_out, H, W, th, tw);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
};

class C22AgentATDCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};

public:
    C22AgentATDCreator() { f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "C22AgentATD_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i)
            if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) C22AgentATDPlugin(h);
    }
};
static C22AgentATDCreator g_atd_creator;

nvinfer1::IPluginCreatorInterface* get_creator() noexcept { return &g_atd_creator; }
}  // namespace c22_atd

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    static nvinfer1::IPluginCreatorInterface* const cs[] = {c22_atd::get_creator()};
    nb = 1;
    return cs;
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
