// Near4Plus, SM120 / ready102 node 15 only. One translation unit replaces
// BOTH fast17 entry_transformer_block.o and entry_fused_ffn.o. The spatial kernel
// has a TU-local CUDA launch stub; use the exact original implementation.
#include "entry_ffn.cuh"
#include <algorithm>
#include <vector>

namespace fr_near4plus {
using entry_fused_ffn::ldmatrix_x4;
using entry_fused_ffn::ldmatrix_x4_trans;
using entry_fused_ffn::mma_m16n8k16_f16;
using entry_fused_ffn::mma_m16n8k16_f32;
using entry_fused_ffn::h2bits;
using entry_fused_ffn::h2_to_u32;
using entry_fused_ffn::swz64;
using entry_fused_ffn::swz128;
using entry_fused_ffn::st_u2_cs;
using entry_fused_ffn::proj_inter_col;
using entry_fused_ffn::apply_bias_act_h2;

constexpr int H = 288, Wimg = 288, Tokens = H * Wimg;
constexpr int Blocks = Tokens / 128;
constexpr size_t ActBytes = size_t(Tokens) * 128 * sizeof(__half);
static_assert(ActBytes == 21233664 && ActBytes % 256 == 0);
static_assert(size_t(Tokens) * sizeof(float2) < ActBytes);

struct KV {
    __half k[4][64][32];       // [2 * window + head][token][24 + pos8]
    __half v[4][64][32];
};
struct alignas(16) Tile {
    __half y[128][128];         // LN -> gated O -> projection -> normalized sum
    __half b[2][2][64][64];    // front stages, then [K64][N64] of W1 / FC1_hi
    union {
        KV kv;
        __half scratch[128][128]; // K,V retired -> original X -> high GELU
    };
};
static_assert(sizeof(Tile) == 98304 && Blocks == 648);

__device__ __forceinline__ int pixel(int base, int r) {
    return base + ((r >> 3) & 7) * Wimg + ((r >> 3) & 8) + (r & 7);
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(sm));
}
__device__ __forceinline__ void copy16(void* dst, __half const* src) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(sm), "l"(src) : "memory");
}
template<int Keep>
__device__ __forceinline__ void ready() {
    asm volatile("cp.async.wait_group %0;" :: "n"(Keep) : "memory");
    __syncthreads();
}

__device__ __forceinline__ int swz32_v2(int r, int c8) { return c8 ^ ((r >> 1) & 3); }
__device__ __forceinline__ unsigned bias_pair(unsigned v, unsigned b) {
    __half2 h = __hadd2(h2bits(v), h2bits(b));
    return *reinterpret_cast<unsigned const*>(&h);
}

// Original 448-wide matmul_smY_shfl writes four *untransposed* half2
// fragments per lane: logical 32*n + 8*t + 2*j + e came from W row
// 32*n + 8*j + 2*t + e. B, unlike W, is already in logical order.
// Invert this interleave at cp.async only for the 24-wide Q/K slices,
// which can straddle a physical 32-row panel. V/G keep their raw order.
__device__ __forceinline__ int qk_weight_row(int c) {
    return (c & ~30) | ((c & 6) << 2) | ((c & 24) >> 2);
}

// Rows 0..31: V or G. 32..55: K or Q. 56..63 of the high stage
// hold 64 consecutive positional vectors, reused by both windows.
// All branches here are warp-uniform. Commit even on the idle low-stage
// warps so wait_group counts are the same for every participant.
template<bool QG, int KS>
__device__ __forceinline__ void load_stage(Tile& sm, int hp,
        __half const* W, __half const* pos) {
    int const r = threadIdx.x >> 3, c8 = threadIdx.x & 7;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int const gh = 2 * hp + h;
        if (r < 56) {
            int const row = r < 32 ? (QG ? 320 : 192) + 32 * gh + r
                                   : qk_weight_row((QG ? 0 : 96) + 24 * gh + r - 32);
            copy16(&sm.b[KS][h][r][swz64(r, c8) * 8],
                   W + row * 128 + KS * 64 + c8 * 8);
        } else if constexpr (KS == 1) {
            copy16(&sm.b[KS][h][r][c8 * 8],
                   pos + (gh * 64 + (r - 56) * 8 + c8) * 8);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// A warp owns 16 tokens and one head. Seven N8 fragments, each reduced
// by the original eight ordered K16 f16 MMA steps. No dummy eighth MMA.
struct Panel {
    unsigned lo[7], hi[7];
};

template<int KS>
__device__ __forceinline__ void accumulate(Tile const& sm, Panel& a) {
    int const wm = threadIdx.x >> 6, h = (threadIdx.x >> 5) & 1;
    int const lane = threadIdx.x & 31;
    int const ar = 16 * wm + (lane & 15);
    #pragma unroll
    for (int kh = 0; kh < 4; ++kh) {
        unsigned a0, a1, a2, a3;
        int const ac8 = KS * 8 + kh * 2 + (lane >> 4);
        ldmatrix_x4(a0, a1, a2, a3, &sm.y[ar][swz128(ar, ac8) * 8]);
        int const bc8 = kh * 2 + ((lane >> 3) & 1);
        #pragma unroll
        for (int j = 0; j < 6; j += 2) {
            unsigned b0, b1, b2, b3;
            int const br = j * 8 + ((lane & 7) | ((lane >> 1) & 8));
            ldmatrix_x4(b0, b1, b2, b3, &sm.b[KS][h][br][swz64(br, bc8) * 8]);
            mma_m16n8k16_f16(a.lo[j], a.hi[j], a0, a1, a2, a3, b0, b1, a.lo[j], a.hi[j]);
            mma_m16n8k16_f16(a.lo[j+1], a.hi[j+1], a0, a1, a2, a3, b2, b3, a.lo[j+1], a.hi[j+1]);
        }
        // Lanes 0..15 give the same two 8x8 addresses as b0,b1 above.
        int const br = 48 + (lane & 7);
        unsigned b0, b1;
        ldmatrix_x2(b0, b1, &sm.b[KS][h][br][swz64(br, bc8) * 8]);
        mma_m16n8k16_f16(a.lo[6], a.hi[6], a0, a1, a2, a3, b0, b1, a.lo[6], a.hi[6]);
    }
}

// One thread holds two rows separated by eight. Each row has four
// consecutive half2 of the raw V/G vector and three strided Q/K half2.
template<bool QG>
__device__ __forceinline__ void add_bias(Panel& a, __half const* B, int gh, int t4) {
    auto const bv = __ldg(reinterpret_cast<uint4 const*>(
        B + (QG ? 320 : 192) + gh * 32 + t4 * 8));
    unsigned const packed[4] = {bv.x, bv.y, bv.z, bv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a.lo[j] = bias_pair(a.lo[j], packed[j]);
        a.hi[j] = bias_pair(a.hi[j], packed[j]);
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        unsigned const b = __ldg(reinterpret_cast<unsigned const*>(
            B + (QG ? 0 : 96) + gh * 24 + j * 8 + t4 * 2));
        a.lo[j+4] = bias_pair(a.lo[j+4], b);
        a.hi[j+4] = bias_pair(a.hi[j+4], b);
    }
}

__device__ __forceinline__ unsigned position(Tile const& sm, int h, int r, int t4) {
    return *reinterpret_cast<unsigned const*>(
        &sm.b[1][h][56 + (r >> 3)][(r & 7) * 8 + t4 * 2]);
}

__device__ __forceinline__ uint4 packed4(unsigned const (&v)[7]) {
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void put_kv(Tile& sm, int lh, int r, int t4,
                                        unsigned const (&a)[7], unsigned pk) {
    *reinterpret_cast<uint4*>(&sm.kv.v[lh][r][swz32_v2(r, t4) * 8]) = packed4(a);
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        *reinterpret_cast<unsigned*>(&sm.kv.k[lh][r][swz32_v2(r, j) * 8 + t4 * 2]) = a[4 + j];
    *reinterpret_cast<unsigned*>(&sm.kv.k[lh][r][swz32_v2(r, 3) * 8 + t4 * 2]) = pk;
}

// Match the actual 448 full-tile LayerNorm. Only the pixel address
// differs: each half warp reduces one complete token in its original order.
__device__ __forceinline__ void normalize(Tile& sm, int base, __half const* X,
                                          __half const* ln_w, __half const* ln_b) {
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const j = lane & 15, hw = lane >> 4;
    uint2 const lw_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j);
    uint2 const lb_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j);
    uint2 const lw_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j + 16);
    uint2 const lb_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j + 16);
    float2 const lw0 = __half22float2(h2bits(lw_u0.x)), lw1 = __half22float2(h2bits(lw_u0.y));
    float2 const lb0 = __half22float2(h2bits(lb_u0.x)), lb1 = __half22float2(h2bits(lb_u0.y));
    float2 const lw2 = __half22float2(h2bits(lw_u1.x)), lw3 = __half22float2(h2bits(lw_u1.y));
    float2 const lb2 = __half22float2(h2bits(lb_u1.x)), lb3 = __half22float2(h2bits(lb_u1.y));
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int const r = warp * 8 + ri * 2 + hw;
        int const gr = pixel(base, r);
        uint2 const* xp = reinterpret_cast<uint2 const*>(X + static_cast<size_t>(gr) * 128);
        uint2 const xu0 = __ldg(xp + j);
        uint2 const xu1 = __ldg(xp + j + 16);
        float2 const x0 = __half22float2(h2bits(xu0.x)), x1 = __half22float2(h2bits(xu0.y));
        float2 const z0 = __half22float2(h2bits(xu1.x)), z1 = __half22float2(h2bits(xu1.y));
        float const f0 = x0.x, f1 = x0.y, f2 = x1.x, f3 = x1.y;
        float const g0 = z0.x, g1 = z0.y, g2 = z1.x, g3 = z1.y;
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
        *reinterpret_cast<uint2*>(&sm.y[r][c8_0 * 8 + (j & 1) * 4]) = y_u0;

        uint2 y_u1;
        reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
        reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));
        int const c8_1 = swz128(r, (j + 16) >> 1);
        *reinterpret_cast<uint2*>(&sm.y[r][c8_1 * 8 + (j & 1) * 4]) = y_u1;
    }
}

// Deliberately keep the two rounding points: normalized PV is already
// half here, then sigmoid division is FP32 and rounds to half again.
__device__ __forceinline__ uint4 apply_gate(uint4 yq, uint4 const& gq) {
    __half2* yh = reinterpret_cast<__half2*>(&yq);
    __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
        yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
    }
    return yq;
}

struct HeadPair { uint4 lo, hi; }; // two rows, eight consecutive half values each

// entry_bifocal_attn::near_w8_4w_kernel<2,0,false,true,true>.
// Q is already in precisely the two register groups ldmatrix.x4 would
// return. No pre-scaling. K and V use the original swizzle and instructions.
__device__ __forceinline__ HeadPair attend(Tile const& sm, Panel const& qg, int lhead,
                                           unsigned pq0, unsigned pq1) {
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
    int const lane = threadIdx.x & 31;
    unsigned const q_reg[2][4] = {
        {qg.lo[4], qg.hi[4], qg.lo[5], qg.hi[5]},
        {qg.lo[6], qg.hi[6], pq0, pq1}
    };
    unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
    float denom0 = 0.f, denom1 = 0.f;
    {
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
                ldmatrix_x4(k0, k1, k2, k3, &sm.kv.k[lhead][kr][kc8 * 8]);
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
                ldmatrix_x4_trans(v0, v1, v2, v3, &sm.kv.v[lhead][vr][vc8 * 8]);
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
    uint4 const u0 = make_uint4(pv0[0], pv0[1], pv0[2], pv0[3]);
    uint4 const u1 = make_uint4(pv1[0], pv1[1], pv1[2], pv1[3]);
    return {apply_gate(u0, packed4(qg.lo)), apply_gate(u1, packed4(qg.hi))};
}

// Each warp writes exactly the channel block consumed by W1. The input
// swizzle never crosses c=64, so the two halves have independent lifetimes.
template<int Pair>
__device__ __forceinline__ void stage_o(Tile& sm, HeadPair const& o) {
    int const tid = threadIdx.x, r = (tid >> 6) * 16 + ((tid >> 2) & 7);
    int const c8 = Pair * 8 + ((tid >> 5) & 1) * 4 + (tid & 3);
    *reinterpret_cast<uint4*>(&sm.y[r][swz128(r, c8) * 8]) = o.lo;
    *reinterpret_cast<uint4*>(&sm.y[r + 8][swz128(r + 8, c8) * 8]) = o.hi;
}

// The exact same physical W as super_proj_sum_lng_kernel. Stage both
// 64-row output panels, so each A fragment is shared by both N halves.
template<int KS>
__device__ __forceinline__ void load_dense(Tile& sm, __half const* W) {
    int const r = threadIdx.x >> 3, c8 = threadIdx.x & 7;
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh)
        copy16(&sm.b[KS][nh][r][swz64(r, c8) * 8],
               W + (nh * 64 + r) * 128 + KS * 64 + c8 * 8);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void prefetch_skip(Tile& sm, int base, __half const* X) {
    int const tid = threadIdx.x, c = (tid & 15) * 8;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const r = it * 32 + (tid >> 4);
        copy16(&sm.scratch[r][c], X + pixel(base, r) * 128 + c);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

struct Acc128 { unsigned lo[8], hi[8]; };
__device__ __forceinline__ void gemm128(Tile const& sm, Acc128& a) {
    int const wm = threadIdx.x >> 6, wn = (threadIdx.x >> 5) & 1;
    int const lane = threadIdx.x & 31, ar = wm * 16 + (lane & 15);
    // For every output, K=0..127 in eight m16n8k16 FP16-accumulate steps.
    // Unlike QKVG, both these GEMMs use the SM120 b0,b2 / b1,b3 layout.
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const c8 = kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &sm.y[ar][swz128(ar, ks * 8 + c8) * 8]);
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned b0, b1, b2, b3;
                    int const br = wn * 32 + j * 16 + (lane & 15);
                    int const i = nh * 4 + j * 2;
                    ldmatrix_x4(b0, b1, b2, b3, &sm.b[ks][nh][br][swz64(br, c8) * 8]);
                    mma_m16n8k16_f16(a.lo[i], a.hi[i], a0, a1, a2, a3, b0, b2, a.lo[i], a.hi[i]);
                    mma_m16n8k16_f16(a.lo[i+1], a.hi[i+1], a0, a1, a2, a3, b1, b3, a.lo[i+1], a.hi[i+1]);
                }
            }
        }
    }
}

// Apply the original half bias add for W1, or float bias + exact_gelu
// followed by half rounding for FC1_hi. Preserve raw lane-vector order.
template<bool Gelu>
__device__ __forceinline__ void store_dense(__half (&dst)[128][128],
                                            Acc128 const& a, __half const* bias) {
    int const wm = threadIdx.x >> 6, wn = (threadIdx.x >> 5) & 1;
    int const group = (threadIdx.x >> 2) & 7, t4 = threadIdx.x & 3;
    int const r0 = wm * 16 + group, r1 = r0 + 8;
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const pcol = nh * 64 + wn * 32 + t4 * 8;
        uint4 const bv = __ldg(reinterpret_cast<uint4 const*>(bias + pcol));
        *reinterpret_cast<uint4*>(&dst[r0][proj_inter_col(r0, pcol)]) = make_uint4(
            apply_bias_act_h2<Gelu>(a.lo[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<Gelu>(a.lo[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<Gelu>(a.lo[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<Gelu>(a.lo[nh*4+3], h2bits(bv.w)));
        *reinterpret_cast<uint4*>(&dst[r1][proj_inter_col(r1, pcol)]) = make_uint4(
            apply_bias_act_h2<Gelu>(a.hi[nh*4+0], h2bits(bv.x)), apply_bias_act_h2<Gelu>(a.hi[nh*4+1], h2bits(bv.y)),
            apply_bias_act_h2<Gelu>(a.hi[nh*4+2], h2bits(bv.z)), apply_bias_act_h2<Gelu>(a.hi[nh*4+3], h2bits(bv.w)));
    }
}

// Reduction trees, rounding sites and affine operations below follow
// super_proj_sum_lng_kernel<true>. Local rows address 2 x 8x8 windows;
// only global reads/writes map them back to the original NHWC pixel.
__device__ __forceinline__ void sum_norm(Tile& sm, int base,
        __half const* ln1_w, __half const* ln1_b,
        __half* SUM_OUT, float2* STATS_OUT) {
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const j = lane & 15, hw = lane >> 4;
    #pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        int const r = warp * 8 + ri * 2 + hw, gr = pixel(base, r), xbit = (r & 1) << 5;
        uint2 const pu0 = *reinterpret_cast<uint2 const*>(&sm.y[r][(j * 4) ^ xbit]);
        uint2 const pu1 = *reinterpret_cast<uint2 const*>(&sm.y[r][((j + 16) * 4) ^ xbit]);
        uint2 const su0 = *reinterpret_cast<uint2 const*>(&sm.scratch[r][j * 4]);
        uint2 const su1 = *reinterpret_cast<uint2 const*>(&sm.scratch[r][(j + 16) * 4]);
        __half2 const r0h = __hadd2(h2bits(pu0.x), h2bits(su0.x)), r1h = __hadd2(h2bits(pu0.y), h2bits(su0.y));
        __half2 const r2h = __hadd2(h2bits(pu1.x), h2bits(su1.x)), r3h = __hadd2(h2bits(pu1.y), h2bits(su1.y));
        {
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
        if (j == 0) STATS_OUT[gr] = make_float2(mean, inv);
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
        *reinterpret_cast<uint2*>(&sm.y[r][swz128(r, j >> 1) * 8 + (j & 1) * 4]) = y0;
        *reinterpret_cast<uint2*>(&sm.y[r][swz128(r, (j + 16) >> 1) * 8 + (j & 1) * 4]) = y1;
    }
}

__device__ __forceinline__ void high_norm(Tile const& sm, int base,
        float const* ln2_w, float const* ln2_b, __half* G_LN_OUT) {
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const j = lane & 15, hw = lane >> 4;
    #pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        int const r = warp * 8 + ri * 2 + hw, gr = pixel(base, r);
        int const xbit = (r & 1) << 5;
        uint2 const qg0 = *reinterpret_cast<uint2 const*>(&sm.scratch[r][(j * 4) ^ xbit]);
        uint2 const qg1 = *reinterpret_cast<uint2 const*>(&sm.scratch[r][((j + 16) * 4) ^ xbit]);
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

__global__ __launch_bounds__(512, 1)
void near4plus_kernel(
    __half const* __restrict__ X, __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b, __half const* __restrict__ W,
    __half const* __restrict__ B, __half const* __restrict__ pq,
    __half const* __restrict__ pk,
    __half const* __restrict__ W1, __half const* __restrict__ B1,
    __half const* __restrict__ ln1_w, __half const* __restrict__ ln1_b,
    __half const* __restrict__ W2_hi, __half const* __restrict__ B2_hi,
    float const* __restrict__ ln2_w, float const* __restrict__ ln2_b,
    __half* __restrict__ gln, __half* __restrict__ sum, float2* __restrict__ stats
#ifdef SIX_NEAR4PLUS_DUMP
    , __half* __restrict__ gated
#endif
) {
    extern __shared__ __align__(16) unsigned char raw[];
    Tile& sm = *reinterpret_cast<Tile*>(raw);
    int const bid = blockIdx.x, base = (bid / 18) * (8 * Wimg) + (bid % 18) * 16;
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const wm = warp >> 1, h = warp & 1, t4 = lane & 3;
    int const lh = 2 * (wm >> 2) + h;
    int const r = (wm & 3) * 16 + (lane >> 2);
    HeadPair pair{};

    load_stage<false, 0>(sm, 0, W, pk);
    load_stage<false, 1>(sm, 0, W, pk);
    normalize(sm, base, X, ln_w, ln_b);

    // Two head groups: 0/1 then 2/3. All warps commit and wait uniformly.
    // Each ready() publishes the incoming stage AND releases the other slot.
    #pragma unroll 1
    for (int hp = 0; hp < 2; ++hp) {
        int const gh = 2 * hp + h;
        ready<1>(); // also protects K/V from reuse until previous attention is done
        {
            Panel kv{};
            accumulate<0>(sm, kv);
            ready<0>();
            load_stage<true, 0>(sm, hp, W, pq);
            accumulate<1>(sm, kv);
            add_bias<false>(kv, B, gh, t4);
            put_kv(sm, lh, r,     t4, kv.lo, position(sm, h, r,     t4));
            put_kv(sm, lh, r + 8, t4, kv.hi, position(sm, h, r + 8, t4));
        }
        ready<0>(); // publish all K/V across the four contributing warps
        load_stage<true, 1>(sm, hp, W, pq);
        Panel qg{};
        accumulate<0>(sm, qg);
        ready<0>();
        if (!hp) {
            load_stage<false, 0>(sm, 1, W, pk);
        } else {
            // The last Q/G low-K readers just crossed ready<0>(). Replace
            // only low Y (c8=0..7); Q/G high-K still needs c8=8..15.
            load_dense<0>(sm, W1);
            stage_o<0>(sm, pair);
        }
        accumulate<1>(sm, qg);
        add_bias<true>(qg, B, gh, t4);
        unsigned const pq0 = position(sm, h, r,     t4);
        unsigned const pq1 = position(sm, h, r + 8, t4);
        __syncthreads(); // protect both high Y and B[1], including the positional tail
        if (!hp) load_stage<false, 1>(sm, 1, W, pk);
        else     load_dense<1>(sm, W1);

        pair = attend(sm, qg, lh, pq0, pq1);
#ifdef SIX_NEAR4PLUS_DUMP
        // Debug only. The old O slot is distinct from all three FFN results.
        int const mp = pixel(base, wm * 16 + (lane >> 2));
        int const col = gh * 32 + t4 * 8;
        *reinterpret_cast<uint4*>(gated + mp * 128 + col) = pair.lo;
        *reinterpret_cast<uint4*>(gated + (mp + Wimg) * 128 + col) = pair.hi;
#endif
    }
    stage_o<1>(sm, pair);
    ready<0>(); // both W1 panels and gated Y are ready; K/V have no remaining readers

    prefetch_skip(sm, base, X);
    {
        Acc128 proj{};
        gemm128(sm, proj);
        ready<0>(); // original X in scratch, all gated-Y and W1 reads finished
        load_dense<0>(sm, W2_hi);
        load_dense<1>(sm, W2_hi);
        store_dense<false>(sm.y, proj, B1);
    }
    __syncthreads();
    sum_norm(sm, base, ln1_w, ln1_b, sum, stats);
    ready<0>(); // high FC1 weights, normalized sum published; SKIP scratch retired
    {
        Acc128 hi{};
        gemm128(sm, hi);
        // Write GELU to the old SKIP slot, not the live activation matrix.
        store_dense<true>(sm.scratch, hi, B2_hi);
    }
    __syncthreads();
    high_norm(sm, base, ln2_w, ln2_b, gln);
}

// Keep the existing V3 plugin interface. Only the static first-block
// packing is eligible; the two-head/shifted/other-shape paths stay stock.
static bool matches(nvinfer1::PluginTensorDesc const* in, int ni) noexcept {
    if (!in || ni != 19) return false;
    for (int i = 0; i < ni; ++i) {
        auto const dtype = (i >= 13 && i <= 16) ? nvinfer1::DataType::kFLOAT
                                               : nvinfer1::DataType::kHALF;
        if (in[i].type != dtype || in[i].format != nvinfer1::TensorFormat::kLINEAR)
            return false;
        auto const& d = in[i].dims;
        switch (i) {
        case 0:
            if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != H || d.d[2] != Wimg || d.d[3] != 128)
                return false;
            break;
        case 3: case 7: case 11: case 17:
            if (d.nbDims != 2 || d.d[0] != (i == 3 ? 448 : i == 11 ? 256 : 128) || d.d[1] != 128)
                return false;
            break;
        case 5: case 6:
            if (d.nbDims != 3 || d.d[0] != 4 || d.d[1] != 64 || d.d[2] != 8) return false;
            break;
        case 15:
            if (d.nbDims != 3 || d.d[0] != 3 || d.d[1] != 3 || d.d[2] != 128) return false;
            break;
        default:
            if (d.nbDims != 1 || d.d[0] != (i == 4 ? 448 : i == 12 ? 256 : 128)) return false;
            break;
        }
    }
    return true;
}

} // namespace fr_near4plus

namespace fr_norm_gemm_host {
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
}  // namespace fr_norm_gemm_host

namespace fr_attn_near_host {
void launch_near_band(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask,
    cudaStream_t stream);
}  // namespace fr_attn_near_host

namespace entry_attn_far_host {
void launch_w32_band(
    int nf, int shifted, int half_qk, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    const int4* desc, int ntiles, __half* out,
    int H, int W, int p0, int M_band, int o_ring_mask,
    cudaStream_t stream);
}  // namespace entry_attn_far_host

namespace entry_bifocal_attn {
void launch_near_fp32qk_band(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask,
    cudaStream_t stream);
void launch_near4_band(
    int shift, int half_qk, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask,
    cudaStream_t stream);
}  // namespace entry_bifocal_attn

namespace entry_smooth_query {
int launch_smooth_q_w32_band(
    __half* qkvg,
    __half const* X_band,
    __half const* ln_w,
    __half const* ln_b,
    __half const* sq_w,
    __half const* sq_b,
    float* ws_qbar,
    int H, int W, int p0, int r0, int r1,
    int pack_qk, int head_idx, cudaStream_t stream) noexcept;
}  // namespace entry_smooth_query

namespace entry_transformer_block {
using namespace nvinfer1;

static inline size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }

static inline int next_pow2(int v) noexcept {
    int p = 16;
    while (p < v && p < (1 << 20)) p <<= 1;
    return p;
}

static inline int mirror_idx_pad_host(int v, int side, int pad_lo, int pad_hi) noexcept {
    if (v < 0) return (side > pad_lo) ? -v : 0;
    if (v >= side) return (side > pad_hi) ? (2 * (side - 1) - v) : (side - 1);
    return v;
}

static inline int query_l2_bytes() noexcept {
    int dev = 0, l2 = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 64 * 1024 * 1024;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) return 64 * 1024 * 1024;
    return l2;
}

struct BandSpec {
    int r0{0}, r1{0};          // Physical Far/band output query row range [r0, r1)
    int p0{0}, p1{0};          // NormGemm producer row range [p0, p1)
    int wy0{0}, wy1{0};        // Near window-row range [wy0, wy1)
    int far_off{0}, far_cnt{0};// Slice into d_desc_
    int ffn_r0{0}, ffn_r1{0};  // SpatialFFN finalized output row range
    int proj_r0{0}, proj_r1{0};// ProjFuse producer row range (with 1-row halo)
};

struct BlockPlan {
    std::vector<BandSpec> bands; // Stored in execution order
    std::vector<int4> far_descs;
    int ring_H{0};         // 0 => full-frame O (no ring wrap), else power-of-2
    int o_ring_mask{-1};   // -1 => full-frame O, else ring_H - 1
    size_t ws_shared{0};
    size_t ws_o{0};
    size_t ws_total{0};
};

static void build_plan(
    BlockPlan& plan, int H, int W, int n_near, int near_shift, int far_shift,
    int l2_bytes, bool reverse_order) {
    plan.bands.clear();
    plan.far_descs.clear();
    plan.ring_H = 0;
    plan.o_ring_mask = -1;
    plan.ws_shared = 0;
    plan.ws_o = 0;
    plan.ws_total = 0;
    if (H <= 0 || W <= 0) return;

    int const nf = 4 - n_near;
    int const nsh = near_shift ? 4 : 0;
    int const fsh = far_shift ? 16 : 0;
    size_t const row_qkvg = static_cast<size_t>(W) * 448u * sizeof(__half);
    size_t const full_qkvg = static_cast<size_t>(H) * row_qkvg;

    bool single_band = false;
    int target_h = 128;
    // RTX 3080 / tiny L2 (<16 MiB): keep full-frame to avoid starving SMs
    // RTX 5090 / huge L2 (full QKVG <= 85% L2): full-frame already fits L2
    if (l2_bytes < 16 * 1024 * 1024 || H <= 64 ||
        full_qkvg <= (static_cast<size_t>(l2_bytes) * 85u) / 100u) {
        single_band = true;
    } else {
        // Target ~62% of L2 for QKVG_band (~41.6 MB on 64 MiB L2 -> 128 rows = optimal 2-band @ W=360)
        size_t const budget = (static_cast<size_t>(l2_bytes) * 62u) / 100u;
        int est = static_cast<int>(budget / row_qkvg);
        if (nf > 0) {
            target_h = std::max(64, (est / 32) * 32);
        } else {
            target_h = std::max(32, (est / 8) * 8);
        }
        if (target_h >= H) single_band = true;
    }

    std::vector<int> bounds;
    bounds.push_back(0);
    if (!single_band) {
        if (nf > 0) {
            std::vector<int> fcuts;
            for (int oy = -fsh + 32; oy < H; oy += 32) {
                if (oy > 0) fcuts.push_back(oy);
            }
            int cur = 0;
            while (H - cur > target_h + 16) {
                int best = -1;
                int best_err = 1 << 30;
                int const goal = cur + target_h;
                for (int c : fcuts) {
                    if (c <= cur + 31) continue;
                    if (H - c < 32) continue;
                    int err = std::abs(c - goal);
                    if (err < best_err || (err == best_err && c > best)) {
                        best_err = err;
                        best = c;
                    }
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
        pband[pb].r0 = bounds[pb];
        pband[pb].r1 = bounds[pb + 1];
        pband[pb].wy0 = 1 << 30;
        pband[pb].wy1 = 0;
    }

    int const nh_far = (H + fsh + 31) >> 5;
    int const pb_far = nh_far * 32 - H - fsh;
    std::vector<std::vector<int>> band_far_oys(B);
    std::vector<std::vector<int4>> band_descs(B);
    if (nf > 0) {
        for (int oy = -fsh; oy < H; oy += 32) {
            int const y_first = std::max(0, oy);
            int const y_end = std::min(H, oy + 32);
            if (y_end <= y_first) continue;
            int owner = B - 1;
            for (int pb = 0; pb < B; ++pb) {
                if (y_first >= bounds[pb] && y_first < bounds[pb + 1]) { owner = pb; break; }
            }
            band_far_oys[owner].push_back(oy);
            for (int ox = -fsh; ox < W; ox += 32) {
                int const y0 = oy < 0 ? -oy : 0;
                int const x0 = ox < 0 ? -ox : 0;
                int const y1 = (H - oy < 32) ? (H - oy) : 32;
                int const x1 = (W - ox < 32) ? (W - ox) : 32;
                int const vh = y1 - y0, vw = x1 - x0;
                int const valid = vh * vw;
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
        int const y_first = std::max(0, oy);
        int const y_last = std::min(H, oy + 8) - 1;
        if (y_last < y_first) continue;
        int const key_y = rev ? y_first : y_last;
        int owner = B - 1;
        for (int pb = 0; pb < B; ++pb) {
            if (key_y >= bounds[pb] && key_y < bounds[pb + 1]) { owner = pb; break; }
        }
        pband[owner].wy0 = std::min(pband[owner].wy0, wy);
        pband[owner].wy1 = std::max(pband[owner].wy1, wy + 1);
    }
    for (int pb = 0; pb < B; ++pb) {
        if (pband[pb].wy0 > pband[pb].wy1) {
            pband[pb].wy0 = 0;
            pband[pb].wy1 = 0;
        }
    }

    plan.bands.resize(B);
    size_t max_qkvg = 0;
    size_t max_ffn = 0;
    int max_live_span = 0;

    if (!rev) {
        int prev_o_done = 0;
        int prev_ffn_end = 0;
        for (int bi = 0; bi < B; ++bi) {
            int const pb = bi;
            auto& bs = plan.bands[bi];
            bs = pband[pb];
            bs.far_off = static_cast<int>(plan.far_descs.size());
            bs.far_cnt = static_cast<int>(band_descs[pb].size());
            plan.far_descs.insert(plan.far_descs.end(), band_descs[pb].begin(), band_descs[pb].end());

            int min_ry = H, max_ry = -1;
            for (int oy : band_far_oys[pb]) {
                for (int dy = 0; dy < 32; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, fsh, pb_far);
                    if (ry < min_ry) min_ry = ry;
                    if (ry > max_ry) max_ry = ry;
                }
            }
            for (int wy = bs.wy0; wy < bs.wy1; ++wy) {
                int const oy = wy * 8 - nsh;
                for (int dy = 0; dy < 8; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, nsh, pb_near);
                    if (ry < min_ry) min_ry = ry;
                    if (ry > max_ry) max_ry = ry;
                }
            }
            if (min_ry > max_ry) { min_ry = bs.r0; max_ry = bs.r1 - 1; }
            bs.p0 = min_ry;
            bs.p1 = max_ry + 1;
            max_qkvg = std::max(max_qkvg, static_cast<size_t>(bs.p1 - bs.p0) * row_qkvg);

            int next_near_min_y = H;
            for (int pb2 = pb + 1; pb2 < B; ++pb2) {
                if (pband[pb2].wy1 > pband[pb2].wy0) {
                    int const y_min = std::max(0, pband[pb2].wy0 * 8 - nsh);
                    if (y_min < next_near_min_y) next_near_min_y = y_min;
                }
            }
            int const o_done = (bi + 1 == B) ? H : std::min(bs.r1, next_near_min_y);

            bs.ffn_r0 = prev_ffn_end;
            bs.ffn_r1 = (bi + 1 == B) ? H : std::max(bs.ffn_r0, o_done - 1);
            if (bs.ffn_r1 > bs.ffn_r0) {
                bs.proj_r0 = std::max(0, bs.ffn_r0 - 1);
                bs.proj_r1 = std::min(H, bs.ffn_r1 + 1);
                size_t const fr = static_cast<size_t>(bs.proj_r1 - bs.proj_r0);
                size_t const hb = align256(fr * static_cast<size_t>(W) * 256u * sizeof(__half));
                size_t const sb = align256(fr * static_cast<size_t>(W) * 128u * sizeof(__half));
                max_ffn = std::max(max_ffn, hb + sb);
            } else {
                bs.proj_r0 = bs.proj_r1 = bs.ffn_r0;
            }

            int const live_lo = std::min(bs.ffn_r1 > bs.ffn_r0 ? bs.proj_r0 : prev_o_done, prev_o_done);
            int const live_hi = bs.r1 - 1;
            if (live_hi >= live_lo) max_live_span = std::max(max_live_span, live_hi - live_lo + 1);

            prev_o_done = o_done;
            prev_ffn_end = bs.ffn_r1;
        }
    } else {
        int prev_o_done_lo = H;
        int prev_ffn_r0 = H;
        for (int bi = 0; bi < B; ++bi) {
            int const pb = B - 1 - bi;
            auto& bs = plan.bands[bi];
            bs = pband[pb];
            bs.far_off = static_cast<int>(plan.far_descs.size());
            bs.far_cnt = static_cast<int>(band_descs[pb].size());
            plan.far_descs.insert(plan.far_descs.end(), band_descs[pb].begin(), band_descs[pb].end());

            int min_ry = H, max_ry = -1;
            for (int oy : band_far_oys[pb]) {
                for (int dy = 0; dy < 32; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, fsh, pb_far);
                    if (ry < min_ry) min_ry = ry;
                    if (ry > max_ry) max_ry = ry;
                }
            }
            for (int wy = bs.wy0; wy < bs.wy1; ++wy) {
                int const oy = wy * 8 - nsh;
                for (int dy = 0; dy < 8; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, nsh, pb_near);
                    if (ry < min_ry) min_ry = ry;
                    if (ry > max_ry) max_ry = ry;
                }
            }
            if (min_ry > max_ry) { min_ry = bs.r0; max_ry = bs.r1 - 1; }
            bs.p0 = min_ry;
            bs.p1 = max_ry + 1;
            max_qkvg = std::max(max_qkvg, static_cast<size_t>(bs.p1 - bs.p0) * row_qkvg);

            int later_near_max_end = 0;
            for (int pb2 = 0; pb2 < pb; ++pb2) {
                if (pband[pb2].wy1 > pband[pb2].wy0) {
                    int const y_end = std::min(H, (pband[pb2].wy1 - 1) * 8 - nsh + 8);
                    if (y_end > later_near_max_end) later_near_max_end = y_end;
                }
            }
            int const o_done_lo = (bi + 1 == B) ? 0 : std::max(bs.r0, later_near_max_end);

            bs.ffn_r1 = prev_ffn_r0;
            bs.ffn_r0 = (bi + 1 == B) ? 0 : std::min(bs.ffn_r1, o_done_lo + 1);
            if (bs.ffn_r1 > bs.ffn_r0) {
                bs.proj_r0 = std::max(0, bs.ffn_r0 - 1);
                bs.proj_r1 = std::min(H, bs.ffn_r1 + 1);
                size_t const fr = static_cast<size_t>(bs.proj_r1 - bs.proj_r0);
                size_t const hb = align256(fr * static_cast<size_t>(W) * 256u * sizeof(__half));
                size_t const sb = align256(fr * static_cast<size_t>(W) * 128u * sizeof(__half));
                max_ffn = std::max(max_ffn, hb + sb);
            } else {
                bs.proj_r0 = bs.proj_r1 = bs.ffn_r1;
            }

            int const near_hi = (bs.wy1 > bs.wy0) ? std::min(H, (bs.wy1 - 1) * 8 - nsh + 8) : bs.r1;
            int const live_lo = bs.r0;
            int const live_hi = std::max({bs.r1 - 1, near_hi - 1, (bs.ffn_r1 > bs.ffn_r0 ? bs.proj_r1 - 1 : prev_o_done_lo - 1), prev_o_done_lo - 1});
            if (live_hi >= live_lo) max_live_span = std::max(max_live_span, live_hi - live_lo + 1);

            prev_o_done_lo = o_done_lo;
            prev_ffn_r0 = bs.ffn_r0;
        }
    }

    if (B == 1) {
        plan.ring_H = 0;
        plan.o_ring_mask = -1;
        plan.ws_o = align256(static_cast<size_t>(H) * static_cast<size_t>(W) * 128u * sizeof(__half));
    } else {
        int const rh = next_pow2(max_live_span + 4);
        if (rh >= H) {
            plan.ring_H = 0;
            plan.o_ring_mask = -1;
            plan.ws_o = align256(static_cast<size_t>(H) * static_cast<size_t>(W) * 128u * sizeof(__half));
        } else {
            plan.ring_H = rh;
            plan.o_ring_mask = rh - 1;
            plan.ws_o = align256(static_cast<size_t>(rh) * static_cast<size_t>(W) * 128u * sizeof(__half));
        }
    }
    plan.ws_shared = align256(std::max(max_qkvg, max_ffn));
    plan.ws_total = plan.ws_shared + plan.ws_o;
}

template <bool DO_SUB>
class TransformerBlockPlugin final : public IPluginV3,
                                  public IPluginV3OneCore,
                                  public IPluginV3OneBuild,
                                  public IPluginV3OneRuntime {
    int32_t n_near_{2}, near_shift_{0}, far_shift_{0}, half_qk_{1}, pack_qk_{1}, v_perm_{1}, hwc8_{1}, rev_{0}, qk_norm_{0}, out_rms_{0}, smooth_q_head_{-1};
    PluginField f_[11];
    PluginFieldCollection fc_{11, f_};

    int l2_bytes_{64 * 1024 * 1024};
    int sm_major_{0};
    cudaStream_t aux_stream_{nullptr};
    cudaEvent_t ev_start_{nullptr};
    cudaEvent_t ev_done_{nullptr};
    int4* d_desc_{nullptr};
    int d_desc_cap_{0};
    int last_H_{0}, last_W_{0};
    BlockPlan plan_;
    bool use_near4plus_{false}; // shape-specific; recomputed by onShapeChange, never serialized

    void init_f() noexcept {
        f_[0]  = {"n_near",        &n_near_,        PluginFieldType::kINT32, 1};
        f_[1]  = {"near_shift",    &near_shift_,    PluginFieldType::kINT32, 1};
        f_[2]  = {"far_shift",     &far_shift_,     PluginFieldType::kINT32, 1};
        f_[3]  = {"half_qk",       &half_qk_,       PluginFieldType::kINT32, 1};
        f_[4]  = {"pack_qk",       &pack_qk_,       PluginFieldType::kINT32, 1};
        f_[5]  = {"v_perm",        &v_perm_,        PluginFieldType::kINT32, 1};
        f_[6]  = {"hwc8",          &hwc8_,          PluginFieldType::kINT32, 1};
        f_[7]  = {"rev",           &rev_,           PluginFieldType::kINT32, 1};
        f_[8]  = {"qk_norm",       &qk_norm_,       PluginFieldType::kINT32, 1};
        f_[9]  = {"out_rms",       &out_rms_,       PluginFieldType::kINT32, 1};
        f_[10] = {"smooth_q_head", &smooth_q_head_, PluginFieldType::kINT32, 1};
    }

    int off_ffn() const noexcept { return (n_near_ < 4) ? 9 : 7; }
    int off_sq() const noexcept { return off_ffn() + 12 + (DO_SUB ? 1 : 0); }
    int nb_in() const noexcept { return off_sq() + (smooth_q_head_ >= 0 ? 2 : 0); }
    int nb_out() const noexcept { return (!DO_SUB && out_rms_) ? 2 : 1; }

public:
    TransformerBlockPlugin(int32_t nn = 2, int32_t ns = 0, int32_t fs = 0,
                        int32_t hq = 1, int32_t pq = 1, int32_t vp = 1, int32_t h8 = 1, int32_t rv = 0, int32_t qn = 0, int32_t orms = 0, int32_t sqh = -1)
        : n_near_(nn), near_shift_(ns), far_shift_(fs), half_qk_(hq), pack_qk_(pq), v_perm_(vp), hwc8_(h8), rev_(rv), qk_norm_(qn), out_rms_(DO_SUB ? 0 : orms), smooth_q_head_(sqh) {
        init_f();
    }
    ~TransformerBlockPlugin() override {
        if (d_desc_) cudaFree(d_desc_);
        if (ev_done_) cudaEventDestroy(ev_done_);
        if (ev_start_) cudaEventDestroy(ev_start_);
        if (aux_stream_) cudaStreamDestroy(aux_stream_);
    }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override {
        return new (std::nothrow) TransformerBlockPlugin<DO_SUB>(
            n_near_, near_shift_, far_shift_, half_qk_, pack_qk_, v_perm_, hwc8_, rev_, qk_norm_, out_rms_, smooth_q_head_);
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override {
        return DO_SUB ? "FR_TransformerBlockSub" : "FR_TransformerBlockAdd";
    }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return nb_out(); }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != nb_out() || ni != nb_in()) return 1;
        out[0] = DataType::kHALF;
        if (no == 2) out[1] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != nb_in() || no != nb_out() || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        if (no == 2) out[1] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        int const req_ni = nb_in();
        int const req_no = nb_out();
        if (!io || ni != req_ni || no != req_no || p < 0 || p >= req_ni + req_no) return false;
        int const of = off_ffn();
        bool const is_act = (p == 0) || (DO_SUB && p == of + 12) || (p >= req_ni);
        if (is_act ? !fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        bool const is_fp32 = (p >= of + 6 && p <= of + 9);
        return io[p].desc.type == (is_fp32 ? DataType::kFLOAT : DataType::kHALF);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != nb_in() || no != nb_out()) return 1;
        if (smooth_q_head_ >= 0 && (far_shift_ != 0 || smooth_q_head_ < n_near_ || smooth_q_head_ >= 4)) return 1;
        int const cd = hwc8_ ? 1 : 3;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[cd] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int const minH = static_cast<int>(in[0].min.d[hd] > 0 ? in[0].min.d[hd] : in[0].desc.dims.d[hd]);
        int const minW = static_cast<int>(in[0].min.d[wd] > 0 ? in[0].min.d[wd] : in[0].desc.dims.d[wd]);
        int const maxH = static_cast<int>(in[0].max.d[hd] > 0 ? in[0].max.d[hd] : in[0].desc.dims.d[hd]);
        int const maxW = static_cast<int>(in[0].max.d[wd] > 0 ? in[0].max.d[wd] : in[0].desc.dims.d[wd]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const ws_qbar = (smooth_q_head_ >= 0)
            ? align256(static_cast<size_t>((maxH + 31) >> 5) * static_cast<size_t>((maxW + 31) >> 5) * 24u * sizeof(float))
            : 0u;
        if (minH > 0 && minW > 0 && minH == maxH && minW == maxW) {
            int const l2 = query_l2_bytes();
            BlockPlan p_fixed;
            build_plan(p_fixed, maxH, maxW, n_near_, near_shift_, far_shift_, l2, rev_ != 0);
            return p_fixed.ws_total + ws_qbar;
        }
        // Dynamic engine: band counts, halo spans, and output-ring heights can increase at smaller
        // runtime (H, W) <= (maxH, maxW) (e.g. 1920x1056 vs 1920x1088 on 32 MiB L2). Return a
        // provable upper bound across every valid shape in the optimization profile.
        size_t const max_tokens = static_cast<size_t>(maxH) * static_cast<size_t>(maxW);
        size_t const full_qkvg  = align256(max_tokens * 448u * sizeof(__half));
        size_t const full_ffn   = align256(max_tokens * 256u * sizeof(__half)) + align256(max_tokens * 128u * sizeof(__half));
        size_t const full_o     = align256(max_tokens * 128u * sizeof(__half));
        return std::max(full_qkvg, full_ffn) + full_o + ws_qbar;
    }
    int32_t onShapeChange(PluginTensorDesc const* inDesc, int32_t nbIn,
                          PluginTensorDesc const*, int32_t) noexcept override {
        l2_bytes_ = query_l2_bytes();
        { int dev = 0, maj = 0; if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) sm_major_ = maj; }
        if (fr_norm_gemm_host::init_norm_gemm_attn() != 0) return 1;
        if (entry_fused_ffn::init_fused_ffn() != 0) return 1;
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
        if (inDesc && nbIn > 0) {
            int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
            int const H = static_cast<int>(inDesc[0].dims.d[hd]);
            int const W = static_cast<int>(inDesc[0].dims.d[wd]);
            if (H > 0 && W > 0 && (H != last_H_ || W != last_W_ || (n_near_ < 4 && !d_desc_))) {
                build_plan(plan_, H, W, n_near_, near_shift_, far_shift_, l2_bytes_, rev_ != 0);
                int const nt = static_cast<int>(plan_.far_descs.size());
                if (n_near_ < 4 && nt > 0) {
                    if (nt > d_desc_cap_) {
                        if (d_desc_) { cudaFree(d_desc_); d_desc_ = nullptr; d_desc_cap_ = 0; }
                        if (cudaMalloc(&d_desc_, static_cast<size_t>(nt) * sizeof(int4)) != cudaSuccess) return 1;
                        d_desc_cap_ = nt;
                    }
                    if (cudaMemcpyAsync(d_desc_, plan_.far_descs.data(), static_cast<size_t>(nt) * sizeof(int4),
                                        cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
                        cudaStreamSynchronize(aux_stream_) != cudaSuccess) {
                        return 1;
                    }
                }
                last_H_ = H;
                last_W_ = W;
            }
        }
        use_near4plus_ = false;
        if (!DO_SUB && sm_major_ == 12 && n_near_ == 4 && !near_shift_ && !far_shift_ &&
            !half_qk_ && pack_qk_ == 1 && v_perm_ == 1 && !hwc8_ && !rev_ &&
            !qk_norm_ && !out_rms_ && smooth_q_head_ == -1 &&
            plan_.bands.size() == 1 && plan_.o_ring_mask < 0 &&
            fr_near4plus::matches(inDesc, nbIn)) {
            auto const& b = plan_.bands.front();
            int dev = -1, minor = -1;
            if (cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
                return 1;
            if (minor == 0 && entry_fused_ffn::g_use_sumlng && entry_fused_ffn::g_use_sumlng_16x8 &&
                b.p0 == 0 && b.p1 == 288 && b.wy0 == 0 && b.wy1 == 36 &&
                b.far_cnt == 0 && b.ffn_r0 == 0 && b.ffn_r1 == 288 &&
                b.proj_r0 == 0 && b.proj_r1 == 288) {
                if (plan_.ws_shared < 3 * fr_near4plus::ActBytes ||
                    plan_.ws_o < fr_near4plus::ActBytes) return 1;
                if (cudaFuncSetAttribute(fr_near4plus::near4plus_kernel,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(sizeof(fr_near4plus::Tile))) != cudaSuccess) return 1;
                use_near4plus_ = true;
            }
        }
        return 0;
    }

    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace || plan_.bands.empty()) return 1;
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int const H = static_cast<int>(inDesc[0].dims.d[hd]);
        int const W = static_cast<int>(inDesc[0].dims.d[wd]);
        if (H != last_H_ || W != last_W_) return 1;

        auto* X      = static_cast<__half const*>(in[0]);
        auto* ng_lw  = static_cast<__half const*>(in[1]);
        auto* ng_lb  = static_cast<__half const*>(in[2]);
        auto* ng_W   = static_cast<__half const*>(in[3]);
        auto* ng_B   = static_cast<__half const*>(in[4]);
        auto* pq_n   = static_cast<__half const*>(in[5]);
        auto* pk_n   = static_cast<__half const*>(in[6]);
        auto* pq_f   = (n_near_ < 4) ? static_cast<__half const*>(in[7]) : nullptr;
        auto* pk_f   = (n_near_ < 4) ? static_cast<__half const*>(in[8]) : nullptr;

        int const of = off_ffn();
        auto* p_W1   = static_cast<__half const*>(in[of + 0]);
        auto* p_B1   = static_cast<__half const*>(in[of + 1]);
        auto* ln1_w  = static_cast<__half const*>(in[of + 2]);
        auto* ln1_b  = static_cast<__half const*>(in[of + 3]);
        auto* fc1_W  = static_cast<__half const*>(in[of + 4]);
        auto* fc1_B  = static_cast<__half const*>(in[of + 5]);
        auto* ln2_w  = static_cast<float  const*>(in[of + 6]);
        auto* ln2_b  = static_cast<float  const*>(in[of + 7]);
        auto* dw_w   = static_cast<float  const*>(in[of + 8]);
        auto* dw_b   = static_cast<float  const*>(in[of + 9]);
        auto* fc2_W  = static_cast<__half const*>(in[of + 10]);
        auto* fc2_B  = static_cast<__half const*>(in[of + 11]);
        auto* sub_in = DO_SUB ? static_cast<__half const*>(in[of + 12]) : nullptr;
        int const osq = off_sq();
        auto* sq_w   = (smooth_q_head_ >= 0) ? static_cast<__half const*>(in[osq + 0]) : nullptr;
        auto* sq_b   = (smooth_q_head_ >= 0) ? static_cast<__half const*>(in[osq + 1]) : nullptr;
        auto* Y_out  = static_cast<__half*>(out[0]);
        auto* Y_rms  = (!DO_SUB && out_rms_) ? static_cast<__half*>(out[1]) : nullptr;

        auto* ws_raw = static_cast<char*>(workspace);
        auto* ws_shared = reinterpret_cast<__half*>(ws_raw);
        auto* ws_o      = reinterpret_cast<__half*>(ws_raw + plan_.ws_shared);
        auto* ws_qbar   = (smooth_q_head_ >= 0) ? reinterpret_cast<float*>(ws_raw + plan_.ws_total) : nullptr;

        // Exactly one full-frame band, no far heads, no RMS or subtraction.
        // Retain the original workspace offsets so the spatial consumer and
        // capture probes see exactly the same packed inputs as in fast17.
        if (use_near4plus_) {
            constexpr size_t bytes = fr_near4plus::ActBytes;
            auto* gln = ws_shared;
            auto* stats = reinterpret_cast<float2*>(ws_raw + bytes);
            auto* sum = reinterpret_cast<__half*>(ws_raw + 2 * bytes);
            fr_near4plus::near4plus_kernel<<<fr_near4plus::Blocks, 512,
                    sizeof(fr_near4plus::Tile), stream>>>(
                X, ng_lw, ng_lb, ng_W, ng_B, pq_n, pk_n,
                p_W1, p_B1, ln1_w, ln1_b, fc1_W + 128 * 128, fc1_B + 128,
                ln2_w, ln2_b, gln, sum, stats
#ifdef SIX_NEAR4PLUS_DUMP
                , ws_o
#endif
            );
            if (cudaGetLastError() != cudaSuccess) return 1;
            entry_fused_ffn::super_spatial_ffn_regsum_16x8_kernel_prefetch<false>
                <<<dim3(9, 18), 512, 99840, stream>>>(
                    gln, sum, stats, ln1_w, ln1_b, fc1_W, fc1_B,
                    dw_w, dw_b, fc2_W, fc2_B, nullptr, Y_out, H, W);
            return cudaGetLastError() == cudaSuccess ? 0 : 1;
        }

        int const nf = 4 - n_near_;
        int const nsh = near_shift_ ? 4 : 0;
        int const fsh_flag = far_shift_ ? 1 : 0;
        int const nw_near = (W + nsh + 7) >> 3;
        int const B = static_cast<int>(plan_.bands.size());

        for (int bi = 0; bi < B; ++bi) {
            auto const& bs = plan_.bands[bi];
            int const E = bs.p1 - bs.p0;
            int const M_band = E * W;
            int const eff_pack = (pack_qk_ && ((M_band & 7) == 0)) ? 1 : 0;

            bool const use_ng_near = (B == 1) && (plan_.o_ring_mask < 0) && (l2_bytes_ < 16 * 1024 * 1024) && (sm_major_ >= 8) &&
                                     (n_near_ == 1 || n_near_ == 2 || n_near_ == 4) && eff_pack && v_perm_ && half_qk_ && !qk_norm_ && (smooth_q_head_ < 0);
            if (use_ng_near) {
                if (fr_norm_gemm_host::launch_norm_gemm_near_any(
                        n_near_, nsh, X, ng_lw, ng_lb, ng_W, ng_B, pq_n, pk_n, ws_shared, ws_o, H, W, stream) != 0) {
                    return 1;
                }
                if (nf > 0 && bs.far_cnt > 0) {
                    entry_attn_far_host::launch_w32_band(
                        nf, fsh_flag, half_qk_, eff_pack, v_perm_,
                        ws_shared, pq_f, pk_f, d_desc_ + bs.far_off, bs.far_cnt, ws_o,
                        H, W, 0, M_band, -1, stream);
                }
            } else {
            __half const* X_band = X + static_cast<size_t>(bs.p0) * W * 128u;
            if (fr_norm_gemm_host::launch_norm_gemm_attn(
                    X_band,
                    ng_lw, ng_lb, ng_W, ng_B, ws_shared, M_band, eff_pack, stream, qk_norm_) != 0) {
                return 1;
            }

            int const nwin_band = (bs.wy1 - bs.wy0) * nw_near;
            if (nf > 0) {
                bool const do_far = (bs.far_cnt > 0);
                bool const do_near = (nwin_band > 0);
                if (do_far && do_near) {
                    if (cudaEventRecord(ev_start_, stream) != cudaSuccess) return 1;
                    if (cudaStreamWaitEvent(aux_stream_, ev_start_, 0) != cudaSuccess) return 1;
                    if (smooth_q_head_ >= 0) {
                        if (entry_smooth_query::launch_smooth_q_w32_band(
                                ws_shared, X_band, ng_lw, ng_lb, sq_w, sq_b, ws_qbar,
                                H, W, bs.p0, bs.r0, bs.r1, eff_pack, smooth_q_head_, aux_stream_) != 0) {
                            return 1;
                        }
                    }
                    entry_attn_far_host::launch_w32_band(
                        nf, fsh_flag, half_qk_, eff_pack, v_perm_,
                        ws_shared, pq_f, pk_f, d_desc_ + bs.far_off, bs.far_cnt, ws_o,
                        H, W, bs.p0, M_band, plan_.o_ring_mask, aux_stream_);
                    if (half_qk_) {
                        fr_attn_near_host::launch_near_band(
                            n_near_, nsh, eff_pack, v_perm_,
                            ws_shared, pq_n, pk_n, ws_o, H, W,
                            bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
                    } else {
                        entry_bifocal_attn::launch_near_fp32qk_band(
                            n_near_, nsh, eff_pack, v_perm_,
                            ws_shared, pq_n, pk_n, ws_o, H, W,
                            bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
                    }
                    if (cudaEventRecord(ev_done_, aux_stream_) != cudaSuccess) return 1;
                    if (cudaStreamWaitEvent(stream, ev_done_, 0) != cudaSuccess) return 1;
                } else if (do_far) {
                    if (smooth_q_head_ >= 0) {
                        if (entry_smooth_query::launch_smooth_q_w32_band(
                                ws_shared, X_band, ng_lw, ng_lb, sq_w, sq_b, ws_qbar,
                                H, W, bs.p0, bs.r0, bs.r1, eff_pack, smooth_q_head_, stream) != 0) {
                            return 1;
                        }
                    }
                    entry_attn_far_host::launch_w32_band(
                        nf, fsh_flag, half_qk_, eff_pack, v_perm_,
                        ws_shared, pq_f, pk_f, d_desc_ + bs.far_off, bs.far_cnt, ws_o,
                        H, W, bs.p0, M_band, plan_.o_ring_mask, stream);
                } else if (do_near) {
                    if (half_qk_) {
                        fr_attn_near_host::launch_near_band(
                            n_near_, nsh, eff_pack, v_perm_,
                            ws_shared, pq_n, pk_n, ws_o, H, W,
                            bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
                    } else {
                        entry_bifocal_attn::launch_near_fp32qk_band(
                            n_near_, nsh, eff_pack, v_perm_,
                            ws_shared, pq_n, pk_n, ws_o, H, W,
                            bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
                    }
                }
            } else if (nwin_band > 0) {
                entry_bifocal_attn::launch_near4_band(
                    nsh, half_qk_, eff_pack, v_perm_,
                    ws_shared, pq_n, pk_n, ws_o, H, W,
                    bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
            }
            }

            if (bs.ffn_r1 > bs.ffn_r0) {
                bool const can_fuse_rms = (Y_rms != nullptr) && (B == 1) && (plan_.o_ring_mask < 0)
                                       && (bs.ffn_r0 == 0) && (bs.ffn_r1 == H) && (bs.proj_r0 == 0) && (bs.proj_r1 == H);
                if (entry_fused_ffn::launch_fused_ffn_band(
                        DO_SUB, ws_o, plan_.o_ring_mask, X, sub_in,
                        p_W1, p_B1, ln1_w, ln1_b, fc1_W, fc1_B,
                        ln2_w, ln2_b, dw_w, dw_b, fc2_W, fc2_B,
                        Y_out, ws_shared, H, W,
                        bs.ffn_r0, bs.ffn_r1, bs.proj_r0, bs.proj_r1, stream,
                        can_fuse_rms ? Y_rms : nullptr) != 0) {
                    return 1;
                }
            }
        }
        if (Y_rms != nullptr && !(B == 1 && plan_.o_ring_mask < 0)) {
            return fr_rms_condition::launch_rms_cond_fp16(Y_out, Y_rms, H * W, stream);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

template <bool DO_SUB>
class TransformerBlockCreator final : public IPluginCreatorV3One {
    PluginField f_[11];
    PluginFieldCollection fc_{11, f_};
public:
    TransformerBlockCreator() {
        f_[0]  = {"n_near",        nullptr, PluginFieldType::kINT32, 1};
        f_[1]  = {"near_shift",    nullptr, PluginFieldType::kINT32, 1};
        f_[2]  = {"far_shift",     nullptr, PluginFieldType::kINT32, 1};
        f_[3]  = {"half_qk",       nullptr, PluginFieldType::kINT32, 1};
        f_[4]  = {"pack_qk",       nullptr, PluginFieldType::kINT32, 1};
        f_[5]  = {"v_perm",        nullptr, PluginFieldType::kINT32, 1};
        f_[6]  = {"hwc8",          nullptr, PluginFieldType::kINT32, 1};
        f_[7]  = {"rev",           nullptr, PluginFieldType::kINT32, 1};
        f_[8]  = {"qk_norm",       nullptr, PluginFieldType::kINT32, 1};
        f_[9]  = {"out_rms",       nullptr, PluginFieldType::kINT32, 1};
        f_[10] = {"smooth_q_head", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override {
        return DO_SUB ? "FR_TransformerBlockSub" : "FR_TransformerBlockAdd";
    }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t nn = 2, ns = 0, fs = 0, hq = 1, pq = 1, vp = 1, h8 = 1, rv = 0, qn = 0, orms = 0, sqh = -1;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t const v = *static_cast<int32_t const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "n_near")) nn = v;
                else if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
                else if (!std::strcmp(fc->fields[i].name, "far_shift")) fs = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) hq = v;
                else if (!std::strcmp(fc->fields[i].name, "pack_qk")) pq = v;
                else if (!std::strcmp(fc->fields[i].name, "v_perm")) vp = v;
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) h8 = v;
                else if (!std::strcmp(fc->fields[i].name, "rev")) rv = v;
                else if (!std::strcmp(fc->fields[i].name, "qk_norm")) qn = v;
                else if (!std::strcmp(fc->fields[i].name, "out_rms")) orms = v;
                else if (!std::strcmp(fc->fields[i].name, "smooth_q_head")) sqh = v;
            }
        }
        return new (std::nothrow) TransformerBlockPlugin<DO_SUB>(nn, ns, fs, hq, pq, vp, h8, rv, qn, orms, sqh);
    }
};

static TransformerBlockCreator<false> g_sb_add;
static TransformerBlockCreator<true>  g_sb_sub;

}  // namespace entry_transformer_block

nvinfer1::IPluginCreatorInterface* const* entry_get_creators_transformer_block(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const list[] = {
        &entry_transformer_block::g_sb_add,
        &entry_transformer_block::g_sb_sub,
    };
    nb = 2;
    return list;
}
