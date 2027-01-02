#include "any_common.cuh"
#include <algorithm>

namespace fr_any_v3 {

// =========================================================================================
// K1: Fused LN + QKVG (128 -> 448) — 48 KiB SMEM (2 CTAs/SM), PTX MMA + ldmatrix + cp.async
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
    extern __shared__ __align__(16) __half smem[];
    __half (*sm_x)[128]    = reinterpret_cast<__half (*)[128]>(smem);                 // 32,768 B
    __half (*sm_w)[64][64] = reinterpret_cast<__half (*)[64][64]>(smem + 128 * 128);  // 16,384 B

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const g = lane >> 2, t4 = lane & 3;
    int const m0 = blockIdx.x * 128;

    auto load_w = [&](int nb, int ks, int st) FR_ANY_LAMBDA_INLINE {
        int const k_base = ks * 64, col0 = nb * 64;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 3, c8 = u & 7;
            cp_async_16(&sm_w[st][r][swz64(r, c8) * 8],
                        W_qkvg + static_cast<size_t>(k_base + r) * 448u + col0 + c8 * 8);
        }
        cp_async_commit();
    };

    // Prefetch first weight tile (nb=0, ks=0) overlapped with LayerNorm
    load_w(0, 0, 0);

    {
        int const sub = lane >> 4, j = lane & 15, c0 = j * 8;
        float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(ln_w + c0));
        float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(ln_w + c0 + 4));
        float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(ln_b + c0));
        float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(ln_b + c0 + 4));

        #pragma unroll
        for (int r_it = 0; r_it < 8; ++r_it) {
            int const r = warp * 16 + r_it * 2 + sub;
            int const lr = m0 + r;
            float v[8];
            if (lr < M_band) {
                uint4 const u = __ldg(reinterpret_cast<uint4 const*>(
                    X_full + static_cast<size_t>(p0_tok + lr) * 128u + c0));
                float2 const f0 = u32_to_f2<ActT>(u.x);
                float2 const f1 = u32_to_f2<ActT>(u.y);
                float2 const f2 = u32_to_f2<ActT>(u.z);
                float2 const f3 = u32_to_f2<ActT>(u.w);
                v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
                v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = 0.f;
            }
            float sum = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.f / 128.f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] -= mean;
            float sq = ((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]))
                     + ((v[4] * v[4] + v[5] * v[5]) + (v[6] * v[6] + v[7] * v[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
            __half2 const h0 = __floats2half2_rn(fmaf(v[0] * inv, lw0.x, lb0.x), fmaf(v[1] * inv, lw0.y, lb0.y));
            __half2 const h1 = __floats2half2_rn(fmaf(v[2] * inv, lw0.z, lb0.z), fmaf(v[3] * inv, lw0.w, lb0.w));
            __half2 const h2 = __floats2half2_rn(fmaf(v[4] * inv, lw1.x, lb1.x), fmaf(v[5] * inv, lw1.y, lb1.y));
            __half2 const h3 = __floats2half2_rn(fmaf(v[6] * inv, lw1.z, lb1.z), fmaf(v[7] * inv, lw1.w, lb1.w));
            *reinterpret_cast<uint4*>(&sm_x[r][swz128(r, j) * 8]) = make_uint4(
                *reinterpret_cast<unsigned const*>(&h0), *reinterpret_cast<unsigned const*>(&h1),
                *reinterpret_cast<unsigned const*>(&h2), *reinterpret_cast<unsigned const*>(&h3));
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int nb = 0; nb < 7; ++nb) {
        load_w(nb, 1, 1);

        unsigned acc0[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
        unsigned acc1[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const ar = (wm * 2 + mi) * 16 + (lane & 15);
                int const ac8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm_x[ar][swz128(ar, ac8) * 8]);
            }
            int const vr = kh * 16 + (lane & 15);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const vc8 = swz64(vr, wn * 4 + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm_w[0][vr][vc8 * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f16(acc0[mi][nj2 * 2 + 0], acc1[mi][nj2 * 2 + 0], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, acc0[mi][nj2 * 2 + 0], acc1[mi][nj2 * 2 + 0]);
                    mma_m16n8k16_f16(acc0[mi][nj2 * 2 + 1], acc1[mi][nj2 * 2 + 1], a0[mi], a1[mi], a2[mi], a3[mi], b2, b3, acc0[mi][nj2 * 2 + 1], acc1[mi][nj2 * 2 + 1]);
                }
            }
        }
        cp_async_wait<0>();
        __syncthreads();

        if (nb + 1 < 7) load_w(nb + 1, 0, 0);

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const ar = (wm * 2 + mi) * 16 + (lane & 15);
                int const ac8 = 8 + kh * 2 + (lane >> 4);
                ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm_x[ar][swz128(ar, ac8) * 8]);
            }
            int const vr = kh * 16 + (lane & 15);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const vc8 = swz64(vr, wn * 4 + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm_w[1][vr][vc8 * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f16(acc0[mi][nj2 * 2 + 0], acc1[mi][nj2 * 2 + 0], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, acc0[mi][nj2 * 2 + 0], acc1[mi][nj2 * 2 + 0]);
                    mma_m16n8k16_f16(acc0[mi][nj2 * 2 + 1], acc1[mi][nj2 * 2 + 1], a0[mi], a1[mi], a2[mi], a3[mi], b2, b3, acc0[mi][nj2 * 2 + 1], acc1[mi][nj2 * 2 + 1]);
                }
            }
        }

        int const col = nb * 64 + wn * 32 + t4 * 8;
        float4 const b0 = __ldg(reinterpret_cast<float4 const*>(B_qkvg + col));
        float4 const b1 = __ldg(reinterpret_cast<float4 const*>(B_qkvg + col + 4));

        auto add_bias_store = [&](int row, uint4 q) FR_ANY_LAMBDA_INLINE {
            if (m0 + row < M_band) {
                float2 const f0 = __half22float2(h2bits(q.x));
                float2 const f1 = __half22float2(h2bits(q.y));
                float2 const f2 = __half22float2(h2bits(q.z));
                float2 const f3 = __half22float2(h2bits(q.w));
                __half2 const o0 = __floats2half2_rn(f0.x + b0.x, f0.y + b0.y);
                __half2 const o1 = __floats2half2_rn(f1.x + b0.z, f1.y + b0.w);
                __half2 const o2 = __floats2half2_rn(f2.x + b1.x, f2.y + b1.y);
                __half2 const o3 = __floats2half2_rn(f3.x + b1.z, f3.y + b1.w);
                *reinterpret_cast<uint4*>(QKVG_band + static_cast<size_t>(m0 + row) * 448u + col) = make_uint4(
                    *reinterpret_cast<unsigned const*>(&o0), *reinterpret_cast<unsigned const*>(&o1),
                    *reinterpret_cast<unsigned const*>(&o2), *reinterpret_cast<unsigned const*>(&o3));
            }
        };

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const r0 = (wm * 2 + mi) * 16 + g;
            add_bias_store(r0,     quad_transpose_4x4(acc0[mi][0], acc0[mi][1], acc0[mi][2], acc0[mi][3], t4));
            add_bias_store(r0 + 8, quad_transpose_4x4(acc1[mi][0], acc1[mi][1], acc1[mi][2], acc1[mi][3], t4));
        }

        if (nb + 1 < 7) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

// =========================================================================================
// K2a: Near 8x8 Attention + Gate (with BOTH HALF_QK=true fast path and HALF_QK=false FP32!)
// =========================================================================================

template <int NNEAR, int SHIFT, bool PAIR, bool HALF_QK>
__global__ __launch_bounds__(256, HALF_QK ? 4 : 2)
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

    auto phys = [&](int r) FR_ANY_LAMBDA_INLINE { return sm_py[lhead][r >> 3] + sm_px[lhead][r & 7]; };

    {
        int const c = lt & 3;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int const r = (lt >> 2) + p * 32, mp = phys(r), sc = 8 * swz32_v2(r, c);
            auto ksrc = (c == 3)
                ? (pk + (gh * 64 + r) * 8)
                : (qkvg + static_cast<size_t>(mp) * 448u + 96 + gh * 24 + c * 8);
            cp_async_16(&sm_k[lhead][r][sc], ksrc);
            cp_async_16(&sm_v[lhead][r][sc], qkvg + static_cast<size_t>(mp) * 448u + 192 + gh * 32 + c * 8);
        }
        cp_async_commit();
    }

    int const m_base = qtile * 16;
    unsigned q_reg[2][4];
    int const rr = m_base + (lane >> 2);
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int const p = rr + 8 * r, mp = phys(p);
        __half const* q = qkvg + static_cast<size_t>(mp) * 448u + gh * 24 + (lane & 3) * 2;
        q_reg[0][r]     = __ldg(reinterpret_cast<unsigned const*>(q));
        q_reg[0][2 + r] = __ldg(reinterpret_cast<unsigned const*>(q + 8));
        q_reg[1][r]     = __ldg(reinterpret_cast<unsigned const*>(q + 16));
        q_reg[1][2 + r] = __ldg(reinterpret_cast<unsigned const*>(pq + (gh * 64 + p) * 8 + (lane & 3) * 2));
    }
    if constexpr (HALF_QK) {
        __half2 sc = __float2half2_rn(LOG2E_INV_SQRT24);
        unsigned sc_u = *reinterpret_cast<unsigned const*>(&sc);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh)
            #pragma unroll
            for (int r = 0; r < 4; ++r) q_reg[kh][r] = mul_f16x2(q_reg[kh][r], sc_u);
    }
    cp_async_wait<0>();
    __syncthreads();

    int const t4 = lane & 3;
    uint4 u0, u1;

    if constexpr (HALF_QK) {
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
            pv0[vj] = *reinterpret_cast<unsigned const*>(&hu);
            pv1[vj] = *reinterpret_cast<unsigned const*>(&hv);
        }
        u0 = quad_transpose_4x4(pv0[0], pv0[1], pv0[2], pv0[3], t4);
        u1 = quad_transpose_4x4(pv1[0], pv1[1], pv1[2], pv1[3], t4);
    } else {
        // Overflow-proof FP32 QK + FP32 PV path (used whenever near_qk_bound >= 16000 or Bv guard triggers)
        float sr0[16], sr1[16];
        float m0 = -1e30f, m1 = -1e30f;
        #pragma unroll
        for (int nj2 = 0; nj2 < 4; ++nj2) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned k0, k1, k2, k3;
                int const kc8 = swz32_v2(kr, kh * 2 + ((lane >> 3) & 1));
                ldmatrix_x4(k0, k1, k2, k3, &sm_k[lhead][kr][kc8 * 8]);
                mma_m16n8k16_f32(a0, a1, a2, a3, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k1, a0, a1, a2, a3);
                mma_m16n8k16_f32(b0, b1, b2, b3, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k2, k3, b0, b1, b2, b3);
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

        float acc[4][4] = {};
        float denom0 = 0.f, denom1 = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            float const p00 = exp2f(sr0[kk * 4 + 0] - m0), p01 = exp2f(sr0[kk * 4 + 1] - m0);
            float const p02 = exp2f(sr0[kk * 4 + 2] - m0), p03 = exp2f(sr0[kk * 4 + 3] - m0);
            float const p10 = exp2f(sr1[kk * 4 + 0] - m1), p11 = exp2f(sr1[kk * 4 + 1] - m1);
            float const p12 = exp2f(sr1[kk * 4 + 2] - m1), p13 = exp2f(sr1[kk * 4 + 3] - m1);
            denom0 += (p00 + p01) + (p02 + p03);
            denom1 += (p10 + p11) + (p12 + p13);
            __half2 const h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
            __half2 const h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
            unsigned const a0 = *reinterpret_cast<unsigned const*>(&h0), a1 = *reinterpret_cast<unsigned const*>(&h1);
            unsigned const a2 = *reinterpret_cast<unsigned const*>(&h2), a3 = *reinterpret_cast<unsigned const*>(&h3);
            int const vr = kk * 16 + (lane & 15);
            #pragma unroll
            for (int vj2 = 0; vj2 < 2; ++vj2) {
                unsigned v0, v1, v2, v3;
                int const vc8 = swz32_v2(vr, vj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(v0, v1, v2, v3, &sm_v[lhead][vr][vc8 * 8]);
                mma_m16n8k16_f32(acc[vj2*2+0][0], acc[vj2*2+0][1], acc[vj2*2+0][2], acc[vj2*2+0][3],
                                 a0, a1, a2, a3, v0, v1, acc[vj2*2+0][0], acc[vj2*2+0][1], acc[vj2*2+0][2], acc[vj2*2+0][3]);
                mma_m16n8k16_f32(acc[vj2*2+1][0], acc[vj2*2+1][1], acc[vj2*2+1][2], acc[vj2*2+1][3],
                                 a0, a1, a2, a3, v2, v3, acc[vj2*2+1][0], acc[vj2*2+1][1], acc[vj2*2+1][2], acc[vj2*2+1][3]);
            }
        }
        denom0 += __shfl_xor_sync(0xffffffffu, denom0, 1); denom0 += __shfl_xor_sync(0xffffffffu, denom0, 2);
        denom1 += __shfl_xor_sync(0xffffffffu, denom1, 1); denom1 += __shfl_xor_sync(0xffffffffu, denom1, 2);
        float const i0 = 1.0f / denom0, i1 = 1.0f / denom1;
        unsigned o0[4], o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 const hu = __floats2half2_rn(acc[vj][0] * i0, acc[vj][1] * i0);
            __half2 const hv = __floats2half2_rn(acc[vj][2] * i1, acc[vj][3] * i1);
            o0[vj] = *reinterpret_cast<unsigned const*>(&hu);
            o1[vj] = *reinterpret_cast<unsigned const*>(&hv);
        }
        u0 = quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4);
        u1 = quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4);
    }

    int const r0_loc = m_base + (lane >> 2);
    int const r1_loc = r0_loc + 8;
    auto gate_store = [&](int r_loc, uint4 yq) FR_ANY_LAMBDA_INLINE {
        int const ry = origin_y + (r_loc >> 3), rx = origin_x + (r_loc & 7);
        if (logical < nwin && ry >= 0 && ry < H && rx >= 0 && rx < W) {
            int const mp = (ry - p0) * W + rx;
            uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                qkvg + static_cast<size_t>(mp) * 448u + 320 + gh * 32 + t4 * 8));
            __half2* yh = reinterpret_cast<__half2*>(&yq);
            __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
            }
            int const o_ry = (o_ring_mask >= 0) ? (ry & o_ring_mask) : ry;
            size_t const o_mp = static_cast<size_t>(o_ry) * W + rx;
            *reinterpret_cast<uint4*>(out + o_mp * 128u + gh * 32 + t4 * 8) = yq;
        }
    };
    gate_store(r0_loc, u0);
    gate_store(r1_loc, u1);
}

// =========================================================================================
// K2b: Far 32x32 Attention + Gate (Coalesced 4-lane-per-row K+V staging!)
// =========================================================================================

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
    int const d_cnt = (d.w & 0xff) + 1;
    int const d_vw = (d.w >> 8) & 0xff;
    int const d_first = d.w >> 16;
    bool const full_win = (d.x >= 0 && d.y >= 0 && d.x + 32 <= H && d.y + 32 <= W && d_cnt == 256 && d_vw == 32);
    int const base_mp = (d.x - p0) * W + d.y;

    if (!full_win) {
        if (tid < 32) {
            sm_py[tid] = (fr_mirror_idx_pad(d.x + tid, H, SHIFT, pb) - p0) * W;
            sm_px[tid] = fr_mirror_idx_pad(d.y + tid, W, SHIFT, pr);
        }
        if (tid < BM) {
            int const y0 = d.z >> 16, x0 = d.z & 0xffff;
            int const idx = d_first + (tid < d_cnt ? tid : (d_cnt - 1));
            int const qy = (d_vw == 32) ? (y0 + (idx >> 5)) : (y0 + idx / d_vw);
            int const qx = (d_vw == 32) ? (x0 + (idx & 31)) : (x0 + idx % d_vw);
            sm_qpos[tid] = static_cast<uint16_t>((qy << 5) | qx);
        }
        __syncthreads();
    }

    constexpr int NTHREADS = HALF_QK ? 256 : 512;
    #pragma unroll
    for (int i = tid; i < BM * 4; i += NTHREADS) {
        int const rr = i >> 2, c = i & 3;
        int const pos = full_win ? (d_first + rr) : static_cast<int>(sm_qpos[rr]);
        int const mp = full_win ? (base_mp + (pos >> 5) * W + (pos & 31)) : (sm_py[pos >> 5] + sm_px[pos & 31]);
        uint4 x = (c == 3)
            ? __ldg(reinterpret_cast<uint4 const*>(pq + (fhead * N + pos) * 8))
            : __ldg(reinterpret_cast<uint4 const*>(qkvg + static_cast<size_t>(mp) * 448u + ghead * 24 + c * 8));
        if constexpr (HALF_QK) {
            __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
            unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
            x.x = mul_f16x2(x.x, sc_u); x.y = mul_f16x2(x.y, sc_u);
            x.z = mul_f16x2(x.z, sc_u); x.w = mul_f16x2(x.w, sc_u);
        }
        *reinterpret_cast<uint4*>(&qs[rr][swz32_v2(rr, c) * 8]) = x;
    }

    // Coalesced K+V staging: 4 adjacent lanes share 1 pixel (c=0,1,2 read contiguous 48B K + 64B V!)
    auto stage = [&](int iter_idx, int slot) FR_ANY_LAMBDA_INLINE {
        int const base = iter_idx * BN;
        if constexpr (HALF_QK) {
            int const r = tid >> 2, c = tid & 3, j = base + r;
            int const mp = full_win ? (base_mp + (j >> 5) * W + (j & 31)) : (sm_py[j >> 5] + sm_px[j & 31]);
            int const sc = swz32_v2(r, c) * 8;
            __half const* row = qkvg + static_cast<size_t>(mp) * 448u;
            cp_async_16(&kv[slot][1][r][sc], row + 192 + ghead * 32 + c * 8);
            __half const* ksrc = (c == 3) ? (pk + (fhead * N + j) * 8) : (row + 96 + ghead * 24 + c * 8);
            cp_async_16(&kv[slot][0][r][sc], ksrc);
        } else {
            int const u = tid & 255, r = u >> 2, c = u & 3, j = base + r;
            int const mp = full_win ? (base_mp + (j >> 5) * W + (j & 31)) : (sm_py[j >> 5] + sm_px[j & 31]);
            int const sc = swz32_v2(r, c) * 8;
            if (tid >= 256) {
                cp_async_16(&kv[slot][1][r][sc], qkvg + static_cast<size_t>(mp) * 448u + 192 + ghead * 32 + c * 8);
            } else {
                __half const* ksrc = (c == 3)
                    ? (pk + (fhead * N + j) * 8)
                    : (qkvg + static_cast<size_t>(mp) * 448u + 96 + ghead * 24 + c * 8);
                cp_async_16(&kv[slot][0][r][sc], ksrc);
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
                unsigned q0[2], q1[2], q2[2], q3[2];
                #pragma unroll
                for (int num = 0; num < 2; ++num) {
                    int const qrr = (warp + 8 * num) * 16 + (lane & 15);
                    ldmatrix_x4(q0[num], q1[num], q2[num], q3[num], &qs[qrr][swz32_v2(qrr, kh * 2 + (lane >> 4)) * 8]);
                }
                #pragma unroll
                for (int nj2 = 0; nj2 < NJ / 2; ++nj2) {
                    unsigned k0, k1, k2, k3;
                    int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
                    ldmatrix_x4(k0, k1, k2, k3, &kv[cur_st][0][kr][8 * swz32_v2(kr, kh * 2 + ((lane >> 3) & 1))]);
                    #pragma unroll
                    for (int num = 0; num < 2; ++num) {
                        mma_m16n8k16_f16(sh0[num][nj2*2+0], sh1[num][nj2*2+0], q0[num], q1[num], q2[num], q3[num], k0, k1, sh0[num][nj2*2+0], sh1[num][nj2*2+0]);
                        mma_m16n8k16_f16(sh0[num][nj2*2+1], sh1[num][nj2*2+1], q0[num], q1[num], q2[num], q3[num], k2, k3, sh0[num][nj2*2+1], sh1[num][nj2*2+1]);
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

        auto gate_store = [&](int r_loc, uint4 yq) FR_ANY_LAMBDA_INLINE {
            if (!full_win && r_loc >= d_cnt) return;
            int const pos = full_win ? (d_first + r_loc) : static_cast<int>(sm_qpos[r_loc]);
            int const gy = d.x + (pos >> 5), gx = d.y + (pos & 31);
            int const mp = (gy - p0) * W + gx;
            uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                qkvg + static_cast<size_t>(mp) * 448u + 320 + ghead * 32 + t4 * 8));
            __half2* yh = reinterpret_cast<__half2*>(&yq);
            __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
            }
            int const o_gy = (o_ring_mask >= 0) ? (gy & o_ring_mask) : gy;
            size_t const o_mp = static_cast<size_t>(o_gy) * W + gx;
            *reinterpret_cast<uint4*>(out + o_mp * 128u + ghead * 32 + t4 * 8) = yq;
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
                o0[vj] = *reinterpret_cast<unsigned const*>(&h0);
                o1[vj] = *reinterpret_cast<unsigned const*>(&h1);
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
                unsigned a0 = *reinterpret_cast<unsigned const*>(&h0), a1 = *reinterpret_cast<unsigned const*>(&h1);
                unsigned a2 = *reinterpret_cast<unsigned const*>(&h2), a3 = *reinterpret_cast<unsigned const*>(&h3);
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
        auto gate_store = [&](int r_loc, uint4 yq) FR_ANY_LAMBDA_INLINE {
            if (!full_win && r_loc >= d_cnt) return;
            int const pos = full_win ? (d_first + r_loc) : static_cast<int>(sm_qpos[r_loc]);
            int const gy = d.x + (pos >> 5), gx = d.y + (pos & 31);
            int const mp = (gy - p0) * W + gx;
            uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                qkvg + static_cast<size_t>(mp) * 448u + 320 + ghead * 32 + t4 * 8));
            __half2* yh = reinterpret_cast<__half2*>(&yq);
            __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
            }
            int const o_gy = (o_ring_mask >= 0) ? (gy & o_ring_mask) : gy;
            size_t const o_mp = static_cast<size_t>(o_gy) * W + gx;
            *reinterpret_cast<uint4*>(out + o_mp * 128u + ghead * 32 + t4 * 8) = yq;
        };
        unsigned o0[4], o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 h0 = __floats2half2_rn(acc[vj][0] * inv0, acc[vj][1] * inv0);
            __half2 h1 = __floats2half2_rn(acc[vj][2] * inv1, acc[vj][3] * inv1);
            o0[vj] = *reinterpret_cast<unsigned const*>(&h0);
            o1[vj] = *reinterpret_cast<unsigned const*>(&h1);
        }
        gate_store(r0, quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4));
        gate_store(r1, quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4));
    }
}

// =========================================================================================
// K3: Fused Proj(128->128) + Res + LN2 + FC1(128->256, GELU) + LNg — 32 KiB SMEM, PTX MMA!
// =========================================================================================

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
    extern __shared__ __align__(16) __half smem[];
    __half (*sm_zn)[128]   = reinterpret_cast<__half (*)[128]>(smem);                // 16,384 B
    ActT   (*sm_act)[128]  = reinterpret_cast<ActT   (*)[128]>(smem);                // 16,384 B (union)
    __half (*sm_w)[64][64] = reinterpret_cast<__half (*)[64][64]>(smem + 64 * 128);  // 16,384 B

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const g = lane >> 2, t4 = lane & 3;
    int const m0 = blockIdx.x * 64;

    auto load_w = [&](__half const* Wsrc, int strideN, int nb, int ks, int st) FR_ANY_LAMBDA_INLINE {
        int const k_base = ks * 64, col0 = nb * 64;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 3, c8 = u & 7;
            cp_async_16(&sm_w[st][r][swz64(r, c8) * 8],
                        Wsrc + static_cast<size_t>(k_base + r) * strideN + col0 + c8 * 8);
        }
        cp_async_commit();
    };

    // Prefetch W_proj (nb=0, ks=0) overlapped with loading O_ring into sm_zn
    load_w(W_proj, 128, 0, 0, 0);

    int const ring_toks = (o_ring_mask >= 0) ? ((o_ring_mask + 1) * W) : 0;
    int const base_o_off = (o_ring_mask >= 0) ? ((proj_r0 & o_ring_mask) * W) : (proj_r0 * W);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const u = tid + it * 256, r = u >> 4, c8_idx = u & 15, c8 = c8_idx * 8;
        int const lr = m0 + r;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (lr < M_proj) {
            if constexpr (HAS_IET_FAR) {
                int const dr = lr / W, gx = lr - dr * W;
                int const gy = proj_r0 + dr;
                int const tw_iet = (W + 15) >> 4;
                int const nt_iet = ((H + 15) >> 4) * tw_iet;
                int const near_ch = n_near * 32;
                if (c8 < near_ch) {
                    val = __ldg(reinterpret_cast<uint4 const*>(O_ring + (static_cast<size_t>(gy) * W + gx) * 128u + c8));
                } else {
                    int const h_loc = (c8 - near_ch) >> 5;
                    int const d_off = c8 & 31;
                    int const f_win = (gy >> 4) * tw_iet + (gx >> 4);
                    int const f_tok = ((gy & 15) << 4) | (gx & 15);
                    uint4 yq = __ldg(reinterpret_cast<uint4 const*>(
                        O_far_iet + ((static_cast<size_t>(h_loc * nt_iet + f_win) * 256u + f_tok) * 32u + d_off)));
                    uint4 gq = __ldg(reinterpret_cast<uint4 const*>(
                        QKVG_full + (static_cast<size_t>(gy) * W + gx) * 448u + 320 + c8));
                    __half2* yh = reinterpret_cast<__half2*>(&yq);
                    __half2 const* gh2 = reinterpret_cast<__half2 const*>(&gq);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 yf = __half22float2(yh[k]), gf = __half22float2(gh2[k]);
                        yh[k] = __floats2half2_rn(yf.x / (1.0f + __expf(-gf.x)), yf.y / (1.0f + __expf(-gf.y)));
                    }
                    val = yq;
                }
            } else {
                int off = base_o_off + lr;
                if (o_ring_mask >= 0 && off >= ring_toks) off -= ring_toks;
                val = __ldg(reinterpret_cast<uint4 const*>(O_ring + static_cast<size_t>(off) * 128u + c8));
            }
        }
        *reinterpret_cast<uint4*>(&sm_zn[r][swz128(r, c8_idx) * 8]) = val;
    }
    cp_async_wait<0>();
    __syncthreads();

    // GEMM 1: O[64][128] @ W_proj[128][128] -> acc0[2][4], acc1[2][4]
    auto mma_k64 = [&](int ks, int st, unsigned (&c0)[4], unsigned (&c1)[4]) FR_ANY_LAMBDA_INLINE {
        int const ar = wm * 16 + (lane & 15);
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ac8 = ks * 8 + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &sm_zn[ar][swz128(ar, ac8) * 8]);
            int const vr = kh * 16 + (lane & 15);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const vc8 = swz64(vr, wn * 4 + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm_w[st][vr][vc8 * 8]);
                mma_m16n8k16_f16(c0[nj2 * 2 + 0], c1[nj2 * 2 + 0], a0, a1, a2, a3, b0, b1, c0[nj2 * 2 + 0], c1[nj2 * 2 + 0]);
                mma_m16n8k16_f16(c0[nj2 * 2 + 1], c1[nj2 * 2 + 1], a0, a1, a2, a3, b2, b3, c0[nj2 * 2 + 1], c1[nj2 * 2 + 1]);
            }
        }
    };

    unsigned p0[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    unsigned p1[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};

    load_w(W_proj, 128, 0, 1, 1);
    mma_k64(0, 0, p0[0], p1[0]);
    cp_async_wait<0>(); __syncthreads();

    load_w(W_proj, 128, 1, 0, 0);
    mma_k64(1, 1, p0[0], p1[0]);
    cp_async_wait<0>(); __syncthreads();

    load_w(W_proj, 128, 1, 1, 1);
    mma_k64(0, 0, p0[1], p1[1]);
    cp_async_wait<0>(); __syncthreads();

    mma_k64(1, 1, p0[1], p1[1]);
    __syncthreads();

    // Overlap W_fc1 (nb=0, ks=0) prefetch across Proj residual + LN2!
    load_w(W_fc1, 256, 0, 0, 0);

    int const proj_r0_tok = proj_r0 * W;
    int const r0_w = wm * 16 + g, r1_w = r0_w + 8;

    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const col = nh * 64 + wn * 32 + t4 * 8;
        float4 const b0 = __ldg(reinterpret_cast<float4 const*>(B_proj + col));
        float4 const b1 = __ldg(reinterpret_cast<float4 const*>(B_proj + col + 4));
        uint4 const q0 = quad_transpose_4x4(p0[nh][0], p0[nh][1], p0[nh][2], p0[nh][3], t4);
        uint4 const q1 = quad_transpose_4x4(p1[nh][0], p1[nh][1], p1[nh][2], p1[nh][3], t4);

        auto res_store = [&](int r_loc, uint4 pq) FR_ANY_LAMBDA_INLINE {
            int const lr = m0 + r_loc;
            uint4 zb_u = make_uint4(0u, 0u, 0u, 0u);
            if (lr < M_proj) {
                uint4 const ux = __ldg(reinterpret_cast<uint4 const*>(
                    X_full + static_cast<size_t>(proj_r0_tok + lr) * 128u + col));
                float2 const x0 = u32_to_f2<ActT>(ux.x), pf0 = __half22float2(h2bits(pq.x));
                float2 const x1 = u32_to_f2<ActT>(ux.y), pf1 = __half22float2(h2bits(pq.y));
                float2 const x2 = u32_to_f2<ActT>(ux.z), pf2 = __half22float2(h2bits(pq.z));
                float2 const x3 = u32_to_f2<ActT>(ux.w), pf3 = __half22float2(h2bits(pq.w));
                zb_u.x = f2_to_u32<ActT>(x0.x + pf0.x + b0.x, x0.y + pf0.y + b0.y);
                zb_u.y = f2_to_u32<ActT>(x1.x + pf1.x + b0.z, x1.y + pf1.y + b0.w);
                zb_u.z = f2_to_u32<ActT>(x2.x + pf2.x + b1.x, x2.y + pf2.y + b1.y);
                zb_u.w = f2_to_u32<ActT>(x3.x + pf3.x + b1.z, x3.y + pf3.y + b1.w);
                int const ir = lr - inner_off_tok;
                if (ir >= 0 && ir < M_ffn)
                    *reinterpret_cast<uint4*>(Z_inner + static_cast<size_t>(ir) * 128u + col) = zb_u;
            }
            *reinterpret_cast<uint4*>(&sm_act[r_loc][((col >> 3) ^ ((r_loc & 1) << 2)) * 8]) = zb_u;
        };
        res_store(r0_w, q0);
        res_store(r1_w, q1);
    }
    __syncthreads();

    // LN2: read bank-swizzled sm_act[r], write swizzled __half sm_zn[r]
    int const sub = lane >> 4, j = lane & 15, c0 = j * 8;
    {
        float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(ln2_w + c0));
        float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(ln2_w + c0 + 4));
        float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(ln2_b + c0));
        float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(ln2_b + c0 + 4));
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            int const r = warp * 8 + r_it * 2 + sub;
            uint4 const u = *reinterpret_cast<uint4 const*>(&sm_act[r][(j ^ ((r & 1) << 2)) * 8]);
            float2 const f0 = u32_to_f2<ActT>(u.x);
            float2 const f1 = u32_to_f2<ActT>(u.y);
            float2 const f2 = u32_to_f2<ActT>(u.z);
            float2 const f3 = u32_to_f2<ActT>(u.w);
            float zf[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            float sum = ((zf[0] + zf[1]) + (zf[2] + zf[3])) + ((zf[4] + zf[5]) + (zf[6] + zf[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.f / 128.f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) zf[k] -= mean;
            float sq = ((zf[0] * zf[0] + zf[1] * zf[1]) + (zf[2] * zf[2] + zf[3] * zf[3]))
                     + ((zf[4] * zf[4] + zf[5] * zf[5]) + (zf[6] * zf[6] + zf[7] * zf[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
            __half2 const h0 = __floats2half2_rn(fmaf(zf[0] * inv, lw0.x, lb0.x), fmaf(zf[1] * inv, lw0.y, lb0.y));
            __half2 const h1 = __floats2half2_rn(fmaf(zf[2] * inv, lw0.z, lb0.z), fmaf(zf[3] * inv, lw0.w, lb0.w));
            __half2 const h2 = __floats2half2_rn(fmaf(zf[4] * inv, lw1.x, lb1.x), fmaf(zf[5] * inv, lw1.y, lb1.y));
            __half2 const h3 = __floats2half2_rn(fmaf(zf[6] * inv, lw1.z, lb1.z), fmaf(zf[7] * inv, lw1.w, lb1.w));
            __syncwarp();
            *reinterpret_cast<uint4*>(&sm_zn[r][swz128(r, j) * 8]) = make_uint4(
                *reinterpret_cast<unsigned const*>(&h0), *reinterpret_cast<unsigned const*>(&h1),
                *reinterpret_cast<unsigned const*>(&h2), *reinterpret_cast<unsigned const*>(&h3));
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // GEMM 2: ZN[64][128] @ W_fc1[128][256]
    // Preserve exact IEEE FP32 GELU-before-LN_g on G branch (nb >= 2): store raw FP16 MMA results!
    uint4 g2_r0 = {}, g2_r1 = {}, g3_r0 = {}, g3_r1 = {};
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        load_w(W_fc1, 256, nb, 1, 1);
        unsigned a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
        mma_k64(0, 0, a0, a1);
        cp_async_wait<0>(); __syncthreads();

        if (nb + 1 < 4) load_w(W_fc1, 256, nb + 1, 0, 0);
        mma_k64(1, 1, a0, a1);

        uint4 const raw0 = quad_transpose_4x4(a0[0], a0[1], a0[2], a0[3], t4);
        uint4 const raw1 = quad_transpose_4x4(a1[0], a1[1], a1[2], a1[3], t4);

        if (nb < 2) {
            int const col = nb * 64 + wn * 32 + t4 * 8;
            float4 const b0 = __ldg(reinterpret_cast<float4 const*>(B_fc1 + col));
            float4 const b1 = __ldg(reinterpret_cast<float4 const*>(B_fc1 + col + 4));
            auto gelu_pack = [&](uint4 q) FR_ANY_LAMBDA_INLINE {
                float2 const f0 = __half22float2(h2bits(q.x));
                float2 const f1 = __half22float2(h2bits(q.y));
                float2 const f2 = __half22float2(h2bits(q.z));
                float2 const f3 = __half22float2(h2bits(q.w));
                __half2 const o0 = __floats2half2_rn(exact_gelu(f0.x + b0.x), exact_gelu(f0.y + b0.y));
                __half2 const o1 = __floats2half2_rn(exact_gelu(f1.x + b0.z), exact_gelu(f1.y + b0.w));
                __half2 const o2 = __floats2half2_rn(exact_gelu(f2.x + b1.x), exact_gelu(f2.y + b1.y));
                __half2 const o3 = __floats2half2_rn(exact_gelu(f3.x + b1.z), exact_gelu(f3.y + b1.w));
                return make_uint4(
                    *reinterpret_cast<unsigned const*>(&o0), *reinterpret_cast<unsigned const*>(&o1),
                    *reinterpret_cast<unsigned const*>(&o2), *reinterpret_cast<unsigned const*>(&o3));
            };
            int const ir0 = (m0 + r0_w) - inner_off_tok;
            int const ir1 = (m0 + r1_w) - inner_off_tok;
            if (ir0 >= 0 && ir0 < M_ffn)
                *reinterpret_cast<uint4*>(A_inner + static_cast<size_t>(ir0) * 128u + col) = gelu_pack(raw0);
            if (ir1 >= 0 && ir1 < M_ffn)
                *reinterpret_cast<uint4*>(A_inner + static_cast<size_t>(ir1) * 128u + col) = gelu_pack(raw1);
        } else if (nb == 2) {
            g2_r0 = raw0; g2_r1 = raw1;
        } else {
            g3_r0 = raw0; g3_r1 = raw1;
        }

        if (nb + 1 < 4) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Store raw FP16 MMA G results into swizzled sm_zn and apply FP32 bias + GELU + LN_g -> GN_proj
    __syncthreads();
    {
        int const j2 = wn * 4 + t4;
        *reinterpret_cast<uint4*>(&sm_zn[r0_w][(j2 ^ ((r0_w & 1) << 2)) * 8])       = g2_r0;
        *reinterpret_cast<uint4*>(&sm_zn[r1_w][(j2 ^ ((r1_w & 1) << 2)) * 8])       = g2_r1;
        *reinterpret_cast<uint4*>(&sm_zn[r0_w][((8 + j2) ^ ((r0_w & 1) << 2)) * 8]) = g3_r0;
        *reinterpret_cast<uint4*>(&sm_zn[r1_w][((8 + j2) ^ ((r1_w & 1) << 2)) * 8]) = g3_r1;
    }
    __syncthreads();

    {
        float4 const bfc0 = __ldg(reinterpret_cast<float4 const*>(B_fc1 + 128 + c0));
        float4 const bfc1 = __ldg(reinterpret_cast<float4 const*>(B_fc1 + 128 + c0 + 4));
        float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(lng_w + c0));
        float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(lng_w + c0 + 4));
        float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(lng_b + c0));
        float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(lng_b + c0 + 4));
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            int const r = warp * 8 + r_it * 2 + sub;
            int const lr = m0 + r;
            if (lr < M_proj) {
                uint4 const u = *reinterpret_cast<uint4 const*>(&sm_zn[r][(j ^ ((r & 1) << 2)) * 8]);
                float2 const f0 = __half22float2(h2bits(u.x));
                float2 const f1 = __half22float2(h2bits(u.y));
                float2 const f2 = __half22float2(h2bits(u.z));
                float2 const f3 = __half22float2(h2bits(u.w));
                float gf[8] = {
                    exact_gelu(f0.x + bfc0.x), exact_gelu(f0.y + bfc0.y),
                    exact_gelu(f1.x + bfc0.z), exact_gelu(f1.y + bfc0.w),
                    exact_gelu(f2.x + bfc1.x), exact_gelu(f2.y + bfc1.y),
                    exact_gelu(f3.x + bfc1.z), exact_gelu(f3.y + bfc1.w),
                };
                float sum = ((gf[0] + gf[1]) + (gf[2] + gf[3])) + ((gf[4] + gf[5]) + (gf[6] + gf[7]));
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
                float const mean = sum * (1.f / 128.f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) gf[k] -= mean;
                float sq = ((gf[0] * gf[0] + gf[1] * gf[1]) + (gf[2] * gf[2] + gf[3] * gf[3]))
                         + ((gf[4] * gf[4] + gf[5] * gf[5]) + (gf[6] * gf[6] + gf[7] * gf[7]));
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
                float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
                __half2 const h0 = __floats2half2_rn(fmaf(gf[0] * inv, lw0.x, lb0.x), fmaf(gf[1] * inv, lw0.y, lb0.y));
                __half2 const h1 = __floats2half2_rn(fmaf(gf[2] * inv, lw0.z, lb0.z), fmaf(gf[3] * inv, lw0.w, lb0.w));
                __half2 const h2 = __floats2half2_rn(fmaf(gf[4] * inv, lw1.x, lb1.x), fmaf(gf[5] * inv, lw1.y, lb1.y));
                __half2 const h3 = __floats2half2_rn(fmaf(gf[6] * inv, lw1.z, lb1.z), fmaf(gf[7] * inv, lw1.w, lb1.w));
                *reinterpret_cast<uint4*>(GN_proj + static_cast<size_t>(lr) * 128u + c0) = make_uint4(
                    *reinterpret_cast<unsigned const*>(&h0), *reinterpret_cast<unsigned const*>(&h1),
                    *reinterpret_cast<unsigned const*>(&h2), *reinterpret_cast<unsigned const*>(&h3));
            }
        }
    }
}

// =========================================================================================
// Standalone LN + FC1 + GELU + LN_g (side_ffn_g4) — 32 KiB SMEM, PTX MMA!
// =========================================================================================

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
    extern __shared__ __align__(16) __half smem[];
    __half (*sm_zn)[128]   = reinterpret_cast<__half (*)[128]>(smem);                // 16,384 B
    __half (*sm_w)[64][64] = reinterpret_cast<__half (*)[64][64]>(smem + 64 * 128);  // 16,384 B

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const g = lane >> 2, t4 = lane & 3;
    int const m0 = blockIdx.x * 64;
    int const sub = lane >> 4, j = lane & 15, c0 = j * 8;

    auto load_w = [&](int nb, int ks, int st) FR_ANY_LAMBDA_INLINE {
        int const k_base = ks * 64, col0 = nb * 64;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 3, c8 = u & 7;
            cp_async_16(&sm_w[st][r][swz64(r, c8) * 8],
                        W_fc1 + static_cast<size_t>(k_base + r) * 256u + col0 + c8 * 8);
        }
        cp_async_commit();
    };

    load_w(0, 0, 0);

    {
        float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(ln_w + c0));
        float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(ln_w + c0 + 4));
        float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(ln_b + c0));
        float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(ln_b + c0 + 4));
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            int const r = warp * 8 + r_it * 2 + sub;
            int const lr = m0 + r;
            float zf[8];
            if (lr < M_proj) {
                uint4 const ux = __ldg(reinterpret_cast<uint4 const*>(
                    X_full + static_cast<size_t>(proj_r0_tok + lr) * 128u + c0));
                float2 const f0 = u32_to_f2<ActT>(ux.x), f1 = u32_to_f2<ActT>(ux.y);
                float2 const f2 = u32_to_f2<ActT>(ux.z), f3 = u32_to_f2<ActT>(ux.w);
                zf[0] = f0.x; zf[1] = f0.y; zf[2] = f1.x; zf[3] = f1.y;
                zf[4] = f2.x; zf[5] = f2.y; zf[6] = f3.x; zf[7] = f3.y;
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) zf[k] = 0.f;
            }
            float sum = ((zf[0] + zf[1]) + (zf[2] + zf[3])) + ((zf[4] + zf[5]) + (zf[6] + zf[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            float const mean = sum * (1.f / 128.f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) zf[k] -= mean;
            float sq = ((zf[0] * zf[0] + zf[1] * zf[1]) + (zf[2] * zf[2] + zf[3] * zf[3]))
                     + ((zf[4] * zf[4] + zf[5] * zf[5]) + (zf[6] * zf[6] + zf[7] * zf[7]));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
            float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
            __half2 const h0 = __floats2half2_rn(fmaf(zf[0] * inv, lw0.x, lb0.x), fmaf(zf[1] * inv, lw0.y, lb0.y));
            __half2 const h1 = __floats2half2_rn(fmaf(zf[2] * inv, lw0.z, lb0.z), fmaf(zf[3] * inv, lw0.w, lb0.w));
            __half2 const h2 = __floats2half2_rn(fmaf(zf[4] * inv, lw1.x, lb1.x), fmaf(zf[5] * inv, lw1.y, lb1.y));
            __half2 const h3 = __floats2half2_rn(fmaf(zf[6] * inv, lw1.z, lb1.z), fmaf(zf[7] * inv, lw1.w, lb1.w));
            *reinterpret_cast<uint4*>(&sm_zn[r][swz128(r, j) * 8]) = make_uint4(
                *reinterpret_cast<unsigned const*>(&h0), *reinterpret_cast<unsigned const*>(&h1),
                *reinterpret_cast<unsigned const*>(&h2), *reinterpret_cast<unsigned const*>(&h3));
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    auto mma_k64 = [&](int ks, int st, unsigned (&c0a)[4], unsigned (&c1a)[4]) FR_ANY_LAMBDA_INLINE {
        int const ar = wm * 16 + (lane & 15);
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ac8 = ks * 8 + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &sm_zn[ar][swz128(ar, ac8) * 8]);
            int const vr = kh * 16 + (lane & 15);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const vc8 = swz64(vr, wn * 4 + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm_w[st][vr][vc8 * 8]);
                mma_m16n8k16_f16(c0a[nj2 * 2 + 0], c1a[nj2 * 2 + 0], a0, a1, a2, a3, b0, b1, c0a[nj2 * 2 + 0], c1a[nj2 * 2 + 0]);
                mma_m16n8k16_f16(c0a[nj2 * 2 + 1], c1a[nj2 * 2 + 1], a0, a1, a2, a3, b2, b3, c0a[nj2 * 2 + 1], c1a[nj2 * 2 + 1]);
            }
        }
    };

    int const r0_w = wm * 16 + g, r1_w = r0_w + 8;
    uint4 g2_r0 = {}, g2_r1 = {}, g3_r0 = {}, g3_r1 = {};
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        load_w(nb, 1, 1);
        unsigned a0[4] = {0u, 0u, 0u, 0u}, a1[4] = {0u, 0u, 0u, 0u};
        mma_k64(0, 0, a0, a1);
        cp_async_wait<0>(); __syncthreads();

        if (nb + 1 < 4) load_w(nb + 1, 0, 0);
        mma_k64(1, 1, a0, a1);

        uint4 const raw0 = quad_transpose_4x4(a0[0], a0[1], a0[2], a0[3], t4);
        uint4 const raw1 = quad_transpose_4x4(a1[0], a1[1], a1[2], a1[3], t4);
        if (nb < 2) {
            int const col = nb * 64 + wn * 32 + t4 * 8;
            float4 const b0 = __ldg(reinterpret_cast<float4 const*>(B_fc1 + col));
            float4 const b1 = __ldg(reinterpret_cast<float4 const*>(B_fc1 + col + 4));
            auto gelu_pack = [&](uint4 q) FR_ANY_LAMBDA_INLINE {
                float2 const f0 = __half22float2(h2bits(q.x)), f1 = __half22float2(h2bits(q.y));
                float2 const f2 = __half22float2(h2bits(q.z)), f3 = __half22float2(h2bits(q.w));
                __half2 const o0 = __floats2half2_rn(exact_gelu(f0.x + b0.x), exact_gelu(f0.y + b0.y));
                __half2 const o1 = __floats2half2_rn(exact_gelu(f1.x + b0.z), exact_gelu(f1.y + b0.w));
                __half2 const o2 = __floats2half2_rn(exact_gelu(f2.x + b1.x), exact_gelu(f2.y + b1.y));
                __half2 const o3 = __floats2half2_rn(exact_gelu(f3.x + b1.z), exact_gelu(f3.y + b1.w));
                return make_uint4(
                    *reinterpret_cast<unsigned const*>(&o0), *reinterpret_cast<unsigned const*>(&o1),
                    *reinterpret_cast<unsigned const*>(&o2), *reinterpret_cast<unsigned const*>(&o3));
            };
            int const ir0 = (m0 + r0_w) - inner_off_tok, ir1 = (m0 + r1_w) - inner_off_tok;
            if (ir0 >= 0 && ir0 < M_ffn) *reinterpret_cast<uint4*>(A_inner + static_cast<size_t>(ir0) * 128u + col) = gelu_pack(raw0);
            if (ir1 >= 0 && ir1 < M_ffn) *reinterpret_cast<uint4*>(A_inner + static_cast<size_t>(ir1) * 128u + col) = gelu_pack(raw1);
        } else if (nb == 2) { g2_r0 = raw0; g2_r1 = raw1; }
        else { g3_r0 = raw0; g3_r1 = raw1; }
        if (nb + 1 < 4) { cp_async_wait<0>(); __syncthreads(); }
    }

    __syncthreads();
    {
        int const j2 = wn * 4 + t4;
        *reinterpret_cast<uint4*>(&sm_zn[r0_w][(j2 ^ ((r0_w & 1) << 2)) * 8])       = g2_r0;
        *reinterpret_cast<uint4*>(&sm_zn[r1_w][(j2 ^ ((r1_w & 1) << 2)) * 8])       = g2_r1;
        *reinterpret_cast<uint4*>(&sm_zn[r0_w][((8 + j2) ^ ((r0_w & 1) << 2)) * 8]) = g3_r0;
        *reinterpret_cast<uint4*>(&sm_zn[r1_w][((8 + j2) ^ ((r1_w & 1) << 2)) * 8]) = g3_r1;
    }
    __syncthreads();

    {
        float4 const bfc0 = __ldg(reinterpret_cast<float4 const*>(B_fc1 + 128 + c0));
        float4 const bfc1 = __ldg(reinterpret_cast<float4 const*>(B_fc1 + 128 + c0 + 4));
        float4 const lw0 = __ldg(reinterpret_cast<float4 const*>(lng_w + c0));
        float4 const lw1 = __ldg(reinterpret_cast<float4 const*>(lng_w + c0 + 4));
        float4 const lb0 = __ldg(reinterpret_cast<float4 const*>(lng_b + c0));
        float4 const lb1 = __ldg(reinterpret_cast<float4 const*>(lng_b + c0 + 4));
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            int const r = warp * 8 + r_it * 2 + sub;
            int const lr = m0 + r;
            if (lr < M_proj) {
                uint4 const u = *reinterpret_cast<uint4 const*>(&sm_zn[r][(j ^ ((r & 1) << 2)) * 8]);
                float2 const f0 = __half22float2(h2bits(u.x)), f1 = __half22float2(h2bits(u.y));
                float2 const f2 = __half22float2(h2bits(u.z)), f3 = __half22float2(h2bits(u.w));
                float gf[8] = {
                    exact_gelu(f0.x + bfc0.x), exact_gelu(f0.y + bfc0.y),
                    exact_gelu(f1.x + bfc0.z), exact_gelu(f1.y + bfc0.w),
                    exact_gelu(f2.x + bfc1.x), exact_gelu(f2.y + bfc1.y),
                    exact_gelu(f3.x + bfc1.z), exact_gelu(f3.y + bfc1.w),
                };
                float sum = ((gf[0] + gf[1]) + (gf[2] + gf[3])) + ((gf[4] + gf[5]) + (gf[6] + gf[7]));
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
                float const mean = sum * (1.f / 128.f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) gf[k] -= mean;
                float sq = ((gf[0] * gf[0] + gf[1] * gf[1]) + (gf[2] * gf[2] + gf[3] * gf[3]))
                         + ((gf[4] * gf[4] + gf[5] * gf[5]) + (gf[6] * gf[6] + gf[7] * gf[7]));
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
                float const inv = rsqrtf(sq * (1.f / 128.f) + 1e-5f);
                __half2 const h0 = __floats2half2_rn(fmaf(gf[0] * inv, lw0.x, lb0.x), fmaf(gf[1] * inv, lw0.y, lb0.y));
                __half2 const h1 = __floats2half2_rn(fmaf(gf[2] * inv, lw0.z, lb0.z), fmaf(gf[3] * inv, lw0.w, lb0.w));
                __half2 const h2 = __floats2half2_rn(fmaf(gf[4] * inv, lw1.x, lb1.x), fmaf(gf[5] * inv, lw1.y, lb1.y));
                __half2 const h3 = __floats2half2_rn(fmaf(gf[6] * inv, lw1.z, lb1.z), fmaf(gf[7] * inv, lw1.w, lb1.w));
                *reinterpret_cast<uint4*>(GN_proj + static_cast<size_t>(lr) * 128u + c0) = make_uint4(
                    *reinterpret_cast<unsigned const*>(&h0), *reinterpret_cast<unsigned const*>(&h1),
                    *reinterpret_cast<unsigned const*>(&h2), *reinterpret_cast<unsigned const*>(&h3));
            }
        }
    }
}

// =========================================================================================
// K4: Fused DWConv3x3 + Mul + FC2(128->128) + Res — 48 KiB SMEM (2 CTAs/SM!), PTX MMA!
// =========================================================================================

union K4Smem {
    __half gn[10][18][128];   // 46,080 B
    struct {
        __half h[128][128];   // 32,768 B (swz128)
        __half w[2][32][128]; // 16,384 B (swz128)
    } gemm;                   // 49,152 B exact!
};
static_assert(sizeof(K4Smem) == 49152, "K4Smem must be 48 KiB for 2 CTAs/SM");

template <typename ActT>
__global__ __launch_bounds__(256, 2)
void k4_spatial_dw_fc2_res_band(
    __half const* __restrict__ A_inner,
    __half const* __restrict__ GN_proj,
    ActT const* __restrict__ Z_inner,
    float const* __restrict__ dw_w,
    float const* __restrict__ dw_b,
    __half const* __restrict__ W_fc2,
    float const* __restrict__ B_fc2,
    ActT* __restrict__ Y_full,
    int H, int W, int ffn_r0, int ffn_r1, int proj_r0, int proj_r1)
{
    extern __shared__ __align__(16) uint8_t sm_raw[];
    K4Smem& sm = *reinterpret_cast<K4Smem*>(sm_raw);

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const g = lane >> 2, t4 = lane & 3;
    int const x0 = blockIdx.x * 16;
    int const y0 = ffn_r0 + blockIdx.y * 8;

    // 1. Stage 10x18x128 halo via cp.async.cg.z (strictly clamped to [proj_r0, proj_r1)!)
    for (int u = tid; u < 180 * 16; u += 256) {
        int const p = u >> 4, c8 = (u & 15) * 8;
        int const hy = p / 18, hx = p - hy * 18;
        int const gy = y0 + hy - 1, gx = x0 + hx - 1;
        bool const ok = (gy >= proj_r0 && gy < proj_r1 && gx >= 0 && gx < W);
        __half const* src = ok ? (GN_proj + static_cast<size_t>((gy - proj_r0) * W + gx) * 128u + c8) : GN_proj;
        cp_async_16_cg_z(&sm.gn[hy][hx][c8], src, ok ? 16 : 0);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // 2. DWConv3x3 * A_inner (8 warps = 8 rows, compile-time indexed h_reg[4][4] -> STACK:0, 0 LDL/STL!)
    uint2 h_reg[4][4];
    {
        int const ly = warp;
        int const gy = y0 + ly, c4 = lane * 4;
        float4 const fb = __ldg(reinterpret_cast<float4 const*>(dw_b + c4));
        #pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            int const ox = sl * 4;
            float4 sum[4] = {fb, fb, fb, fb};
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                float4 p[6];
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    uint2 const q = *reinterpret_cast<uint2 const*>(&sm.gn[ly + ky][ox + j][c4]);
                    float2 const u = __half22float2(h2bits(q.x)), v = __half22float2(h2bits(q.y));
                    p[j] = make_float4(u.x, u.y, v.x, v.y);
                }
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    float4 const f = __ldg(reinterpret_cast<float4 const*>(dw_w + (ky * 3 + kx) * 128 + c4));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sum[j].x = fmaf(p[j + kx].x, f.x, sum[j].x);
                        sum[j].y = fmaf(p[j + kx].y, f.y, sum[j].y);
                        sum[j].z = fmaf(p[j + kx].z, f.z, sum[j].z);
                        sum[j].w = fmaf(p[j + kx].w, f.w, sum[j].w);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int const gx = x0 + ox + j;
                if (gy < ffn_r1 && gx < W) {
                    uint2 const qa = __ldg(reinterpret_cast<uint2 const*>(
                        A_inner + static_cast<size_t>((gy - ffn_r0) * W + gx) * 128u + c4));
                    float2 const au = __half22float2(h2bits(qa.x)), av = __half22float2(h2bits(qa.y));
                    __half2 const o0 = __floats2half2_rn(au.x * sum[j].x, au.y * sum[j].y);
                    __half2 const o1 = __floats2half2_rn(av.x * sum[j].z, av.y * sum[j].w);
                    h_reg[sl][j] = make_uint2(*reinterpret_cast<unsigned const*>(&o0), *reinterpret_cast<unsigned const*>(&o1));
                } else {
                    h_reg[sl][j] = make_uint2(0u, 0u);
                }
            }
        }
    }
    __syncthreads();

    // 3. Prefetch W_fc2 K-slice 0 while scattering h_reg into swizzled sm.gemm.h
    auto load_w = [&](int ks, int st) FR_ANY_LAMBDA_INLINE {
        int const k_base = ks * 32;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 4, c8 = u & 15;
            cp_async_16(&sm.gemm.w[st][r][swz128(r, c8) * 8],
                        W_fc2 + static_cast<size_t>(k_base + r) * 128u + c8 * 8);
        }
        cp_async_commit();
    };
    load_w(0, 0);

    {
        int const ly = warp;
        int const c8 = lane >> 1, sub4 = (lane & 1) * 4;
        #pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int const pix = ly * 16 + sl * 4 + j;
                *reinterpret_cast<uint2*>(&sm.gemm.h[pix][swz128(pix, c8) * 8 + sub4]) = h_reg[sl][j];
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // 4. GEMM: H[128][128] @ W_fc2[128][128] — 8 warps: wm=0..3 (32 rows), wn=0..1 (64 cols) -> 2x B reuse!
    unsigned acc0[2][8] = {};
    unsigned acc1[2][8] = {};

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int const cur = ks & 1;
        if (ks + 1 < 4) load_w(ks + 1, cur ^ 1);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const ar = (wm * 2 + mi) * 16 + (lane & 15);
                int const ac8 = ks * 4 + kh * 2 + (lane >> 4);
                ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.gemm.h[ar][swz128(ar, ac8) * 8]);
            }
            int const vr = kh * 16 + (lane & 15);
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const vc8 = swz128(vr, wn * 8 + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm.gemm.w[cur][vr][vc8 * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f16(acc0[mi][nj2*2+0], acc1[mi][nj2*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, acc0[mi][nj2*2+0], acc1[mi][nj2*2+0]);
                    mma_m16n8k16_f16(acc0[mi][nj2*2+1], acc1[mi][nj2*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b2, b3, acc0[mi][nj2*2+1], acc1[mi][nj2*2+1]);
                }
            }
        }
        if (ks + 1 < 4) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // 5. Register-only epilogue: + B_fc2 + Z_inner -> Y_full
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const col = wn * 64 + nh * 32 + t4 * 8;
        float4 const b0 = __ldg(reinterpret_cast<float4 const*>(B_fc2 + col));
        float4 const b1 = __ldg(reinterpret_cast<float4 const*>(B_fc2 + col + 4));

        auto ep_store = [&](int pix, uint4 fq) FR_ANY_LAMBDA_INLINE {
            int const gy = y0 + (pix >> 4), gx = x0 + (pix & 15);
            if (gy < ffn_r1 && gx < W) {
                uint4 const uz = __ldg(reinterpret_cast<uint4 const*>(
                    Z_inner + static_cast<size_t>((gy - ffn_r0) * W + gx) * 128u + col));
                float2 const z0 = u32_to_f2<ActT>(uz.x), f0 = __half22float2(h2bits(fq.x));
                float2 const z1 = u32_to_f2<ActT>(uz.y), f1 = __half22float2(h2bits(fq.y));
                float2 const z2 = u32_to_f2<ActT>(uz.z), f2 = __half22float2(h2bits(fq.z));
                float2 const z3 = u32_to_f2<ActT>(uz.w), f3 = __half22float2(h2bits(fq.w));
                uint4 yo;
                yo.x = f2_to_u32<ActT>(z0.x + f0.x + b0.x, z0.y + f0.y + b0.y);
                yo.y = f2_to_u32<ActT>(z1.x + f1.x + b0.z, z1.y + f1.y + b0.w);
                yo.z = f2_to_u32<ActT>(z2.x + f2.x + b1.x, z2.y + f2.y + b1.y);
                yo.w = f2_to_u32<ActT>(z3.x + f3.x + b1.z, z3.y + f3.y + b1.w);
                *reinterpret_cast<uint4*>(Y_full + static_cast<size_t>(gy * W + gx) * 128u + col) = yo;
            }
        };

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const p0_l = (wm * 2 + mi) * 16 + g;
            ep_store(p0_l,     quad_transpose_4x4(acc0[mi][nh*4+0], acc0[mi][nh*4+1], acc0[mi][nh*4+2], acc0[mi][nh*4+3], t4));
            ep_store(p0_l + 8, quad_transpose_4x4(acc1[mi][nh*4+0], acc1[mi][nh*4+1], acc1[mi][nh*4+2], acc1[mi][nh*4+3], t4));
        }
    }
}

// =========================================================================================
// SixDenseAdd: Single-Pass N=128 Fused 6/7-Tap History Projection + Res (HALVES HBM Reads!)
// =========================================================================================

template <typename ActT, int DEPTH>
__global__ __launch_bounds__(256, 2)
void six_dense_add_kernel(
    ActT const* __restrict__ t0,
    ActT const* __restrict__ t1,
    ActT const* __restrict__ t2,
    ActT const* __restrict__ t3,
    ActT const* __restrict__ t4_p,
    ActT const* __restrict__ t5,
    ActT const* __restrict__ t6,
    ActT const* __restrict__ x_res,
    ActT const* __restrict__ W_dense,
    float const* __restrict__ B_dense,
    ActT* __restrict__ out,
    int M)
{
    extern __shared__ __align__(16) uint8_t sm_raw[];
    ActT (*sm_a)[64][64]  = reinterpret_cast<ActT (*)[64][64]>(sm_raw);           // 16,384 B (swz64)
    ActT (*sm_b)[64][128] = reinterpret_cast<ActT (*)[64][128]>(sm_raw + 16384);  // 32,768 B (swz128) -> 49,152 B!

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const g = lane >> 2, t4 = lane & 3;
    int const m0 = blockIdx.x * 64;

    auto stage = [&](int step, int st) FR_ANY_LAMBDA_INLINE {
        int const d = step >> 1, ks = step & 1;
        ActT const* tap = (d == 0) ? t0 : (d == 1) ? t1 : (d == 2) ? t2 : (d == 3) ? t3 : (d == 4) ? t4_p : (d == 5) ? t5 : t6;
        ActT const* wd  = W_dense + static_cast<size_t>(d) * 16384u + static_cast<size_t>(ks * 64) * 128u;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 3, c8 = u & 7;
            bool const ok = (m0 + r < M);
            ActT const* asrc = ok ? (tap + static_cast<size_t>(m0 + r) * 128u + ks * 64 + c8 * 8) : tap;
            cp_async_16_cg_z(&sm_a[st][r][swz64(r, c8) * 8], asrc, ok ? 16 : 0);
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 4, c8 = u & 15;
            cp_async_16(&sm_b[st][r][swz128(r, c8) * 8], wd + static_cast<size_t>(r) * 128u + c8 * 8);
        }
        cp_async_commit();
    };

    stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    float acc[8][4] = {};
    constexpr int STEPS = DEPTH * 2;
    int const ar = wm * 16 + (lane & 15);
    #pragma unroll 1
    for (int step = 0; step < STEPS; ++step) {
        int const cur = step & 1;
        if (step + 1 < STEPS) stage(step + 1, cur ^ 1);

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ac8 = kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur][ar][swz64(ar, ac8) * 8]);
            int const vr = kh * 16 + (lane & 15);
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const vc8 = swz128(vr, wn * 8 + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm_b[cur][vr][vc8 * 8]);
                auto& rA = acc[nj2 * 2 + 0];
                auto& rB = acc[nj2 * 2 + 1];
                mma_m16n8k16_act_f32<ActT>(rA[0], rA[1], rA[2], rA[3], a0, a1, a2, a3, b0, b1, rA[0], rA[1], rA[2], rA[3]);
                mma_m16n8k16_act_f32<ActT>(rB[0], rB[1], rB[2], rB[3], a0, a1, a2, a3, b2, b3, rB[0], rB[1], rB[2], rB[3]);
            }
        }
        if (step + 1 < STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    int const r0_w = wm * 16 + g;
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const col = wn * 64 + nh * 32 + t4 * 8;
        float4 const bd0 = __ldg(reinterpret_cast<float4 const*>(B_dense + col));
        float4 const bd1 = __ldg(reinterpret_cast<float4 const*>(B_dense + col + 4));

        auto ep_row = [&](int r_loc, float e0, float e1, float e2, float e3,
                          float o0, float o1, float o2, float o3) FR_ANY_LAMBDA_INLINE {
            uint4 const qe = quad_transpose_4x4(__float_as_uint(e0), __float_as_uint(e1), __float_as_uint(e2), __float_as_uint(e3), t4);
            uint4 const qo = quad_transpose_4x4(__float_as_uint(o0), __float_as_uint(o1), __float_as_uint(o2), __float_as_uint(o3), t4);
            int const gr = m0 + r_loc;
            if (gr < M) {
                size_t const off = static_cast<size_t>(gr) * 128u + col;
                uint4 const ux = __ldg(reinterpret_cast<uint4 const*>(x_res + off));
                float2 const x0 = u32_to_f2<ActT>(ux.x), x1 = u32_to_f2<ActT>(ux.y);
                float2 const x2 = u32_to_f2<ActT>(ux.z), x3 = u32_to_f2<ActT>(ux.w);
                uint4 yo;
                yo.x = f2_to_u32<ActT>(x0.x + __uint_as_float(qe.x) + bd0.x, x0.y + __uint_as_float(qo.x) + bd0.y);
                yo.y = f2_to_u32<ActT>(x1.x + __uint_as_float(qe.y) + bd0.z, x1.y + __uint_as_float(qo.y) + bd0.w);
                yo.z = f2_to_u32<ActT>(x2.x + __uint_as_float(qe.z) + bd1.x, x2.y + __uint_as_float(qo.z) + bd1.y);
                yo.w = f2_to_u32<ActT>(x3.x + __uint_as_float(qe.w) + bd1.z, x3.y + __uint_as_float(qo.w) + bd1.w);
                *reinterpret_cast<uint4*>(out + off) = yo;
            }
        };
        ep_row(r0_w,     acc[nh*4+0][0], acc[nh*4+1][0], acc[nh*4+2][0], acc[nh*4+3][0],
                         acc[nh*4+0][1], acc[nh*4+1][1], acc[nh*4+2][1], acc[nh*4+3][1]);
        ep_row(r0_w + 8, acc[nh*4+0][2], acc[nh*4+1][2], acc[nh*4+2][2], acc[nh*4+3][2],
                         acc[nh*4+0][3], acc[nh*4+1][3], acc[nh*4+2][3], acc[nh*4+3][3]);
    }
}

// =========================================================================================
// Conv3x3Res: All-Resolution Fused NHWC 128->128 3x3 Conv (+ Res / GELU) — 46.5 KiB SMEM!
// =========================================================================================

template <typename ActT>
struct __align__(16) Conv3x3Smem {
    ActT patch[2][180][32];    // 23,040 B (swz32_v2)
    ActT weights[3][128][32];  // 24,576 B (swz32_v2)
};
static_assert(sizeof(Conv3x3Smem<__half>) == 47616, "Conv3x3Smem fits within 48 KiB for 2 CTAs/SM");

template <typename ActT>
__device__ __forceinline__ void conv3x3_activate_patch(ActT (&p)[180][32]) {
    unsigned* cells = reinterpret_cast<unsigned*>(&p[0][0]);
    #pragma unroll 1
    for (int i = threadIdx.x; i < 180 * 16; i += 256) {
        float2 const a = u32_to_f2<ActT>(cells[i]);
        cells[i] = f2_to_u32<ActT>(exact_gelu(a.x), exact_gelu(a.y));
    }
}

// MODE: 0 = Conv(x)+bias, 1 = x + Conv(x)+bias, 2 = x + Conv(GELU(x))+bias
template <typename ActT, int MODE>
__global__ __launch_bounds__(256, 2)
void conv3x3_res_kernel(
    ActT const* __restrict__ x,
    ActT const* __restrict__ w,
    float const* __restrict__ b,
    ActT* __restrict__ y,
    int H, int W)
{
    extern __shared__ __align__(16) uint8_t sm_raw[];
    auto& sm = *reinterpret_cast<Conv3x3Smem<ActT>*>(sm_raw);

    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const wm = warp >> 1, wn = warp & 1;
    int const g_row = lane >> 2, t4 = lane & 3;
    int const x0 = static_cast<int>(blockIdx.x) * 16;
    int const y0 = static_cast<int>(blockIdx.y) * 8;

    auto stage_input = [&](int g) FR_ANY_LAMBDA_INLINE {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int const r = (tid >> 2) + j * 64;
            int const c = tid & 3;
            if (r < 180) {
                int const iy = y0 + (r / 18) - 1;
                int const ix = x0 + (r % 18) - 1;
                bool const in = (static_cast<unsigned>(ix) < static_cast<unsigned>(W))
                             && (static_cast<unsigned>(iy) < static_cast<unsigned>(H));
                size_t const p = in ? (static_cast<size_t>(iy) * W + ix) : 0u;
                cp_async_16_cg_z(&sm.patch[g & 1][r][swz32_v2(r, c) * 8],
                                 x + p * 128u + g * 32u + c * 8u, in ? 16 : 0);
            }
        }
    };
    auto stage_wt = [&](int g, int tap) FR_ANY_LAMBDA_INLINE {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int const r = (tid >> 2) + j * 64;
            int const c = tid & 3;
            cp_async_16_cg(&sm.weights[tap % 3][r][swz32_v2(r, c) * 8],
                           w + (static_cast<size_t>(g * 9 + tap) * 128u + r) * 32u + c * 8u);
        }
    };

    stage_input(0);
    stage_wt(0, 0); cp_async_commit();
    stage_wt(0, 1); cp_async_commit();

    if constexpr (std::is_same_v<ActT, __half>) {
        unsigned z0[2][8] = {};
        unsigned z1[2][8] = {};

        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int s = 0; s < 9; ++s) {
                cp_async_wait<1>();
                __syncthreads();
                if (s + 2 < 9) stage_wt(g, s + 2);
                else if (g < 3) stage_wt(g + 1, s + 2 - 9);
                if (s == 4 && g < 3) stage_input(g + 1);
                cp_async_commit();
                if constexpr (MODE == 2) {
                    if (g == 0 && s == 0) { conv3x3_activate_patch<__half>(sm.patch[0]); __syncthreads(); }
                    if (s == 6 && g < 3)  { conv3x3_activate_patch<__half>(sm.patch[(g + 1) & 1]); }
                }
                int const ky = s / 3, kx = s - ky * 3;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    unsigned a[2][4];
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        int const r = (wm * 2 + m + ky) * 18 + (lane & 15) + kx;
                        int const c = swz32_v2(r, k * 2 + (lane >> 4));
                        ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], &sm.patch[g & 1][r][c * 8]);
                    }
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        unsigned v[4];
                        int const r = wn * 64 + n * 16 + (lane & 7) + ((lane >> 4) * 8);
                        int const c = swz32_v2(r, k * 2 + ((lane >> 3) & 1));
                        ldmatrix_x4(v[0], v[1], v[2], v[3], &sm.weights[s % 3][r][c * 8]);
                        #pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            mma_m16n8k16_f16(z0[m][n * 2 + 0], z1[m][n * 2 + 0], a[m][0], a[m][1], a[m][2], a[m][3], v[0], v[1], z0[m][n * 2 + 0], z1[m][n * 2 + 0]);
                            mma_m16n8k16_f16(z0[m][n * 2 + 1], z1[m][n * 2 + 1], a[m][0], a[m][1], a[m][2], a[m][3], v[2], v[3], z0[m][n * 2 + 1], z1[m][n * 2 + 1]);
                        }
                    }
                }
            }
        }
        cp_async_wait<0>();

        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            int const col = wn * 64 + nh * 32 + t4 * 8;

            auto ep_store = [&](int gy, int gx, uint4 cq) FR_ANY_LAMBDA_INLINE {
                if (gy < H && gx < W) {
                    size_t const off = (static_cast<size_t>(gy) * W + gx) * 128u + col;
                    uint4 yo;
                    if constexpr (MODE == 0) {
                        {
                            float4 const b0 = __ldg(reinterpret_cast<float4 const*>(b + col));
                            float2 const f0 = __half22float2(h2bits(cq.x));
                            float2 const f1 = __half22float2(h2bits(cq.y));
                            yo.x = f2_to_u32<__half>(f0.x + b0.x, f0.y + b0.y);
                            yo.y = f2_to_u32<__half>(f1.x + b0.z, f1.y + b0.w);
                        }
                        {
                            float4 const b1 = __ldg(reinterpret_cast<float4 const*>(b + col + 4));
                            float2 const f2 = __half22float2(h2bits(cq.z));
                            float2 const f3 = __half22float2(h2bits(cq.w));
                            yo.z = f2_to_u32<__half>(f2.x + b1.x, f2.y + b1.y);
                            yo.w = f2_to_u32<__half>(f3.x + b1.z, f3.y + b1.w);
                        }
                    } else {
                        uint4 const ux = __ldg(reinterpret_cast<uint4 const*>(x + off));
                        {
                            float4 const b0 = __ldg(reinterpret_cast<float4 const*>(b + col));
                            float2 const f0 = __half22float2(h2bits(cq.x)), x0f = __half22float2(h2bits(ux.x));
                            float2 const f1 = __half22float2(h2bits(cq.y)), x1f = __half22float2(h2bits(ux.y));
                            yo.x = f2_to_u32<__half>(x0f.x + f0.x + b0.x, x0f.y + f0.y + b0.y);
                            yo.y = f2_to_u32<__half>(x1f.x + f1.x + b0.z, x1f.y + f1.y + b0.w);
                        }
                        {
                            float4 const b1 = __ldg(reinterpret_cast<float4 const*>(b + col + 4));
                            float2 const f2 = __half22float2(h2bits(cq.z)), x2f = __half22float2(h2bits(ux.z));
                            float2 const f3 = __half22float2(h2bits(cq.w)), x3f = __half22float2(h2bits(ux.w));
                            yo.z = f2_to_u32<__half>(x2f.x + f2.x + b1.x, x2f.y + f2.y + b1.y);
                            yo.w = f2_to_u32<__half>(x3f.x + f3.x + b1.z, x3f.y + f3.y + b1.w);
                        }
                    }
                    *reinterpret_cast<uint4*>(y + off) = yo;
                }
            };

            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                int const gy = y0 + wm * 2 + m;
                ep_store(gy, x0 + g_row,     quad_transpose_4x4(z0[m][nh*4+0], z0[m][nh*4+1], z0[m][nh*4+2], z0[m][nh*4+3], t4));
                ep_store(gy, x0 + g_row + 8, quad_transpose_4x4(z1[m][nh*4+0], z1[m][nh*4+1], z1[m][nh*4+2], z1[m][nh*4+3], t4));
            }
            asm volatile("" ::: "memory");
        }
    } else {
        float z[2][8][4] = {};

        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int s = 0; s < 9; ++s) {
                cp_async_wait<1>();
                __syncthreads();
                if (s + 2 < 9) stage_wt(g, s + 2);
                else if (g < 3) stage_wt(g + 1, s + 2 - 9);
                if (s == 4 && g < 3) stage_input(g + 1);
                cp_async_commit();
                if constexpr (MODE == 2) {
                    if (g == 0 && s == 0) { conv3x3_activate_patch<__nv_bfloat16>(sm.patch[0]); __syncthreads(); }
                    if (s == 6 && g < 3)  { conv3x3_activate_patch<__nv_bfloat16>(sm.patch[(g + 1) & 1]); }
                }
                int const ky = s / 3, kx = s - ky * 3;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    unsigned a[2][4];
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        int const r = (wm * 2 + m + ky) * 18 + (lane & 15) + kx;
                        int const c = swz32_v2(r, k * 2 + (lane >> 4));
                        ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], &sm.patch[g & 1][r][c * 8]);
                    }
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        unsigned v[4];
                        int const r = wn * 64 + n * 16 + (lane & 7) + ((lane >> 4) * 8);
                        int const c = swz32_v2(r, k * 2 + ((lane >> 3) & 1));
                        ldmatrix_x4(v[0], v[1], v[2], v[3], &sm.weights[s % 3][r][c * 8]);
                        #pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            auto& dA = z[m][n * 2 + 0];
                            auto& dB = z[m][n * 2 + 1];
                            mma_m16n8k16_act_f32<__nv_bfloat16>(dA[0], dA[1], dA[2], dA[3], a[m][0], a[m][1], a[m][2], a[m][3], v[0], v[1], dA[0], dA[1], dA[2], dA[3]);
                            mma_m16n8k16_act_f32<__nv_bfloat16>(dB[0], dB[1], dB[2], dB[3], a[m][0], a[m][1], a[m][2], a[m][3], v[2], v[3], dB[0], dB[1], dB[2], dB[3]);
                        }
                    }
                }
            }
        }
        cp_async_wait<0>();

        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            int const col = wn * 64 + nh * 32 + t4 * 8;

            auto ep_row = [&](int gy, int gx, float e0, float e1, float e2, float e3,
                              float o0, float o1, float o2, float o3) FR_ANY_LAMBDA_INLINE {
                uint4 const qe = quad_transpose_4x4(__float_as_uint(e0), __float_as_uint(e1), __float_as_uint(e2), __float_as_uint(e3), t4);
                uint4 const qo = quad_transpose_4x4(__float_as_uint(o0), __float_as_uint(o1), __float_as_uint(o2), __float_as_uint(o3), t4);
                if (gy < H && gx < W) {
                    size_t const off = (static_cast<size_t>(gy) * W + gx) * 128u + col;
                    uint4 yo;
                    if constexpr (MODE == 0) {
                        {
                            float4 const b0 = __ldg(reinterpret_cast<float4 const*>(b + col));
                            yo.x = f2_to_u32<__nv_bfloat16>(__uint_as_float(qe.x) + b0.x, __uint_as_float(qo.x) + b0.y);
                            yo.y = f2_to_u32<__nv_bfloat16>(__uint_as_float(qe.y) + b0.z, __uint_as_float(qo.y) + b0.w);
                        }
                        {
                            float4 const b1 = __ldg(reinterpret_cast<float4 const*>(b + col + 4));
                            yo.z = f2_to_u32<__nv_bfloat16>(__uint_as_float(qe.z) + b1.x, __uint_as_float(qo.z) + b1.y);
                            yo.w = f2_to_u32<__nv_bfloat16>(__uint_as_float(qe.w) + b1.z, __uint_as_float(qo.w) + b1.w);
                        }
                    } else {
                        uint4 const ux = __ldg(reinterpret_cast<uint4 const*>(x + off));
                        {
                            float4 const b0 = __ldg(reinterpret_cast<float4 const*>(b + col));
                            float2 const x0f = u32_to_f2<__nv_bfloat16>(ux.x);
                            float2 const x1f = u32_to_f2<__nv_bfloat16>(ux.y);
                            yo.x = f2_to_u32<__nv_bfloat16>(x0f.x + __uint_as_float(qe.x) + b0.x, x0f.y + __uint_as_float(qo.x) + b0.y);
                            yo.y = f2_to_u32<__nv_bfloat16>(x1f.x + __uint_as_float(qe.y) + b0.z, x1f.y + __uint_as_float(qo.y) + b0.w);
                        }
                        {
                            float4 const b1 = __ldg(reinterpret_cast<float4 const*>(b + col + 4));
                            float2 const x2f = u32_to_f2<__nv_bfloat16>(ux.z);
                            float2 const x3f = u32_to_f2<__nv_bfloat16>(ux.w);
                            yo.z = f2_to_u32<__nv_bfloat16>(x2f.x + __uint_as_float(qe.z) + b1.x, x2f.y + __uint_as_float(qo.z) + b1.y);
                            yo.w = f2_to_u32<__nv_bfloat16>(x3f.x + __uint_as_float(qe.w) + b1.z, x3f.y + __uint_as_float(qo.w) + b1.w);
                        }
                    }
                    *reinterpret_cast<uint4*>(y + off) = yo;
                }
            };

            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                int const gy = y0 + wm * 2 + m;
                ep_row(gy, x0 + g_row,
                       z[m][nh*4+0][0], z[m][nh*4+1][0], z[m][nh*4+2][0], z[m][nh*4+3][0],
                       z[m][nh*4+0][1], z[m][nh*4+1][1], z[m][nh*4+2][1], z[m][nh*4+3][1]);
                ep_row(gy, x0 + g_row + 8,
                       z[m][nh*4+0][2], z[m][nh*4+1][2], z[m][nh*4+2][2], z[m][nh*4+3][2],
                       z[m][nh*4+0][3], z[m][nh*4+1][3], z[m][nh*4+2][3], z[m][nh*4+3][3]);
            }
            asm volatile("" ::: "memory");
        }
    }
}

// =========================================================================================
// MultiTapReadout: Fused G5 3-Tap Readout + Residual (Replaces 17 ONNX Ops / 10 DRAM Trips!)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(256, 2)
void multi_tap_readout_kernel(
    ActT const* __restrict__ y_state,
    ActT const* __restrict__ z0,
    ActT const* __restrict__ h1,
    ActT const* __restrict__ h2,
    ActT const* __restrict__ u_t,
    ActT const* __restrict__ h13,
    ActT const* __restrict__ W_packed,
    ActT* __restrict__ out,
    int M, float c_u)
{
    extern __shared__ __align__(16) uint8_t sm_raw[];
    ActT (*sm_a)[64][64]  = reinterpret_cast<ActT (*)[64][64]>(sm_raw);           // 16,384 B (swz64)
    ActT (*sm_b)[64][128] = reinterpret_cast<ActT (*)[64][128]>(sm_raw + 16384);  // 32,768 B (swz128) -> 49,152 B!

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const g = lane >> 2, t4 = lane & 3;
    int const m0 = blockIdx.x * 64;
    float const c_h2 = 1.0f - c_u;

    auto stage = [&](int step, int st) FR_ANY_LAMBDA_INLINE {
        int const d = step >> 1, ks = step & 1;
        ActT const* wd = W_packed + static_cast<size_t>(d) * 16384u + static_cast<size_t>(ks * 64) * 128u;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 4, c8 = u & 15;
            cp_async_16(&sm_b[st][r][swz128(r, c8) * 8], wd + static_cast<size_t>(r) * 128u + c8 * 8);
        }
        cp_async_commit();

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 3, c8 = u & 7;
            int const gr = m0 + r;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (gr < M) {
                size_t const off = static_cast<size_t>(gr) * 128u + ks * 64 + c8 * 8;
                if (d == 0) {
                    uint4 const ua = __ldg(reinterpret_cast<uint4 const*>(h1 + off));
                    uint4 const ub = __ldg(reinterpret_cast<uint4 const*>(z0 + off));
                    float2 a = u32_to_f2<ActT>(ua.x), b = u32_to_f2<ActT>(ub.x); val.x = f2_to_u32<ActT>(a.x - b.x, a.y - b.y);
                    a = u32_to_f2<ActT>(ua.y); b = u32_to_f2<ActT>(ub.y);        val.y = f2_to_u32<ActT>(a.x - b.x, a.y - b.y);
                    a = u32_to_f2<ActT>(ua.z); b = u32_to_f2<ActT>(ub.z);        val.z = f2_to_u32<ActT>(a.x - b.x, a.y - b.y);
                    a = u32_to_f2<ActT>(ua.w); b = u32_to_f2<ActT>(ub.w);        val.w = f2_to_u32<ActT>(a.x - b.x, a.y - b.y);
                } else if (d == 1) {
                    uint4 const ua = __ldg(reinterpret_cast<uint4 const*>(h2 + off));
                    uint4 const uu = __ldg(reinterpret_cast<uint4 const*>(u_t + off));
                    uint4 const uz = __ldg(reinterpret_cast<uint4 const*>(z0 + off));
                    float2 a = u32_to_f2<ActT>(ua.x), u2 = u32_to_f2<ActT>(uu.x), z = u32_to_f2<ActT>(uz.x);
                    val.x = f2_to_u32<ActT>(fmaf(c_h2, a.x, fmaf(c_u, u2.x, -z.x)), fmaf(c_h2, a.y, fmaf(c_u, u2.y, -z.y)));
                    a = u32_to_f2<ActT>(ua.y); u2 = u32_to_f2<ActT>(uu.y); z = u32_to_f2<ActT>(uz.y);
                    val.y = f2_to_u32<ActT>(fmaf(c_h2, a.x, fmaf(c_u, u2.x, -z.x)), fmaf(c_h2, a.y, fmaf(c_u, u2.y, -z.y)));
                    a = u32_to_f2<ActT>(ua.z); u2 = u32_to_f2<ActT>(uu.z); z = u32_to_f2<ActT>(uz.z);
                    val.z = f2_to_u32<ActT>(fmaf(c_h2, a.x, fmaf(c_u, u2.x, -z.x)), fmaf(c_h2, a.y, fmaf(c_u, u2.y, -z.y)));
                    a = u32_to_f2<ActT>(ua.w); u2 = u32_to_f2<ActT>(uu.w); z = u32_to_f2<ActT>(uz.w);
                    val.w = f2_to_u32<ActT>(fmaf(c_h2, a.x, fmaf(c_u, u2.x, -z.x)), fmaf(c_h2, a.y, fmaf(c_u, u2.y, -z.y)));
                } else {
                    uint4 const ua = __ldg(reinterpret_cast<uint4 const*>(h13 + off));
                    uint4 const ub = __ldg(reinterpret_cast<uint4 const*>(u_t + off));
                    float2 a = u32_to_f2<ActT>(ua.x), b = u32_to_f2<ActT>(ub.x); val.x = f2_to_u32<ActT>(a.x - b.x, a.y - b.y);
                    a = u32_to_f2<ActT>(ua.y); b = u32_to_f2<ActT>(ub.y);        val.y = f2_to_u32<ActT>(a.x - b.x, a.y - b.y);
                    a = u32_to_f2<ActT>(ua.z); b = u32_to_f2<ActT>(ub.z);        val.z = f2_to_u32<ActT>(a.x - b.x, a.y - b.y);
                    a = u32_to_f2<ActT>(ua.w); b = u32_to_f2<ActT>(ub.w);        val.w = f2_to_u32<ActT>(a.x - b.x, a.y - b.y);
                }
            }
            *reinterpret_cast<uint4*>(&sm_a[st][r][swz64(r, c8) * 8]) = val;
        }
    };

    stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    float acc[8][4] = {};
    int const ar = wm * 16 + (lane & 15);
    #pragma unroll 1
    for (int step = 0; step < 6; ++step) {
        int const cur = step & 1;
        if (step + 1 < 6) stage(step + 1, cur ^ 1);

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ac8 = kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur][ar][swz64(ar, ac8) * 8]);
            int const vr = kh * 16 + (lane & 15);
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const vc8 = swz128(vr, wn * 8 + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm_b[cur][vr][vc8 * 8]);
                auto& rA = acc[nj2 * 2 + 0];
                auto& rB = acc[nj2 * 2 + 1];
                mma_m16n8k16_act_f32<ActT>(rA[0], rA[1], rA[2], rA[3], a0, a1, a2, a3, b0, b1, rA[0], rA[1], rA[2], rA[3]);
                mma_m16n8k16_act_f32<ActT>(rB[0], rB[1], rB[2], rB[3], a0, a1, a2, a3, b2, b3, rB[0], rB[1], rB[2], rB[3]);
            }
        }
        if (step + 1 < 6) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    int const r0_w = wm * 16 + g;
    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        int const col = wn * 64 + nh * 32 + t4 * 8;
        auto ep_row = [&](int r_loc, float e0, float e1, float e2, float e3,
                          float o0, float o1, float o2, float o3) FR_ANY_LAMBDA_INLINE {
            uint4 const qe = quad_transpose_4x4(__float_as_uint(e0), __float_as_uint(e1), __float_as_uint(e2), __float_as_uint(e3), t4);
            uint4 const qo = quad_transpose_4x4(__float_as_uint(o0), __float_as_uint(o1), __float_as_uint(o2), __float_as_uint(o3), t4);
            int const gr = m0 + r_loc;
            if (gr < M) {
                size_t const off = static_cast<size_t>(gr) * 128u + col;
                uint4 const uy = __ldg(reinterpret_cast<uint4 const*>(y_state + off));
                float2 const y0f = u32_to_f2<ActT>(uy.x), y1f = u32_to_f2<ActT>(uy.y);
                float2 const y2f = u32_to_f2<ActT>(uy.z), y3f = u32_to_f2<ActT>(uy.w);
                uint4 yo;
                yo.x = f2_to_u32<ActT>(y0f.x + __uint_as_float(qe.x), y0f.y + __uint_as_float(qo.x));
                yo.y = f2_to_u32<ActT>(y1f.x + __uint_as_float(qe.y), y1f.y + __uint_as_float(qo.y));
                yo.z = f2_to_u32<ActT>(y2f.x + __uint_as_float(qe.z), y2f.y + __uint_as_float(qo.z));
                yo.w = f2_to_u32<ActT>(y3f.x + __uint_as_float(qe.w), y3f.y + __uint_as_float(qo.w));
                *reinterpret_cast<uint4*>(out + off) = yo;
            }
        };
        ep_row(r0_w,     acc[nh*4+0][0], acc[nh*4+1][0], acc[nh*4+2][0], acc[nh*4+3][0],
                         acc[nh*4+0][1], acc[nh*4+1][1], acc[nh*4+2][1], acc[nh*4+3][1]);
        ep_row(r0_w + 8, acc[nh*4+0][2], acc[nh*4+1][2], acc[nh*4+2][2], acc[nh*4+3][2],
                         acc[nh*4+0][3], acc[nh*4+1][3], acc[nh*4+2][3], acc[nh*4+3][3]);
    }
}

// =========================================================================================
// Host Dispatch Wrappers (checked SMEM attributes + explicit template instantiations)
// =========================================================================================

static constexpr int SM1_BYTES   = (128 * 128 + 2 * 64 * 64) * 2;    // 49,152 B (48 KiB)
static constexpr int SM3_BYTES   = (64 * 128 + 2 * 64 * 64) * 2;     // 32,768 B (32 KiB)
static constexpr int SM4_BYTES   = static_cast<int>(sizeof(K4Smem)); // 49,152 B (48 KiB)
static constexpr int SM_SIX_BYTES = (2 * 64 * 64 + 2 * 64 * 128) * 2; // 49,152 B (48 KiB)
static constexpr int SM_CONV_BYTES = static_cast<int>(sizeof(Conv3x3Smem<__half>)); // 47,616 B

bool init_fast_smem_attrs() noexcept {
    bool ok = true;
    auto set_smem = [&](auto fn, int bytes) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) ok = false;
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    auto set_carve = [&](auto fn) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set_smem(k1_ln_qkvg_band<__nv_bfloat16>, SM1_BYTES);
    set_smem(k1_ln_qkvg_band<__half>,        SM1_BYTES);
    set_smem(k3_proj_ln2_fc1_ring<__nv_bfloat16, false>, SM3_BYTES);
    set_smem(k3_proj_ln2_fc1_ring<__half,        false>, SM3_BYTES);
    set_smem(k3_proj_ln2_fc1_ring<__nv_bfloat16, true>,  SM3_BYTES);
    set_smem(k3_proj_ln2_fc1_ring<__half,        true>,  SM3_BYTES);
    set_smem(k_standalone_ln_fc1_band<__nv_bfloat16>,    SM3_BYTES);
    set_smem(k_standalone_ln_fc1_band<__half>,           SM3_BYTES);
    set_smem(k4_spatial_dw_fc2_res_band<__nv_bfloat16>,  SM4_BYTES);
    set_smem(k4_spatial_dw_fc2_res_band<__half>,         SM4_BYTES);
    set_smem(six_dense_add_kernel<__nv_bfloat16, 6>,     SM_SIX_BYTES);
    set_smem(six_dense_add_kernel<__nv_bfloat16, 7>,     SM_SIX_BYTES);
    set_smem(six_dense_add_kernel<__half, 6>,            SM_SIX_BYTES);
    set_smem(six_dense_add_kernel<__half, 7>,            SM_SIX_BYTES);
    set_carve(k2b_far_w32_gated<2, 0,  true>);
    set_carve(k2b_far_w32_gated<2, 16, true>);
    set_carve(k2b_far_w32_gated<3, 0,  true>);
    set_carve(k2b_far_w32_gated<3, 16, true>);
    set_smem(conv3x3_res_kernel<__half, 0>,        SM_CONV_BYTES);
    set_smem(conv3x3_res_kernel<__half, 1>,        SM_CONV_BYTES);
    set_smem(conv3x3_res_kernel<__half, 2>,        SM_CONV_BYTES);
    set_smem(conv3x3_res_kernel<__nv_bfloat16, 0>, SM_CONV_BYTES);
    set_smem(conv3x3_res_kernel<__nv_bfloat16, 1>, SM_CONV_BYTES);
    set_smem(conv3x3_res_kernel<__nv_bfloat16, 2>, SM_CONV_BYTES);
    set_smem(multi_tap_readout_kernel<__half>,        SM_SIX_BYTES);
    set_smem(multi_tap_readout_kernel<__nv_bfloat16>, SM_SIX_BYTES);
    return ok;
}

template <typename ActT>
void launch_k1_ln_qkvg(
    ActT const* X_full, float const* ln_w, float const* ln_b,
    __half const* W_qkvg, float const* B_qkvg, __half* QKVG_band,
    int p0_tok, int M_band, cudaStream_t stream) noexcept {
    k1_ln_qkvg_band<ActT><<<(M_band + 127) / 128, 256, SM1_BYTES, stream>>>(
        X_full, ln_w, ln_b, W_qkvg, B_qkvg, QKVG_band, p0_tok, M_band);
}
template void launch_k1_ln_qkvg<__half>(__half const*, float const*, float const*, __half const*, float const*, __half*, int, int, cudaStream_t) noexcept;
template void launch_k1_ln_qkvg<__nv_bfloat16>(__nv_bfloat16 const*, float const*, float const*, __half const*, float const*, __half*, int, int, cudaStream_t) noexcept;

void launch_near_disp(
    int n_near, int nsh, int half_qk,
    __half const* qkvg, __half const* pq, __half const* pk,
    __half* out, int H, int W, int wy0, int nwin, int p0, int o_mask, cudaStream_t s) noexcept {
    if (half_qk) {
        if (n_near == 1) {
            int const g = (nwin + 1) >> 1;
            if (nsh == 0) k2a_near_compact_gated<1, 0, true,  true><<<dim3(g, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
            else          k2a_near_compact_gated<1, 4, true,  true><<<dim3(g, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        } else if (n_near == 2) {
            if (nsh == 0) k2a_near_compact_gated<2, 0, false, true><<<dim3(nwin, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
            else          k2a_near_compact_gated<2, 4, false, true><<<dim3(nwin, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        } else {
            if (nsh == 0) k2a_near_compact_gated<2, 0, false, true><<<dim3(nwin, 2), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
            else          k2a_near_compact_gated<2, 4, false, true><<<dim3(nwin, 2), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        }
    } else {
        if (n_near == 1) {
            int const g = (nwin + 1) >> 1;
            if (nsh == 0) k2a_near_compact_gated<1, 0, true,  false><<<dim3(g, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
            else          k2a_near_compact_gated<1, 4, true,  false><<<dim3(g, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        } else if (n_near == 2) {
            if (nsh == 0) k2a_near_compact_gated<2, 0, false, false><<<dim3(nwin, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
            else          k2a_near_compact_gated<2, 4, false, false><<<dim3(nwin, 1), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        } else {
            if (nsh == 0) k2a_near_compact_gated<2, 0, false, false><<<dim3(nwin, 2), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
            else          k2a_near_compact_gated<2, 4, false, false><<<dim3(nwin, 2), 256, 0, s>>>(qkvg, pq, pk, out, H, W, wy0, nwin, p0, o_mask);
        }
    }
}

void launch_far_disp(
    int nf, int fsh, int half_qk,
    __half const* qkvg, __half const* pq, __half const* pk,
    int4 const* desc, int ntiles, __half* out,
    int H, int W, int p0, int o_mask, cudaStream_t s) noexcept {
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

template <typename ActT, bool HAS_IET_FAR>
void launch_k3_proj_ln2_fc1(
    __half const* O_ring, __half const* O_far_iet, __half const* QKVG_full,
    ActT const* X_full, __half const* W_proj, float const* B_proj,
    float const* ln2_w, float const* ln2_b, __half const* W_fc1, float const* B_fc1,
    float const* lng_w, float const* lng_b,
    ActT* Z_inner, __half* A_inner, __half* GN_proj,
    int H, int W, int proj_r0, int M_proj, int inner_off_tok, int M_ffn,
    int o_ring_mask, int n_near, cudaStream_t stream) noexcept {
    k3_proj_ln2_fc1_ring<ActT, HAS_IET_FAR><<<(M_proj + 63) / 64, 256, SM3_BYTES, stream>>>(
        O_ring, O_far_iet, QKVG_full, X_full, W_proj, B_proj, ln2_w, ln2_b, W_fc1, B_fc1, lng_w, lng_b,
        Z_inner, A_inner, GN_proj, H, W, proj_r0, M_proj, inner_off_tok, M_ffn, o_ring_mask, n_near);
}
template void launch_k3_proj_ln2_fc1<__half, false>(__half const*, __half const*, __half const*, __half const*, __half const*, float const*, float const*, float const*, __half const*, float const*, float const*, float const*, __half*, __half*, __half*, int, int, int, int, int, int, int, int, cudaStream_t) noexcept;
template void launch_k3_proj_ln2_fc1<__nv_bfloat16, false>(__half const*, __half const*, __half const*, __nv_bfloat16 const*, __half const*, float const*, float const*, float const*, __half const*, float const*, float const*, float const*, __nv_bfloat16*, __half*, __half*, int, int, int, int, int, int, int, int, cudaStream_t) noexcept;
template void launch_k3_proj_ln2_fc1<__half, true>(__half const*, __half const*, __half const*, __half const*, __half const*, float const*, float const*, float const*, __half const*, float const*, float const*, float const*, __half*, __half*, __half*, int, int, int, int, int, int, int, int, cudaStream_t) noexcept;
template void launch_k3_proj_ln2_fc1<__nv_bfloat16, true>(__half const*, __half const*, __half const*, __nv_bfloat16 const*, __half const*, float const*, float const*, float const*, __half const*, float const*, float const*, float const*, __nv_bfloat16*, __half*, __half*, int, int, int, int, int, int, int, int, cudaStream_t) noexcept;

template <typename ActT>
void launch_k_standalone_ln_fc1(
    ActT const* X_full, float const* ln_w, float const* ln_b,
    __half const* W_fc1, float const* B_fc1, float const* lng_w, float const* lng_b,
    __half* A_inner, __half* GN_proj,
    int proj_r0_tok, int M_proj, int inner_off_tok, int M_ffn, cudaStream_t stream) noexcept {
    k_standalone_ln_fc1_band<ActT><<<(M_proj + 63) / 64, 256, SM3_BYTES, stream>>>(
        X_full, ln_w, ln_b, W_fc1, B_fc1, lng_w, lng_b, A_inner, GN_proj,
        proj_r0_tok, M_proj, inner_off_tok, M_ffn);
}
template void launch_k_standalone_ln_fc1<__half>(__half const*, float const*, float const*, __half const*, float const*, float const*, float const*, __half*, __half*, int, int, int, int, cudaStream_t) noexcept;
template void launch_k_standalone_ln_fc1<__nv_bfloat16>(__nv_bfloat16 const*, float const*, float const*, __half const*, float const*, float const*, float const*, __half*, __half*, int, int, int, int, cudaStream_t) noexcept;

template <typename ActT>
void launch_k4_spatial_dw_fc2_res(
    __half const* A_inner, __half const* GN_proj, ActT const* Z_inner,
    float const* dw_w, float const* dw_b, __half const* W_fc2, float const* B_fc2,
    ActT* Y_full, int H, int W, int ffn_r0, int ffn_r1, int proj_r0, int proj_r1,
    cudaStream_t stream) noexcept {
    k4_spatial_dw_fc2_res_band<ActT><<<dim3((W + 15) / 16, ((ffn_r1 - ffn_r0) + 7) / 8), 256, SM4_BYTES, stream>>>(
        A_inner, GN_proj, Z_inner, dw_w, dw_b, W_fc2, B_fc2, Y_full, H, W, ffn_r0, ffn_r1, proj_r0, proj_r1);
}
template void launch_k4_spatial_dw_fc2_res<__half>(__half const*, __half const*, __half const*, float const*, float const*, __half const*, float const*, __half*, int, int, int, int, int, int, cudaStream_t) noexcept;
template void launch_k4_spatial_dw_fc2_res<__nv_bfloat16>(__half const*, __half const*, __nv_bfloat16 const*, float const*, float const*, __half const*, float const*, __nv_bfloat16*, int, int, int, int, int, int, cudaStream_t) noexcept;

template <typename ActT>
void launch_six_dense_add(
    int depth, ActT const* const* taps, ActT const* x_res, ActT const* W_dense,
    float const* B_dense, ActT* out, int M, cudaStream_t stream) noexcept {
    dim3 const grid((M + 63) / 64, 1, 1);
    if (depth == 6) {
        six_dense_add_kernel<ActT, 6><<<grid, 256, SM_SIX_BYTES, stream>>>(
            taps[0], taps[1], taps[2], taps[3], taps[4], taps[5], taps[5], x_res, W_dense, B_dense, out, M);
    } else {
        six_dense_add_kernel<ActT, 7><<<grid, 256, SM_SIX_BYTES, stream>>>(
            taps[0], taps[1], taps[2], taps[3], taps[4], taps[5], taps[6], x_res, W_dense, B_dense, out, M);
    }
}
template void launch_six_dense_add<__half>(int, __half const* const*, __half const*, __half const*, float const*, __half*, int, cudaStream_t) noexcept;
template void launch_six_dense_add<__nv_bfloat16>(int, __nv_bfloat16 const* const*, __nv_bfloat16 const*, __nv_bfloat16 const*, float const*, __nv_bfloat16*, int, cudaStream_t) noexcept;

template <typename ActT>
void launch_conv3x3_res(
    int mode, ActT const* x, ActT const* w_packed, float const* bias,
    ActT* y, int H, int W, cudaStream_t stream) noexcept {
    dim3 const grid((W + 15) / 16, (H + 7) / 8, 1);
    if (mode == 0)      conv3x3_res_kernel<ActT, 0><<<grid, 256, SM_CONV_BYTES, stream>>>(x, w_packed, bias, y, H, W);
    else if (mode == 1) conv3x3_res_kernel<ActT, 1><<<grid, 256, SM_CONV_BYTES, stream>>>(x, w_packed, bias, y, H, W);
    else                conv3x3_res_kernel<ActT, 2><<<grid, 256, SM_CONV_BYTES, stream>>>(x, w_packed, bias, y, H, W);
}
template void launch_conv3x3_res<__half>(int, __half const*, __half const*, float const*, __half*, int, int, cudaStream_t) noexcept;
template void launch_conv3x3_res<__nv_bfloat16>(int, __nv_bfloat16 const*, __nv_bfloat16 const*, float const*, __nv_bfloat16*, int, int, cudaStream_t) noexcept;

template <typename ActT>
void launch_multi_tap_readout(
    ActT const* y_state, ActT const* z0, ActT const* h1, ActT const* h2,
    ActT const* u_t, ActT const* h13, ActT const* W_packed,
    ActT* out, int M, float c_u, cudaStream_t stream) noexcept {
    dim3 const grid((M + 63) / 64, 1, 1);
    multi_tap_readout_kernel<ActT><<<grid, 256, SM_SIX_BYTES, stream>>>(
        y_state, z0, h1, h2, u_t, h13, W_packed, out, M, c_u);
}
template void launch_multi_tap_readout<__half>(__half const*, __half const*, __half const*, __half const*, __half const*, __half const*, __half const*, __half*, int, float, cudaStream_t) noexcept;
template void launch_multi_tap_readout<__nv_bfloat16>(__nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, int, float, cudaStream_t) noexcept;

}  // namespace fr_any_v3
