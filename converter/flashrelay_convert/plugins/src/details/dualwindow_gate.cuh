// Gate97: standalone companion to dr10/duo.cuh. Keep the regq packing,
// downstream arithmetic and the original dualwindow control untouched.
// The extra pointers are live only in the input LayerNorm. Limit independent
// rows to reduce pressure at the 64-register / two-CTA occupancy boundary.
#ifndef SIX_GATE97_UNROLL
#define SIX_GATE97_UNROLL 2
#endif
static_assert(SIX_GATE97_UNROLL == 1 || SIX_GATE97_UNROLL == 2 || SIX_GATE97_UNROLL == 4);

__device__ __forceinline__ uint2 merge_gate97(uint2 y, uint2 z, uint2 g) {
    // Same argument order and round-to-half boundary as drft::merge128.
    __half2 const lo = __hfma2(h2bits(z.x), h2bits(g.x), h2bits(y.x));
    __half2 const hi = __hfma2(h2bits(z.y), h2bits(g.y), h2bits(y.y));
    return make_uint2(*reinterpret_cast<unsigned const*>(&lo),
                      *reinterpret_cast<unsigned const*>(&hi));
}

__global__ __launch_bounds__(512, fr_w8::PanelBlocks)
void dualwindow_gate(
    __half const* __restrict__ Y,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half* __restrict__ OUT,
    __half const* __restrict__ pq, __half const* __restrict__ pk, __half* __restrict__ out,
    __half const* __restrict__ Z, __half const* __restrict__ gate,
    __half* __restrict__ X_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int M=288*288, N_OUT=448, NT=5;
    constexpr bool FULL_TILE=true, DO_GELU=false;
    // 16 x 8 spatial footprint, two 8x8 windows.
    int const base=(blockIdx.x/18)*8*288+(blockIdx.x%18)*16;
    auto token=[&](int r) FR_LAMBDA_INLINE {
        return base+((r>>3)&7)*288+((r>>3)&8)+(r&7);
    };
    extern __shared__ char sm_raw[];
    // Split Y by reduction half so the existing NT-1 midpoint barrier
    // releases the first 16 KiB for K while V still consumes the second.
    __half (*smY)[128][64] = reinterpret_cast<__half (*)[128][64]>(sm_raw);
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
        uint2 const gate_lo = __ldg(reinterpret_cast<uint2 const*>(gate) + j);
        uint2 const gate_hi = __ldg(reinterpret_cast<uint2 const*>(gate) + j + 16);
        uint2 const lw_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j);
        uint2 const lb_u0 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j);
        uint2 const lw_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_w) + j + 16);
        uint2 const lb_u1 = __ldg(reinterpret_cast<uint2 const*>(ln_b) + j + 16);
        float2 const lw0 = __half22float2(h2bits(lw_u0.x)), lw1 = __half22float2(h2bits(lw_u0.y));
        float2 const lb0 = __half22float2(h2bits(lb_u0.x)), lb1 = __half22float2(h2bits(lb_u0.y));
        float2 const lw2 = __half22float2(h2bits(lw_u1.x)), lw3 = __half22float2(h2bits(lw_u1.y));
        float2 const lb2 = __half22float2(h2bits(lb_u1.x)), lb3 = __half22float2(h2bits(lb_u1.y));
#if SIX_GATE97_UNROLL == 1
        #pragma unroll 1
#elif SIX_GATE97_UNROLL == 2
        #pragma unroll 2
#else
        #pragma unroll 4
#endif
        for (int ri = 0; ri < 4; ++ri) {
            int const r = warp * 8 + ri * 2 + hw;
            int const gr = token(r);
            float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
            if (FULL_TILE || gr < M) {
                // token() maps the two adjacent windows, not a linear CTA.
                // A half-warp owns one pixel: j and j+16 each address 4 channels.
                int const u = gr * 32 + j;
                auto const* yp = reinterpret_cast<uint2 const*>(Y) + u;
                auto const* zp = reinterpret_cast<uint2 const*>(Z) + u;
                auto* xp = reinterpret_cast<uint2*>(X_out) + u;
                uint2 const xu0 = merge_gate97(__ldg(yp), __ldg(zp), gate_lo);
                uint2 const xu1 = merge_gate97(__ldg(yp + 16), __ldg(zp + 16), gate_hi);
                xp[0] = xu0;
                xp[16] = xu1;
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
            int const y_col = swz64(r, j >> 1) * 8 + (j & 1) * 4;
            *reinterpret_cast<uint2*>(&smY[0][r][y_col]) = y_u0;

            uint2 y_u1;
            reinterpret_cast<__half2*>(&y_u1)[0] = __floats2half2_rn(fmaf(e0 * inv, lw2.x, lb2.x), fmaf(e1 * inv, lw2.y, lb2.y));
            reinterpret_cast<__half2*>(&y_u1)[1] = __floats2half2_rn(fmaf(e2 * inv, lw3.x, lb3.x), fmaf(e3 * inv, lw3.y, lb3.y));
            *reinterpret_cast<uint2*>(&smY[1][r][y_col]) = y_u1;
        }
    }
    cp_async_wait<1>();
    __syncthreads();
    int const group = lane >> 2;
    int const t4 = lane & 3;
    int const gr0 = token(wm * 16 + group);
    int const gr1 = gr0 + 288;

    auto load_w = [&](int nt_idx, int ks, int st) FR_LAMBDA_INLINE {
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

    auto sm_k = reinterpret_cast<__half (*)[64][32]>(sm_raw);
    auto sm_v = sm_k + 4;
    int const lhead = (wm >> 2) * 2 + wn;
    int const m_base = (wm & 3) * 16;
    int const r0 = m_base + group, r1 = r0 + 8;
    int const col = swz32_ng(r0, t4) * 8;  // repeats at r0 + 8
    unsigned q_reg[2][4];
    uint4 saved_k0, saved_k1;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        unsigned acc0[4] = {0u, 0u, 0u, 0u};
        unsigned acc1[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15);
            int const ac8 = kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[0][ar][swz64(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                constexpr bool USE_CONTIG_B = true;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                constexpr bool USE_CONTIG_B = (N_OUT == 448);
#else
                constexpr bool USE_CONTIG_B = false;
#endif
                if constexpr (USE_CONTIG_B) {
                    int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                    int const bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[nj2*2+0], acc1[nj2*2+0]);
                    mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
                } else {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[0][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[nj2*2+0], acc1[nj2*2+0]);
                    mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
                }
            }
        }
        cp_async_wait<0>();
        __syncthreads();
        if (nt + 1 < NT) load_w(nt + 1, 0, 0);
        else {
            // No warp reads smY[0] again after this barrier.
            *reinterpret_cast<uint4*>(&sm_k[lhead][r0][col]) = saved_k0;
            *reinterpret_cast<uint4*>(&sm_k[lhead][r1][col]) = saved_k1;
        }

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ar = wm * 16 + (lane & 15);
            int const ac8 = kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &smY[1][ar][swz64(ar, ac8) * 8]);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1200)
                constexpr bool USE_CONTIG_B = true;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                constexpr bool USE_CONTIG_B = (N_OUT == 448);
#else
                constexpr bool USE_CONTIG_B = false;
#endif
                if constexpr (USE_CONTIG_B) {
                    int const br = wn * 32 + nj2 * 16 + ((lane & 7) | ((lane >> 1) & 8));
                    int const bc8 = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b1, acc0[nj2*2+0], acc1[nj2*2+0]);
                    mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b2, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
                } else {
                    int const br = wn * 32 + nj2 * 16 + (lane & 15);
                    int const bc8 = kh * 2 + (lane >> 4);
                    ldmatrix_x4(b0, b1, b2, b3, &smB[1][br][swz64(br, bc8) * 8]);
                    mma_m16n8k16_f16(acc0[nj2*2+0], acc1[nj2*2+0], a0, a1, a2, a3, b0, b2, acc0[nj2*2+0], acc1[nj2*2+0]);
                    mma_m16n8k16_f16(acc0[nj2*2+1], acc1[nj2*2+1], a0, a1, a2, a3, b1, b3, acc0[nj2*2+1], acc1[nj2*2+1]);
                }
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

        if (nt == 2) {
            // The new panel yields Q[8*j+2*t4 : +2] in accumulator j=0..2.
            // All lanes now own one pair of the far V[16:24] stripe.
            q_reg[0][0] = acc0[0]; q_reg[0][1] = acc1[0];
            q_reg[0][2] = acc0[1]; q_reg[0][3] = acc1[1];
            q_reg[1][0] = acc0[2]; q_reg[1][1] = acc1[2];
            int const vc = 256 + 32 * wn + 16 + 2 * t4;
            *reinterpret_cast<unsigned*>(OUT + vg_off_packed(M, gr0, vc)) = acc0[3];
            *reinterpret_cast<unsigned*>(OUT + vg_off_packed(M, gr1, vc)) = acc1[3];
        } else {
            uint4 const v0 = make_uint4(acc0[0],acc0[1],acc0[2],acc0[3]);
            uint4 const v1 = make_uint4(acc1[0],acc1[1],acc1[2],acc1[3]);
            if (nt < 4 && t4 == 3) {
                int const vc = 256 + 32 * wn + 8 * nt;
                st_u4_cs(OUT + vg_off_packed(M, gr0, vc), v0);
                st_u4_cs(OUT + vg_off_packed(M, gr1, vc), v1);
            }
            if (nt < 2) {
                if (t4 != 3) {
                    int const qc = nt * 96 + (2 + wn) * 24 + 8 * t4;
                    st_u4_cs(OUT + qk_off_packed(gr0, qc), v0);
                    st_u4_cs(OUT + qk_off_packed(gr1, qc), v1);
                }
            } else if (nt == 3) {
                saved_k0 = t4 == 3 ? __ldg(reinterpret_cast<uint4 const*>(pk + (wn * 64 + r0) * 8)) : v0;
                saved_k1 = t4 == 3 ? __ldg(reinterpret_cast<uint4 const*>(pk + (wn * 64 + r1) * 8)) : v1;
            } else {
                // All final high-half Y reads must finish before V aliases them.
                __syncthreads();
                *reinterpret_cast<uint4*>(&sm_v[lhead][r0][col]) = v0;
                *reinterpret_cast<uint4*>(&sm_v[lhead][r1][col]) = v1;
            }
        }
        if (nt + 1 < NT) {
            cp_async_wait<0>();
            __syncthreads();
            load_w(nt + 1, 1, 1);
        }
    }
    // Position is local to each 8x8 window. Each quad reads all eight halves.
    q_reg[1][2] = __ldg(reinterpret_cast<unsigned const*>(pq + (wn * 64 + r0) * 8 + 2 * t4));
    q_reg[1][3] = __ldg(reinterpret_cast<unsigned const*>(pq + (wn * 64 + r1) * 8 + 2 * t4));
    constexpr bool USE_ALIAS=false;
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;
    {
        __half2 sc = __float2half2_rn(LOG2E_INV_SQRT24);
        unsigned sc_u = *reinterpret_cast<unsigned*>(&sc);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh)
            #pragma unroll
            for (int r = 0; r < 4; ++r) q_reg[kh][r] = ngn_mul_f16x2(q_reg[kh][r], sc_u);
    }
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
            int const kc8 = swz32_ng(kr, kh * 2 + ((lane >> 3) & 1));
            ldmatrix_x4(k0, k1, k2, k3, &sm_k[lhead][kr][kc8 * 8]);
            mma_m16n8k16_f16(d0a, d1a, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k0, k1, d0a, d1a);
            mma_m16n8k16_f16(d0b, d1b, q_reg[kh][0], q_reg[kh][1], q_reg[kh][2], q_reg[kh][3], k2, k3, d0b, d1b);
        }
        sh0[nj2 * 2 + 0] = d0a; sh1[nj2 * 2 + 0] = d1a;
        sh0[nj2 * 2 + 1] = d0b; sh1[nj2 * 2 + 1] = d1b;
        m0_h = ngn_max_f16x2(m0_h, ngn_max_f16x2(d0a, d0b));
        m1_h = ngn_max_f16x2(m1_h, ngn_max_f16x2(d1a, d1b));
    }
#if __CUDA_ARCH__ >= 800
    unsigned pm = ngn_max_f16x2(__byte_perm(m0_h, m1_h, 0x5410), __byte_perm(m0_h, m1_h, 0x7632));
    pm = ngn_max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 1));
    pm = ngn_max_f16x2(pm, __shfl_xor_sync(0xffffffffu, pm, 2));
    unsigned const mn0_u = __byte_perm(pm, 0u, 0x1010);
    unsigned const mn1_u = __byte_perm(pm, 0u, 0x3232);
#else
    float2 mf0 = __half22float2(*reinterpret_cast<__half2*>(&m0_h));
    float2 mf1 = __half22float2(*reinterpret_cast<__half2*>(&m1_h));
    float mn0 = fmaxf(mf0.x, mf0.y), mn1 = fmaxf(mf1.x, mf1.y);
    mn0 = fmaxf(mn0, __shfl_xor_sync(0xffffffffu, mn0, 1)); mn0 = fmaxf(mn0, __shfl_xor_sync(0xffffffffu, mn0, 2));
    mn1 = fmaxf(mn1, __shfl_xor_sync(0xffffffffu, mn1, 1)); mn1 = fmaxf(mn1, __shfl_xor_sync(0xffffffffu, mn1, 2));
    __half2 mn0_h2 = __float2half2_rn(mn0), mn1_h2 = __float2half2_rn(mn1);
    unsigned const mn0_u = *reinterpret_cast<unsigned*>(&mn0_h2);
    unsigned const mn1_u = *reinterpret_cast<unsigned*>(&mn1_h2);
#endif
    __half2 sum0_h = __float2half2_rn(0.f), sum1_h = __float2half2_rn(0.f);
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        unsigned a0 = ngn_ex2_f16x2(ngn_sub_f16x2(sh0[kk * 2 + 0], mn0_u));
        unsigned a1 = ngn_ex2_f16x2(ngn_sub_f16x2(sh1[kk * 2 + 0], mn1_u));
        unsigned a2 = ngn_ex2_f16x2(ngn_sub_f16x2(sh0[kk * 2 + 1], mn0_u));
        unsigned a3 = ngn_ex2_f16x2(ngn_sub_f16x2(sh1[kk * 2 + 1], mn1_u));
        sum0_h = __hadd2(sum0_h, __hadd2(*reinterpret_cast<__half2*>(&a0), *reinterpret_cast<__half2*>(&a2)));
        sum1_h = __hadd2(sum1_h, __hadd2(*reinterpret_cast<__half2*>(&a1), *reinterpret_cast<__half2*>(&a3)));
        int const vr = kk * 16 + (lane & 15);
        #pragma unroll
        for (int vj2 = 0; vj2 < 2; ++vj2) {
            unsigned v0, v1, v2, v3;
            int const vc8 = swz32_ng(vr, vj2 * 2 + (lane >> 4));
            ngn_ldmatrix_x4_trans(v0, v1, v2, v3, (USE_ALIAS ? &sm_k[lhead][vr][vc8 * 8] : &sm_v[lhead][vr][vc8 * 8]));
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
    st_u4_cs(out + gr0 * 128 + wn * 32 + t4 * 8, make_uint4(pv0[0],pv0[1],pv0[2],pv0[3]));
    st_u4_cs(out + gr1 * 128 + wn * 32 + t4 * 8, make_uint4(pv1[0],pv1[1],pv1[2],pv1[3]));
#endif
}
