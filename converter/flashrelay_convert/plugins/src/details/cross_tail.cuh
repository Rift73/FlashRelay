// Shared 16x8 crossing tail for G0/G2. Caller owns the already rounded S tile.
#pragma once
template<class Shared>
__device__ __forceinline__ void cross_tail(Shared& sm, uint4 const (&side)[8],
    const h* __restrict__ X,const h* __restrict__ G, const h* __restrict__ OFF,
    const h* __restrict__ W2T_PH, const h* __restrict__ B2_PH,h* __restrict__ B_OUT){
    const int x0=blockIdx.x*16, y0=blockIdx.y*8;
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    constexpr int H=288,W=288,HW9=153;
    // Step 1: Load 17x9 = 153 inputs and compute exact FP32 LN32 into sm.comp.smY[153][128]
    {
        uint2 const qg = reinterpret_cast<uint2 const*>(G)[lane];
        uint2 const qo = reinterpret_cast<uint2 const*>(OFF)[lane];
        float2 const g0 = __half22float2(*reinterpret_cast<__half2 const*>(&qg.x));
        float2 const g1 = __half22float2(*reinterpret_cast<__half2 const*>(&qg.y));
        float2 const o0 = __half22float2(*reinterpret_cast<__half2 const*>(&qo.x));
        float2 const o1 = __half22float2(*reinterpret_cast<__half2 const*>(&qo.y));
        #pragma unroll 4
        for (int idx = warp; idx < HW9; idx += 8) {
            int const hy = idx / 17, hx = idx - hy * 17;
            int const yy = min(y0 + hy, H - 1), xx = min(x0 + hx, W - 1);
            uint2 const qx = __ldg(reinterpret_cast<uint2 const*>(X + static_cast<size_t>(yy * W + xx) * 128) + lane);
            float2 const u = __half22float2(*reinterpret_cast<__half2 const*>(&qx.x));
            float2 const v = __half22float2(*reinterpret_cast<__half2 const*>(&qx.y));
            float s = u.x + u.y + v.x + v.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            float const mean = s * (1.0f / 128.0f);
            float const d0 = u.x - mean, d1 = u.y - mean, d2 = v.x - mean, d3 = v.y - mean;
            float sq = d0*d0 + d1*d1 + d2*d2 + d3*d3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            __half2 const lo = __floats2half2_rn(fmaf(d0 * inv, g0.x, o0.x), fmaf(d1 * inv, g0.y, o0.y));
            __half2 const hi = __floats2half2_rn(fmaf(d2 * inv, g1.x, o1.x), fmaf(d3 * inv, g1.y, o1.y));
            // Conflict-free smY XOR swizzle (8-way -> 1-way)
            reinterpret_cast<uint2*>(sm.comp.smY[idx])[lane ^ ((idx & 7) << 1)] =
                make_uint2(*reinterpret_cast<unsigned const*>(&lo), *reinterpret_cast<unsigned const*>(&hi));
        }
    }
    __syncthreads();

    // Step 2: 8 warps compute 4 phases x 64 rows x 32 cols:
    //   ph = warp >> 1 (0..3), rh = warp & 1 (0 -> rows 0..31, 1 -> rows 32..63)
    //   Phase mapping: ph=0 -> (dy=0,dx=0, w_idx=3), ph=1 -> (0,1, w_idx=2), ph=2 -> (1,0, w_idx=1), ph=3 -> (1,1, w_idx=0)
    int const ph = warp >> 1;
    int const rh = warp & 1;
    int const dy = (ph >> 1) & 1, dx = ph & 1;
    int const w_idx = 3 - ph;

    // Each warp holds 4 M-tiles (16 rows each) x 4 N-tiles (8 cols each) in FP16 acc (matching Triton out_dtype=fp16!)
    unsigned acc[4][4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = 0u;

    // Precompute the 2x16 row indices in smY[153] for ldmatrix!
    int const lane_r = lane & 15;
    int const lane_kh = (lane >> 4) << 3; // 0 or 8 halfs
    int smy_row[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int const r = rh * 64 + mi * 16 + lane_r;
        int const oy = r >> 4, ox = r & 15;
        smy_row[mi] = (oy + dy) * 17 + (ox + dx);
    }

    // 4 K-slices of 32 (4 * 32 * 32 = 4096 halfs = 512 uint4s / 256 threads = 2 uint4s/thread!)
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int const k_off = ks * 32;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u4 = tid + it * 256; // 0..511
            int const p_ld = u4 >> 7;      // 0..3
            int const rem = u4 & 127;
            int const r_w = rem >> 2;      // 0..31
            int const c8 = rem & 3;        // 0..3 (8 halfs each = 32)
            reinterpret_cast<uint4*>(sm.comp.smW[p_ld][r_w])[c8 ^ ((r_w >> 1) & 3)] =
                __ldg(reinterpret_cast<uint4 const*>(W2T_PH + (static_cast<size_t>(p_ld) * 32 + r_w) * 128 + k_off + c8 * 8));
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int const kk = kh * 16;
            unsigned a_frag[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int const yr = smy_row[mi];
                int const yc = (k_off + kk + lane_kh) ^ ((yr & 7) << 3);
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sm.comp.smY[yr][yc]);
            }
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const wr = nj2 * 16 + lane_r;
                int const wc = (kk + lane_kh) ^ (((wr >> 1) & 3) << 3);
                ldmatrix_x4(b0, b1, b2, b3,
                            &sm.comp.smW[w_idx][wr][wc]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_m16n8k16_f16(acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b0, b2, acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1]);
                    mma_m16n8k16_f16(acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b1, b3, acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1]);
                }
            }
        }
        __syncthreads();
    }

    // Step 3: Add phase bias and scatter directly into interleaved sm.smJ[64][128] (4*col + ph)!
    int const g_row = lane >> 2;       // 0..7
    int const g_col = (lane & 3) * 2;  // 0,2,4,6
    float b_lo[4], b_hi[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int const c0 = ni * 8 + g_col;
        b_lo[ni] = __half2float(B2_PH[w_idx * 32 + c0]);
        b_hi[ni] = __half2float(B2_PH[w_idx * 32 + c0 + 1]);
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int const r0 = rh * 64 + mi * 16 + g_row;
        int const r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int const c0 = ni * 8 + g_col;
            float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&acc[mi][ni][0]));
            float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&acc[mi][ni][1]));
            sm.smJ[r0][jc_swz(r0, (c0 + 0) * 4 + ph)] = __float2half_rn(f0.x + b_lo[ni]);
            sm.smJ[r0][jc_swz(r0, (c0 + 1) * 4 + ph)] = __float2half_rn(f0.y + b_hi[ni]);
            sm.smJ[r1][jc_swz(r1, (c0 + 0) * 4 + ph)] = __float2half_rn(f1.x + b_lo[ni]);
            sm.smJ[r1][jc_swz(r1, (c0 + 1) * 4 + ph)] = __float2half_rn(f1.y + b_hi[ni]);
        }
    }
    __syncthreads();

    // Do not change the two independent rounding sites: scatter J, then S+J.

    #pragma unroll
    for(int j=0;j<8;++j){
        int r=tid/16+j*16,c=tid%16;
        int p=((y0+j)*288+x0+tid/16)*16+c;
        uint4 t=reinterpret_cast<const uint4*>(sm.smJ[r])[c^(r&4)];
        if(r&2) t=make_uint4(t.z,t.w,t.x,t.y);
        if(r&1) t=make_uint4(t.y,t.x,t.w,t.z);
        uint4 out;
        #pragma unroll
        for(int i=0;i<4;++i){
            float2 s=__half22float2(reinterpret_cast<const half2*>(&side[j])[i]);
            float2 b=__half22float2(reinterpret_cast<half2*>(&t)[i]);
            reinterpret_cast<half2*>(&out)[i]=__floats2half2_rn(s.x+b.x,s.y+b.y);
        }
        reinterpret_cast<uint4*>(B_OUT)[p]=out;
    }
}
