#include "any_common.cuh"
#include <algorithm>

namespace fr_any_v3 {

// =========================================================================================
// RegionalATD Kernels (strict IEEE)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(512, 1)
void atd_pool_tile_kernel(
    ActT const* __restrict__ x_in,
    ActT const* __restrict__ dk_hat,
    float const* __restrict__ s_pool_ptr,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int H, int W, int th, int tw)
{
    int const pb = th * 32 - H, pr = tw * 32 - W;
    int const tile = blockIdx.x, shalf = blockIdx.y;
    int const slot_base = shalf * 32;
    int const ty = tile / tw, tx = tile - ty * tw;
    int const org_y = ty * 32, org_x = tx * 32;

    constexpr int P = 2, NJ = 4 / P;
    int const t = threadIdx.x & 255, q = threadIdx.x >> 8;
    int const tid = threadIdx.x, warp = t >> 5, lane = tid & 31;
    int const g = lane >> 2, t4 = lane & 3;
    int const w_s = warp >> 2, w_c = warp & 3;
    float const s_pool = __ldg(s_pool_ptr);

    __shared__ __align__(16) ActT sm_dk[32][128];
    extern __shared__ __align__(16) uint8_t atd_raw[];
    auto sm_x = reinterpret_cast<ActT (*)[32][128]>(atd_raw);
    __shared__ __align__(16) ActT sm_wT[P][32][32];
    __shared__ float sm_invn[P][32];
    __shared__ float2 parts[P][256];

    #pragma unroll
    for (int i = tid; i < 32 * 16; i += 256 * P) {
        int const r = i >> 4, c8 = i & 15;
        uint4 v = __ldg(reinterpret_cast<uint4 const*>(dk_hat + (slot_base + r) * 128 + c8 * 8));
        *reinterpret_cast<uint4*>(&sm_dk[r][swz128(r, c8) * 8]) = v;
    }
    __syncthreads();

    float acc[NJ][4] = {};
    float den_r0 = 0.f, den_r1 = 0.f;

    #pragma unroll 1
    for (int base = 0; base < 32; base += P) {
        int const panel = base + q;
        int const tok_base = panel * 32;
        int const tr = t >> 3, tc = t & 7;
        int const ry = org_y + ((tok_base + tr) >> 5), rx = org_x + ((tok_base + tr) & 31);
        int const py = fr_mirror_idx_pad(ry, H, 0, pb), px = fr_mirror_idx_pad(rx, W, 0, pr);
        ActT const* xp = x_in + (static_cast<size_t>(py) * W + px) * 128;
        float sq = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int const c8 = tc * 2 + p;
            uint4 v = __ldg(reinterpret_cast<uint4 const*>(xp + c8 * 8));
            *reinterpret_cast<uint4*>(&sm_x[q][tr][swz128(tr, c8) * 8]) = v;
            unsigned const* vp = reinterpret_cast<unsigned const*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = u32_to_f2<ActT>(vp[k]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        if (tc == 0) sm_invn[q][tr] = 1.0f / fmaxf(sqrtf(sq), 1e-6f);
        __syncthreads();

        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        int const s_off = w_s * 16, t_off = w_c * 8;
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            unsigned a0, a1, a2, a3, b0, b1, b2, b3;
            int const ar = s_off + (lane & 15), ac8 = swz128(ar, k16 * 2 + (lane >> 4));
            ldmatrix_x4(a0, a1, a2, a3, &sm_dk[ar][ac8 * 8]);
            int const br = (t_off & ~15) + (lane & 15), bc8 = swz128(br, k16 * 2 + (lane >> 4));
            ldmatrix_x4(b0, b1, b2, b3, &sm_x[q][br][bc8 * 8]);
            if ((t_off & 8) == 0)
                mma_m16n8k16_act_f32<ActT>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b2, c0, c1, c2, c3);
            else
                mma_m16n8k16_act_f32<ActT>(c0, c1, c2, c3, a0, a1, a2, a3, b1, b3, c0, c1, c2, c3);
        }
        float const in0 = sm_invn[q][t_off + 2 * t4 + 0];
        float const in1 = sm_invn[q][t_off + 2 * t4 + 1];
        float const w00 = __expf(s_pool * (c0 * in0 - 1.0f));
        float const w01 = __expf(s_pool * (c1 * in1 - 1.0f));
        float const w10 = __expf(s_pool * (c2 * in0 - 1.0f));
        float const w11 = __expf(s_pool * (c3 * in1 - 1.0f));
        parts[q][t] = make_float2(w00 + w01, w10 + w11);

        int const r_w0 = s_off + g, r_w1 = s_off + g + 8, lc_w = t_off + 2 * t4;
        *reinterpret_cast<unsigned*>(&sm_wT[q][r_w0][lc_w ^ (((r_w0 >> 1) & 3) << 3)]) = f2_to_u32<ActT>(w00, w01);
        *reinterpret_cast<unsigned*>(&sm_wT[q][r_w1][lc_w ^ (((r_w1 >> 1) & 3) << 3)]) = f2_to_u32<ActT>(w10, w11);
        __syncthreads();

        #pragma unroll
        for (int panelId = 0; panelId < P; ++panelId) {
            if (q == 0) { float2 v = parts[panelId][t]; den_r0 += v.x; den_r1 += v.y; }
            unsigned a[2][4];
            #pragma unroll
            for (int k = 0; k < 2; k++) {
                int row = s_off + (lane & 15), col = (k * 16 + ((lane >> 4) << 3)) ^ (((row >> 1) & 3) << 3);
                ldmatrix_x4(a[k][0], a[k][1], a[k][2], a[k][3], &sm_wT[panelId][row][col]);
            }
            #pragma unroll
            for (int n = 0; n < NJ; n++) {
                unsigned v0, v1, v2, v3;
                int vc8 = swz128(lane, w_c * 4 + q * NJ + n);
                ldmatrix_x4_trans(v0, v1, v2, v3, &sm_x[panelId][lane][vc8 * 8]);
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    auto& r = acc[n];
                    mma_m16n8k16_act_f32<ActT>(r[0], r[1], r[2], r[3], a[k][0], a[k][1], a[k][2], a[k][3], k ? v2 : v0, k ? v3 : v1, r[0], r[1], r[2], r[3]);
                }
            }
        }
        __syncthreads();
    }

    int const s_off = w_s * 16, c_off = w_c * 32;
    #pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
        size_t const b0 = (static_cast<size_t>(tile) * 64 + (slot_base + s_off + g)) * 128 + c_off + (nj + q * NJ) * 8 + 2 * t4;
        size_t const b1 = b0 + 8 * 128;
        num_out[b0 + 0] = acc[nj][0]; num_out[b0 + 1] = acc[nj][1];
        num_out[b1 + 0] = acc[nj][2]; num_out[b1 + 1] = acc[nj][3];
    }

    den_r0 += __shfl_xor_sync(0xffffffffu, den_r0, 1); den_r0 += __shfl_xor_sync(0xffffffffu, den_r0, 2);
    den_r1 += __shfl_xor_sync(0xffffffffu, den_r1, 1); den_r1 += __shfl_xor_sync(0xffffffffu, den_r1, 2);
    __shared__ float sm_den_w[4][32];
    if (q == 0 && t4 == 0) {
        sm_den_w[w_c][s_off + g]     = den_r0;
        sm_den_w[w_c][s_off + g + 8] = den_r1;
    }
    __syncthreads();
    if (tid < 32) {
        float dtot = sm_den_w[0][tid] + sm_den_w[1][tid] + sm_den_w[2][tid] + sm_den_w[3][tid];
        den_out[static_cast<size_t>(tile) * 64 + slot_base + tid] = dtot;
    }
}

template <typename ActT>
__global__ __launch_bounds__(128, 4)
void atd_merge3x3_kernel(
    float const* __restrict__ num_in,
    float const* __restrict__ den_in,
    float const* __restrict__ dv_in,
    ActT* __restrict__ vtab_out,
    int th, int tw)
{
    int const tile = blockIdx.x, slot = blockIdx.y, ch = threadIdx.x;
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
    vtab_out[(static_cast<size_t>(tile) * 64 + slot) * 128 + ch] = f32_to_act<ActT>(val);
}

template <typename ActT>
__global__ __launch_bounds__(128, 2)
void atd_broadcast_kernel(
    ActT const* __restrict__ x_in,
    ActT const* __restrict__ dk_hat,
    ActT const* __restrict__ vtab_in,
    float const* __restrict__ gate_in,
    float const* __restrict__ s_read_ptr,
    ActT* __restrict__ y_out,
    int H, int W, int th, int tw)
{
    int const pb = th * 32 - H, pr = tw * 32 - W;
    int const bid = blockIdx.x, tile = bid >> 4, slab = bid & 15;
    int const ty = tile / tw, tx = tile - ty * tw;
    int const org_y = ty * 32 + slab * 2, org_x = tx * 32;

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const g = lane >> 2, t4 = lane & 3;
    float const s_read = __ldg(s_read_ptr);

    __shared__ __align__(16) ActT sm_x[64][128];
    __shared__ __align__(16) ActT sm_tab[64][128];
    __shared__ float sm_invn[64];
    __shared__ float sm_gate[128];

    sm_gate[tid] = __ldg(gate_in + tid);
    {
        int const tr = tid >> 1, th_lane = tid & 1;
        int const ry = org_y + (tr >> 5), rx = org_x + (tr & 31);
        int const py = fr_mirror_idx_pad(ry, H, 0, pb), px = fr_mirror_idx_pad(rx, W, 0, pr);
        ActT const* xp = x_in + (static_cast<size_t>(py) * W + px) * 128;
        float sq = 0.f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int const c8 = th_lane * 8 + p;
            uint4 v = __ldg(reinterpret_cast<uint4 const*>(xp + c8 * 8));
            *reinterpret_cast<uint4*>(&sm_x[tr][swz128(tr, c8) * 8]) = v;
            unsigned const* vp = reinterpret_cast<unsigned const*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = u32_to_f2<ActT>(vp[k]);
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
            int const ar = tok0 + (lane & 15), br = m16 * 16 + (lane & 15);
            ldmatrix_x4(a0, a1, a2, a3, &sm_x[ar][swz128(ar, k16 * 2 + (lane >> 4)) * 8]);
            ldmatrix_x4(b0, b1, b2, b3, &sm_tab[br][swz128(br, k16 * 2 + (lane >> 4)) * 8]);
            mma_m16n8k16_act_f32<ActT>(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b2, d0a, d1a, d2a, d3a);
            mma_m16n8k16_act_f32<ActT>(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b1, b3, d0b, d1b, d2b, d3b);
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
        l0[i] = __expf(l0[i] - m0); l1[i] = __expf(l1[i] - m1);
        sum0 += l0[i]; sum1 += l1[i];
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    float const inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;

    unsigned r_reg[4][4];
    #pragma unroll
    for (int m16 = 0; m16 < 4; ++m16) {
        r_reg[m16][0] = f2_to_u32<ActT>(l0[m16 * 4 + 0] * inv0, l0[m16 * 4 + 1] * inv0);
        r_reg[m16][1] = f2_to_u32<ActT>(l1[m16 * 4 + 0] * inv1, l1[m16 * 4 + 1] * inv1);
        r_reg[m16][2] = f2_to_u32<ActT>(l0[m16 * 4 + 2] * inv0, l0[m16 * 4 + 3] * inv0);
        r_reg[m16][3] = f2_to_u32<ActT>(l1[m16 * 4 + 2] * inv1, l1[m16 * 4 + 3] * inv1);
    }

    __syncthreads();
    ActT const* vt_base = vtab_in + static_cast<size_t>(tile) * 64 * 128;
    #pragma unroll
    for (int i = tid; i < 64 * 16; i += 128) {
        int const r = i >> 4, c8 = i & 15;
        uint4 v = __ldg(reinterpret_cast<uint4 const*>(vt_base + r * 128 + c8 * 8));
        *reinterpret_cast<uint4*>(&sm_tab[r][swz128(r, c8) * 8]) = v;
    }
    __syncthreads();

    int const tr0 = tok0 + g, tr1 = tr0 + 8;
    #pragma unroll
    for (int cj = 0; cj < 8; ++cj) {
        float o0a = 0.f, o1a = 0.f, o2a = 0.f, o3a = 0.f;
        float o0b = 0.f, o1b = 0.f, o2b = 0.f, o3b = 0.f;
        #pragma unroll
        for (int m16 = 0; m16 < 4; ++m16) {
            unsigned v0, v1, v2, v3;
            int const vr = m16 * 16 + (lane & 15), vc8 = swz128(vr, cj * 2 + (lane >> 4));
            ldmatrix_x4_trans(v0, v1, v2, v3, &sm_tab[vr][vc8 * 8]);
            mma_m16n8k16_act_f32<ActT>(o0a, o1a, o2a, o3a, r_reg[m16][0], r_reg[m16][1], r_reg[m16][2], r_reg[m16][3], v0, v1, o0a, o1a, o2a, o3a);
            mma_m16n8k16_act_f32<ActT>(o0b, o1b, o2b, o3b, r_reg[m16][0], r_reg[m16][1], r_reg[m16][2], r_reg[m16][3], v2, v3, o0b, o1b, o2b, o3b);
        }
        int const c_a = cj * 16 + 2 * t4, c_b = c_a + 8;
        int const s0a = swz128(tr0, cj * 2 + 0) * 8 + 2 * t4;
        int const s1a = swz128(tr1, cj * 2 + 0) * 8 + 2 * t4;
        int const s0b = swz128(tr0, cj * 2 + 1) * 8 + 2 * t4;
        int const s1b = swz128(tr1, cj * 2 + 1) * 8 + 2 * t4;
        float2 const fx0a = u32_to_f2<ActT>(*reinterpret_cast<unsigned const*>(&sm_x[tr0][s0a]));
        float2 const fx1a = u32_to_f2<ActT>(*reinterpret_cast<unsigned const*>(&sm_x[tr1][s1a]));
        float2 const fx0b = u32_to_f2<ActT>(*reinterpret_cast<unsigned const*>(&sm_x[tr0][s0b]));
        float2 const fx1b = u32_to_f2<ActT>(*reinterpret_cast<unsigned const*>(&sm_x[tr1][s1b]));
        float const ga0 = sm_gate[c_a + 0], ga1 = sm_gate[c_a + 1];
        float const gb0 = sm_gate[c_b + 0], gb1 = sm_gate[c_b + 1];
        *reinterpret_cast<unsigned*>(&sm_x[tr0][s0a]) = f2_to_u32<ActT>(fmaf(ga0, o0a, fx0a.x), fmaf(ga1, o1a, fx0a.y));
        *reinterpret_cast<unsigned*>(&sm_x[tr0][s0b]) = f2_to_u32<ActT>(fmaf(gb0, o0b, fx0b.x), fmaf(gb1, o1b, fx0b.y));
        *reinterpret_cast<unsigned*>(&sm_x[tr1][s1a]) = f2_to_u32<ActT>(fmaf(ga0, o2a, fx1a.x), fmaf(ga1, o3a, fx1a.y));
        *reinterpret_cast<unsigned*>(&sm_x[tr1][s1b]) = f2_to_u32<ActT>(fmaf(gb0, o2b, fx1b.x), fmaf(gb1, o3b, fx1b.y));
    }
    __syncwarp();
    {
        int const lane16 = lane & 15, hw = lane >> 4;
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            int const tr = tok0 + it * 2 + hw;
            int const oy = org_y + (tr >> 5), ox = org_x + (tr & 31);
            if (oy >= H || ox >= W) continue;
            uint4 const q = *reinterpret_cast<uint4 const*>(&sm_x[tr][swz128(tr, lane16) * 8]);
            *reinterpret_cast<uint4*>(y_out + (static_cast<size_t>(oy) * W + ox) * 128 + lane16 * 8) = q;
        }
    }
}

// =========================================================================================
// IET Attention Kernels (Coalesced K+V staging + --use_fast_math)
// =========================================================================================

__constant__ int c_iet_seed_dy[16] = {-1,-1,-1, 0, 0, 1, 1, 1, -2, 2, 0, 0, -3,-3, 3, 3};
__constant__ int c_iet_seed_dx[16] = {-1, 0, 1,-1, 1,-1, 0, 1,  0, 0,-2, 2, -3, 3,-3, 3};

__device__ __forceinline__ bool iet_lex_better(float sc_a, int id_a, float sc_b, int id_b) {
    return (sc_a > sc_b) || (sc_a == sc_b && id_a < id_b);
}

__global__ __launch_bounds__(256, 4)
void iet_any_pool_desc_kernel(
    __half const* __restrict__ qkvg,
    float* __restrict__ dq_out,
    float* __restrict__ dk_out,
    int H, int W, int th, int tw, int n_near)
{
    int const nt = th * tw;
    int const pb = th * 16 - H;
    int const pr = tw * 16 - W;

    int const qt = blockIdx.x;
    int const fhead = blockIdx.y;
    int const ghead = n_near + fhead;
    int const tid = threadIdx.x;
    int const warp = tid >> 5, lane = tid & 31;
    int const ty = qt / tw, tx = qt - ty * tw;
    int const ry = ty * 16 + (tid >> 4);
    int const rx = tx * 16 + (tid & 15);
    int const py = fr_mirror_idx_pad(ry, H, 0, pb);
    int const px = fr_mirror_idx_pad(rx, W, 0, pr);
    __half const* row = qkvg + (static_cast<size_t>(py) * W + px) * 448u;

    __shared__ float sm_q[8][24];
    __shared__ float sm_k[8][24];

    unsigned u[24];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        uint4 const q = __ldg(reinterpret_cast<uint4 const*>(row + ghead * 24 + g * 8));
        uint4 const k = __ldg(reinterpret_cast<uint4 const*>(row + 96 + ghead * 24 + g * 8));
        u[g * 4 + 0]  = q.x; u[g * 4 + 1]  = q.y; u[g * 4 + 2]  = q.z; u[g * 4 + 3]  = q.w;
        u[g * 4 + 12] = k.x; u[g * 4 + 13] = k.y; u[g * 4 + 14] = k.z; u[g * 4 + 15] = k.w;
    }
    bool const b4 = (lane & 16) != 0;
    float v[24];
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        unsigned const m = b4 ? u[12 + i] : u[i], s = b4 ? u[i] : u[12 + i];
        float2 const a = __half22float2(h2bits(m));
        float2 const b = __half22float2(h2bits(__shfl_xor_sync(~0u, s, 16)));
        v[2 * i] = a.x + b.x; v[2 * i + 1] = a.y + b.y;
    }
    auto fold = [&](int n, int off) FR_ANY_LAMBDA_INLINE {
        bool const hi = (lane & off) != 0;
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            float const m = hi ? v[n + i] : v[i], s = hi ? v[i] : v[n + i];
            v[i] = m + __shfl_xor_sync(~0u, s, off);
        }
    };
    fold(12, 8); fold(6, 4); fold(3, 2);
    #pragma unroll
    for (int i = 0; i < 3; ++i) v[i] += __shfl_xor_sync(~0u, v[i], 1);
    if (!(lane & 1)) {
        int const d = ((lane >> 3) & 1) * 12 + ((lane >> 2) & 1) * 6 + ((lane >> 1) & 1) * 3;
        float* const dst = (b4 ? sm_k[warp] : sm_q[warp]) + d;
        dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2];
    }
    __syncthreads();

    if (tid < 24) {
        float sq = 0.f, sk = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sq += sm_q[w][tid]; sk += sm_k[w][tid]; }
        sm_q[0][tid] = sq * (1.0f / 256.0f);
        sm_k[0][tid] = sk * (1.0f / 256.0f);
    }
    __syncthreads();

    if (tid < 24) {
        float nq = 0.f, nk = 0.f;
        #pragma unroll
        for (int d = 0; d < 24; ++d) {
            float const qv = sm_q[0][d], kv = sm_k[0][d];
            nq = fmaf(qv, qv, nq); nk = fmaf(kv, kv, nk);
        }
        float const inv_q = 1.0f / fmaxf(sqrtf(nq), 1e-6f);
        float const inv_k = 1.0f / fmaxf(sqrtf(nk), 1e-6f);
        size_t const base = (static_cast<size_t>(fhead) * nt + qt) * 24u + tid;
        dq_out[base] = sm_q[0][tid] * inv_q;
        dk_out[base] = sm_k[0][tid] * inv_k;
    }
}

template <int MODE, bool HALF_QK>
__global__ __launch_bounds__(HALF_QK ? 256 : 512, HALF_QK ? 2 : 1)
void iet_any_far_kernel(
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
    int H, int W, int th, int tw, int n_near)
{
    constexpr int BM = 256, BN = 64, NJ = 8, NKK = 4, N = 1024;
    constexpr int NTHREADS = HALF_QK ? 256 : 512;
    constexpr bool IS_SEED = (MODE == 0);
    constexpr float LOG2E_INV_SQRT24 = 1.4426950408889634f * 0.2041241452319315f;

    int const nt = th * tw;
    int const pb = th * 16 - H;
    int const pr = tw * 16 - W;

    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t4 = lane & 3;
    int const q_tile = blockIdx.x, fhead = blockIdx.y, ghead = n_near + fhead;
    int const qy = q_tile / tw, qx = q_tile - qy * tw;

    __shared__ __align__(16) __half kv[2][2][BN][32];
    __shared__ __align__(16) __half qs[BM][32];
    __shared__ float tsum[IS_SEED ? 4 : 1][IS_SEED ? BM : 1];
    __shared__ __align__(16) float sm_rot[4][8];
    __shared__ int sm_ky[4], sm_kx[4], sm_tids[4];
    __shared__ int sm_cand_id[(MODE == 2) ? 1 : 16];

    auto set_rotation = [&](int kt, int f, int k_tile) FR_ANY_LAMBDA_INLINE {
        int const ky = k_tile / tw, kx = k_tile - ky * tw;
        float const* fp = freq_in + fhead * 8;
        float const dy16 = static_cast<float>(ky - qy) * 16.0f;
        float const dx16 = static_cast<float>(kx - qx) * 16.0f;
        float phi = fmaf(dy16, __ldg(fp + f * 2), dx16 * __ldg(fp + f * 2 + 1));
        phi -= rintf(phi * 0.15915494309189534f) * 6.2831853071795865f;
        sm_rot[kt][f]     = __cosf(phi);
        sm_rot[kt][f + 4] = __sinf(phi);
    };
    auto store_pos_k = [&](int slot, int r, int kt, float4 cl4, float4 sl4) FR_ANY_LAMBDA_INLINE {
        float4 const rc4 = *reinterpret_cast<float4 const*>(&sm_rot[kt][0]);
        float4 const rs4 = *reinterpret_cast<float4 const*>(&sm_rot[kt][4]);
        __align__(16) __half2 h_out[4];
        h_out[0] = __floats2half2_rn(fmaf(cl4.x, rc4.x, -sl4.x * rs4.x), fmaf(cl4.y, rc4.y, -sl4.y * rs4.y));
        h_out[1] = __floats2half2_rn(fmaf(cl4.z, rc4.z, -sl4.z * rs4.z), fmaf(cl4.w, rc4.w, -sl4.w * rs4.w));
        h_out[2] = __floats2half2_rn(fmaf(sl4.x, rc4.x,  cl4.x * rs4.x), fmaf(sl4.y, rc4.y,  cl4.y * rs4.y));
        h_out[3] = __floats2half2_rn(fmaf(sl4.z, rc4.z,  cl4.z * rs4.z), fmaf(sl4.w, rc4.w,  cl4.w * rs4.w));
        *reinterpret_cast<uint4*>(&kv[slot][0][r][swz32_v2(r, 3) * 8]) = *reinterpret_cast<uint4 const*>(h_out);
    };

    int const tid_base = (fhead * nt + q_tile) * 4;
    if (warp == 0) {
        if constexpr (MODE == 0) {
            float const* q_ptr = dq_buf + (fhead * nt + q_tile) * 24;
            float const* k_base = dk_buf + fhead * nt * 24;
            if (lane < 16) {
                int cy = qy + c_iet_seed_dy[lane];
                int cx = qx + c_iet_seed_dx[lane];
                if (cy < 0) cy = 0; else if (cy >= th) cy = th - 1;
                if (cx < 0) cx = 0; else if (cx >= tw) cx = tw - 1;
                sm_cand_id[lane] = cy * tw + cx;
            }
            __syncwarp();
            constexpr int nc = 16;
            int const cid = lane < nc ? sm_cand_id[lane] : q_tile;
            unsigned const peers = __match_any_sync(0xffffffffu, cid);
            bool const valid = (lane < nc) && (cid != q_tile) && (__ffs(peers) == lane + 1);
            float sc = -1e30f;
            if (valid) {
                float const* k_ptr = k_base + cid * 24;
                float dot = 0.f;
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    float4 const a = __ldg(reinterpret_cast<float4 const*>(q_ptr) + j);
                    float4 const b = __ldg(reinterpret_cast<float4 const*>(k_ptr) + j);
                    dot = fmaf(a.x, b.x, dot); dot = fmaf(a.y, b.y, dot);
                    dot = fmaf(a.z, b.z, dot); dot = fmaf(a.w, b.w, dot);
                }
                int const cy = cid / tw, cx = cid - cy * tw;
                float const dy = static_cast<float>(cy - qy), dx = static_cast<float>(cx - qx);
                float const dist = sqrtf(dy * dy + dx * dx + 1e-12f) * (1.f / 16.f);
                sc = fmaf(-0.12f, dist, dot);
            }
            bool const ok = sc > -1e29f;
            int pos = 0;
            #pragma unroll
            for (int j = 0; j < nc; ++j) {
                float const sj = __shfl_sync(0xffffffffu, sc, j);
                int const ij = __shfl_sync(0xffffffffu, cid, j);
                pos += iet_lex_better(sj, ij, sc, cid);
            }
            unsigned const count = __popc(__ballot_sync(0xffffffffu, ok));
            int const rank = (ok && pos < 3) ? (pos + 1) : (lane == 0 ? 0 : -1);
            if (rank > 0) sm_tids[rank] = cid;
            if (lane == 0 || (lane > static_cast<int>(count) && lane < 4)) sm_tids[lane] = q_tile;
            __syncwarp();
            if (lane < 4 && ids_out != nullptr) ids_out[tid_base + lane] = sm_tids[lane];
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
                if (iet_lex_better(m2, s2_id, m1, s1_id) && !iet_lex_better(m3, s3_id, m2, s2_id)) {
                    n1 = s2_id;
                    n2 = iet_lex_better(m1, s1_id, m3, s3_id) ? s1_id : s3_id;
                } else if (iet_lex_better(m3, s3_id, m1, s1_id) && iet_lex_better(m3, s3_id, m2, s2_id)) {
                    n1 = s3_id;
                    n2 = iet_lex_better(m1, s1_id, m2, s2_id) ? s1_id : s2_id;
                } else {
                    n1 = s1_id;
                    n2 = iet_lex_better(m2, s2_id, m3, s3_id) ? s2_id : s3_id;
                }
                sm_cand_id[0] = s1_id; sm_cand_id[1] = s2_id; sm_cand_id[2] = s3_id;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sm_cand_id[3 + k] = __ldg(ids_in + h_off + n1 * 4 + k);
                    sm_cand_id[7 + k] = __ldg(ids_in + h_off + n2 * 4 + k);
                }
            }
            __syncwarp();
            constexpr int nc = 11;
            int const cid = lane < nc ? sm_cand_id[lane] : q_tile;
            unsigned const peers = __match_any_sync(0xffffffffu, cid);
            bool const valid = (lane < nc) && (cid != q_tile) && (__ffs(peers) == lane + 1);
            float sc = -1e30f;
            if (valid) {
                float const* k_ptr = k_base + cid * 24;
                float dot = 0.f;
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    float4 const a = __ldg(reinterpret_cast<float4 const*>(q_ptr) + j);
                    float4 const b = __ldg(reinterpret_cast<float4 const*>(k_ptr) + j);
                    dot = fmaf(a.x, b.x, dot); dot = fmaf(a.y, b.y, dot);
                    dot = fmaf(a.z, b.z, dot); dot = fmaf(a.w, b.w, dot);
                }
                int const cy = cid / tw, cx = cid - cy * tw;
                float const dy = static_cast<float>(cy - qy), dx = static_cast<float>(cx - qx);
                float const dist = sqrtf(dy * dy + dx * dx + 1e-12f) * (1.f / 16.f);
                sc = fmaf(-0.04f, dist, dot);
            }
            bool const ok = sc > -1e29f;
            int pos = 0;
            #pragma unroll
            for (int j = 0; j < nc; ++j) {
                float const sj = __shfl_sync(0xffffffffu, sc, j);
                int const ij = __shfl_sync(0xffffffffu, cid, j);
                pos += iet_lex_better(sj, ij, sc, cid);
            }
            unsigned const count = __popc(__ballot_sync(0xffffffffu, ok));
            int const rank = (ok && pos < 3) ? (pos + 1) : (lane == 0 ? 0 : -1);
            if (rank > 0) sm_tids[rank] = cid;
            if (lane == 0 || (lane > static_cast<int>(count) && lane < 4)) sm_tids[lane] = q_tile;
            __syncwarp();
            if (lane < 4 && ids_out != nullptr) ids_out[tid_base + lane] = sm_tids[lane];
        } else {
            if (lane < 4) sm_tids[lane] = __ldg(ids_in + tid_base + lane);
        }
        __syncwarp();
        if (lane < 4) {
            int const id = sm_tids[lane];
            int const ky = id / tw, kx = id - ky * tw;
            sm_ky[lane] = ky * 16;
            sm_kx[lane] = kx * 16;
        }
        if (lane < 16) set_rotation(lane >> 2, lane & 3, sm_tids[lane >> 2]);
    } else {
        __half2 const sc_h = __float2half2_rn(LOG2E_INV_SQRT24);
        unsigned const sc_u = *reinterpret_cast<unsigned const*>(&sc_h);
        bool const q_whole = ((qy * 16 + 16) <= H) && ((qx * 16 + 16) <= W);
        int const q_base_mp = (qy * 16) * W + (qx * 16);
        for (int i = tid - 32; i < BM * 4; i += (NTHREADS - 32)) {
            int const rr = i >> 2, c = i & 3;
            int const mp = q_whole
                ? (q_base_mp + (rr >> 4) * W + (rr & 15))
                : (fr_mirror_idx_pad(qy * 16 + (rr >> 4), H, 0, pb) * W + fr_mirror_idx_pad(qx * 16 + (rr & 15), W, 0, pr));
            uint4 x = (c == 3)
                ? __ldg(reinterpret_cast<uint4 const*>(pq_loc + (fhead * 256 + rr) * 8))
                : __ldg(reinterpret_cast<uint4 const*>(qkvg + static_cast<size_t>(mp) * 448u + ghead * 24 + c * 8));
            if constexpr (HALF_QK) {
                x.x = mul_f16x2(x.x, sc_u); x.y = mul_f16x2(x.y, sc_u);
                x.z = mul_f16x2(x.z, sc_u); x.w = mul_f16x2(x.w, sc_u);
            }
            *reinterpret_cast<uint4*>(&qs[rr][swz32_v2(rr, c) * 8]) = x;
        }
    }
    __syncthreads();

    // Coalesced K+V staging with warp-uniform store_pos_k (warps 0..5 = K 3-lane coalesced, warps 6..7 = pos_k)
    auto stage = [&](int iter_idx, int slot) FR_ANY_LAMBDA_INLINE {
        int const kt = iter_idx >> 2;
        int const slab = iter_idx & 3;
        int const ky0 = sm_ky[kt], kx0 = sm_kx[kt];
        bool const k_whole = ((ky0 + 16) <= H) && ((kx0 + 16) <= W);
        if (tid < 256) {
            int const r = tid >> 2, c = tid & 3;
            int const loc_k = slab * 64 + r;
            int const dy = loc_k >> 4, dx = loc_k & 15;
            int const mp = k_whole
                ? ((ky0 + dy) * W + (kx0 + dx))
                : (fr_mirror_idx_pad(ky0 + dy, H, 0, pb) * W + fr_mirror_idx_pad(kx0 + dx, W, 0, pr));
            cp_async_16(&kv[slot][1][r][swz32_v2(r, c) * 8],
                        qkvg + static_cast<size_t>(mp) * 448u + 192 + ghead * 32 + c * 8);
        }
        if (tid < 192) {
            int const r = tid / 3, c = tid - r * 3;
            int const loc_k = slab * 64 + r;
            int const dy = loc_k >> 4, dx = loc_k & 15;
            int const mp = k_whole
                ? ((ky0 + dy) * W + (kx0 + dx))
                : (fr_mirror_idx_pad(ky0 + dy, H, 0, pb) * W + fr_mirror_idx_pad(kx0 + dx, W, 0, pr));
            cp_async_16(&kv[slot][0][r][swz32_v2(r, c) * 8],
                        qkvg + static_cast<size_t>(mp) * 448u + 96 + ghead * 24 + c * 8);
        } else if (tid < 256) {
            int const r = tid - 192;
            int const loc_k = slab * 64 + r;
            float const* pk_p = pk_loc + (fhead * 256 + loc_k) * 8;
            float4 const cl4 = __ldg(reinterpret_cast<float4 const*>(pk_p + 0));
            float4 const sl4 = __ldg(reinterpret_cast<float4 const*>(pk_p + 4));
            store_pos_k(slot, r, kt, cl4, sl4);
        }
        cp_async_commit();
    };

    stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    size_t const tile_base = (static_cast<size_t>(fhead) * nt + q_tile) * 256u;

    if constexpr (HALF_QK) {
        float smass0[2] = {}, smass1[2] = {};
        unsigned maxlog_h[2] = {0xfbfffbffu, 0xfbfffbffu};
        float denom0[2] = {}, denom1[2] = {}, acc[2][4][4] = {};

        #pragma unroll 1
        for (int iter = 0; iter < N / BN; ++iter) {
            int const cur_st = iter & 1;
            unsigned sh0[2][NJ] = {}, sh1[2][NJ] = {};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                #pragma unroll
                for (int num = 0; num < 2; ++num) {
                    unsigned q0, q1, q2, q3;
                    int const qrr = (warp + 8 * num) * 16 + (lane & 15);
                    ldmatrix_x4(q0, q1, q2, q3, &qs[qrr][swz32_v2(qrr, kh * 2 + (lane >> 4)) * 8]);
                    #pragma unroll
                    for (int nj2 = 0; nj2 < NJ / 2; ++nj2) {
                        unsigned k0, k1, k2, k3;
                        int const kr = nj2 * 16 + (lane & 7) + ((lane & 16) >> 1);
                        ldmatrix_x4(k0, k1, k2, k3, &kv[cur_st][0][kr][8 * swz32_v2(kr, kh * 2 + ((lane >> 3) & 1))]);
                        mma_m16n8k16_f16(sh0[num][nj2 * 2 + 0], sh1[num][nj2 * 2 + 0], q0, q1, q2, q3, k0, k1, sh0[num][nj2 * 2 + 0], sh1[num][nj2 * 2 + 0]);
                        mma_m16n8k16_f16(sh0[num][nj2 * 2 + 1], sh1[num][nj2 * 2 + 1], q0, q1, q2, q3, k2, k3, sh0[num][nj2 * 2 + 1], sh1[num][nj2 * 2 + 1]);
                    }
                }
                if (kh == 0 && iter + 1 < N / BN) stage(iter + 1, cur_st ^ 1);
            }

            #pragma unroll
            for (int num = 0; num < 2; ++num) {
                unsigned m0_h = 0xfbfffbffu, m1_h = 0xfbfffbffu;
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
                    float2 const u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                    float2 const v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                    acc[num][vj][0] = fmaf(acc[num][vj][0], corr0, u.x); acc[num][vj][1] = fmaf(acc[num][vj][1], corr0, u.y);
                    acc[num][vj][2] = fmaf(acc[num][vj][2], corr1, v.x); acc[num][vj][3] = fmaf(acc[num][vj][3], corr1, v.y);
                }
                float2 const sf0 = __half22float2(sum0_h), sf1 = __half22float2(sum1_h);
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
            if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
        }

        #pragma unroll
        for (int num = 0; num < 2; ++num) {
            int const r0 = (warp + 8 * num) * 16 + (lane >> 2);
            int const r1 = r0 + 8;
            float const inv0 = 1.0f / denom0[num], inv1 = 1.0f / denom1[num];
            unsigned o0[4], o1[4];
            #pragma unroll
            for (int vj = 0; vj < 4; ++vj) {
                __half2 const h0 = __floats2half2_rn(acc[num][vj][0] * inv0, acc[num][vj][1] * inv0);
                __half2 const h1 = __floats2half2_rn(acc[num][vj][2] * inv1, acc[num][vj][3] * inv1);
                o0[vj] = *reinterpret_cast<unsigned const*>(&h0);
                o1[vj] = *reinterpret_cast<unsigned const*>(&h1);
            }
            *reinterpret_cast<uint4*>(out + (tile_base + r0) * 32u + t4 * 8) = quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4);
            *reinterpret_cast<uint4*>(out + (tile_base + r1) * 32u + t4 * 8) = quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4);
            if constexpr (IS_SEED) {
                tsum[t4][r0] = smass0[num] * inv0;
                tsum[t4][r1] = smass1[num] * inv1;
            }
        }
    } else {
        float max0 = -1e30f, max1 = -1e30f, denom0 = 0.f, denom1 = 0.f;
        float smass0 = 0.f, smass1 = 0.f;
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
            float const mn0 = fmaxf(max0, m0), mn1 = fmaxf(max1, m1);
            float const corr0 = exp2f(max0 - mn0), corr1 = exp2f(max1 - mn1);
            max0 = mn0; max1 = mn1;
            unsigned pv0[4] = {0u, 0u, 0u, 0u}, pv1[4] = {0u, 0u, 0u, 0u};
            float sum0 = 0.f, sum1 = 0.f;
            #pragma unroll
            for (int kk = 0; kk < NKK; ++kk) {
                float const p00 = exp2f(sr0[kk * 4 + 0] - mn0), p01 = exp2f(sr0[kk * 4 + 1] - mn0);
                float const p02 = exp2f(sr0[kk * 4 + 2] - mn0), p03 = exp2f(sr0[kk * 4 + 3] - mn0);
                float const p10 = exp2f(sr1[kk * 4 + 0] - mn1), p11 = exp2f(sr1[kk * 4 + 1] - mn1);
                float const p12 = exp2f(sr1[kk * 4 + 2] - mn1), p13 = exp2f(sr1[kk * 4 + 3] - mn1);
                sum0 += (p00 + p01) + (p02 + p03);
                sum1 += (p10 + p11) + (p12 + p13);
                __half2 const h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p10, p11);
                __half2 const h2 = __floats2half2_rn(p02, p03), h3 = __floats2half2_rn(p12, p13);
                unsigned const a0 = *reinterpret_cast<unsigned const*>(&h0), a1 = *reinterpret_cast<unsigned const*>(&h1);
                unsigned const a2 = *reinterpret_cast<unsigned const*>(&h2), a3 = *reinterpret_cast<unsigned const*>(&h3);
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
                float2 const u = __half22float2(*reinterpret_cast<__half2*>(&pv0[vj]));
                float2 const v = __half22float2(*reinterpret_cast<__half2*>(&pv1[vj]));
                acc[vj][0] = fmaf(acc[vj][0], corr0, u.x); acc[vj][1] = fmaf(acc[vj][1], corr0, u.y);
                acc[vj][2] = fmaf(acc[vj][2], corr1, v.x); acc[vj][3] = fmaf(acc[vj][3], corr1, v.y);
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            denom0 = fmaf(denom0, corr0, sum0); denom1 = fmaf(denom1, corr1, sum1);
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
            if (iter + 1 < N / BN) { cp_async_wait<0>(); __syncthreads(); }
        }

        int const r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
        float const inv0 = 1.0f / denom0, inv1 = 1.0f / denom1;
        unsigned o0[4], o1[4];
        #pragma unroll
        for (int vj = 0; vj < 4; ++vj) {
            __half2 const h0 = __floats2half2_rn(acc[vj][0] * inv0, acc[vj][1] * inv0);
            __half2 const h1 = __floats2half2_rn(acc[vj][2] * inv1, acc[vj][3] * inv1);
            o0[vj] = *reinterpret_cast<unsigned const*>(&h0);
            o1[vj] = *reinterpret_cast<unsigned const*>(&h1);
        }
        *reinterpret_cast<uint4*>(out + (tile_base + r0) * 32u + t4 * 8) = quad_transpose_4x4(o0[0], o0[1], o0[2], o0[3], t4);
        *reinterpret_cast<uint4*>(out + (tile_base + r1) * 32u + t4 * 8) = quad_transpose_4x4(o1[0], o1[1], o1[2], o1[3], t4);
        if constexpr (IS_SEED) {
            tsum[t4][r0] = smass0 * inv0;
            tsum[t4][r1] = smass1 * inv1;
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

bool init_strict_smem_attrs() noexcept {
    auto set_carve = [](auto fn) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set_carve(iet_any_far_kernel<0, true>);
    set_carve(iet_any_far_kernel<1, true>);
    set_carve(iet_any_far_kernel<2, true>);
    set_carve(iet_any_far_kernel<0, false>);
    set_carve(iet_any_far_kernel<1, false>);
    set_carve(iet_any_far_kernel<2, false>);
    return true;
}

template <typename ActT>
void launch_regional_atd(
    ActT const* x_in, ActT const* dk_hat, float const* dv_in, float const* gate_in,
    float const* s_pool_ptr, float const* s_read_ptr, ActT* y_out,
    void* workspace, int H, int W, cudaStream_t stream) noexcept {
    int const th = (H + 31) / 32, tw = (W + 31) / 32, nt = th * tw;
    auto* ws_bytes = static_cast<uint8_t*>(workspace);
    size_t const num_bytes = align256(static_cast<size_t>(nt) * 64 * 128 * sizeof(float));
    size_t const den_bytes = align256(static_cast<size_t>(nt) * 64 * sizeof(float));
    float* num_buf = reinterpret_cast<float*>(ws_bytes);
    float* den_buf = reinterpret_cast<float*>(ws_bytes + num_bytes);
    ActT*  vtab    = reinterpret_cast<ActT*>(ws_bytes + num_bytes + den_bytes);

    atd_pool_tile_kernel<ActT><<<dim3(nt, 2, 1), 512, 16384, stream>>>(
        x_in, dk_hat, s_pool_ptr, num_buf, den_buf, H, W, th, tw);
    atd_merge3x3_kernel<ActT><<<dim3(nt, 64, 1), 128, 0, stream>>>(
        num_buf, den_buf, dv_in, vtab, th, tw);
    atd_broadcast_kernel<ActT><<<dim3(nt * 16, 1, 1), 128, 0, stream>>>(
        x_in, dk_hat, vtab, gate_in, s_read_ptr, y_out, H, W, th, tw);
}
template void launch_regional_atd<__half>(__half const*, __half const*, float const*, float const*, float const*, float const*, __half*, void*, int, int, cudaStream_t) noexcept;
template void launch_regional_atd<__nv_bfloat16>(__nv_bfloat16 const*, __nv_bfloat16 const*, float const*, float const*, float const*, float const*, __nv_bfloat16*, void*, int, int, cudaStream_t) noexcept;

void launch_iet_attention(
    int mode, int n_near, int half_qk, int emit_ids,
    __half const* qkvg, __half const* pq_loc, float const* pk_loc, float const* freq,
    int32_t const* ids_in, float const* mass_in,
    __half* o_far, int32_t* ids_out, float* mass_out,
    void* workspace, int H, int W, cudaStream_t stream) noexcept {
    int const th = (H + 15) / 16, tw = (W + 15) / 16;
    int const nt = th * tw, nf = 4 - n_near;
    float* dq = (mode != 2) ? static_cast<float*>(workspace) : nullptr;
    float* dk = (mode != 2) ? (dq + static_cast<size_t>(nf) * nt * 24u) : nullptr;
    if (mode != 2) {
        iet_any_pool_desc_kernel<<<dim3(nt, nf, 1), 256, 0, stream>>>(
            qkvg, dq, dk, H, W, th, tw, n_near);
    }
    dim3 const grid(nt, nf, 1);
    int const bs = half_qk ? 256 : 512;
    if (mode == 0) {
        if (half_qk) iet_any_far_kernel<0, true> <<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, dq, dk, nullptr, nullptr, ids_out, mass_out, o_far, H, W, th, tw, n_near);
        else         iet_any_far_kernel<0, false><<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, dq, dk, nullptr, nullptr, ids_out, mass_out, o_far, H, W, th, tw, n_near);
    } else if (mode == 1) {
        int32_t* io = emit_ids ? ids_out : nullptr;
        if (half_qk) iet_any_far_kernel<1, true> <<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, dq, dk, ids_in, mass_in, io, nullptr, o_far, H, W, th, tw, n_near);
        else         iet_any_far_kernel<1, false><<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, dq, dk, ids_in, mass_in, io, nullptr, o_far, H, W, th, tw, n_near);
    } else {
        if (half_qk) iet_any_far_kernel<2, true> <<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, nullptr, nullptr, ids_in, nullptr, nullptr, nullptr, o_far, H, W, th, tw, n_near);
        else         iet_any_far_kernel<2, false><<<grid, bs, 0, stream>>>(qkvg, pq_loc, pk_loc, freq, nullptr, nullptr, ids_in, nullptr, nullptr, nullptr, o_far, H, W, th, tw, n_near);
    }
}

}  // namespace fr_any_v3
