#include "fr_plugin_common.h"
// =========================================================================
// FlashRelay v3 W32 Smooth-Query Gate Plugin (SM75..SM120 Zero-Spill)
//   - Blends head `head_idx` queries Q_h in-place inside QKVG with its
//     non-shifted mirror-padded 32x32 window mean:
//       lam(y, x) = sigmoid(dot(LayerNorm(X[y, x]), sq_w) + sq_b)
//       Q_h'[y, x] = (1 - lam) * Q_h[y, x] + lam * mean_{W32}(Q_h)
//   - Supports both MMA-packed (`pack_qk=1`) and linear (`pack_qk=0`) QKVG
//     layouts, and full-frame or banded TransformerBlock execution.
//   - Aligned (H%32==0 && W%32==0): single fused CTA kernel (disjoint windows)
//   - Unaligned (H%32!=0 || W%32!=0): race-free 2-kernel split via ws_qbar
// =========================================================================
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <new>

namespace fr_smooth_query {
using namespace nvinfer1;

__device__ __forceinline__ size_t qk_off_packed_sq(int r, int c) {
    return (static_cast<size_t>(r >> 3) * 1536u)
         + (static_cast<size_t>(c >> 3) * 64u)
         + static_cast<size_t>((r & 7) * 8 + (c & 7));
}

__device__ __forceinline__ __half2 h2bits(unsigned v) {
    return __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(v)),
        __ushort_as_half(static_cast<unsigned short>(v >> 16)));
}

__device__ __forceinline__ unsigned h2u(__half2 h) {
    return *reinterpret_cast<unsigned const*>(&h);
}

template <bool PACK_QK>
__device__ __forceinline__ size_t qkvg_u4_byte_off(int r_band, int c_col) {
    if constexpr (PACK_QK) {
        return qk_off_packed_sq(r_band, c_col);
    } else {
        return static_cast<size_t>(r_band) * 448u + static_cast<size_t>(c_col);
    }
}

// Single-pass fused kernel for 32-aligned (H%32==0 && W%32==0) shapes where all W32 windows are disjoint.
template <bool PACK_QK>
__global__ __launch_bounds__(1024, 1)
void smooth_query_w32_fused_kernel(
    __half* __restrict__ qkvg,
    __half const* __restrict__ X_band,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ sq_w,
    __half const* __restrict__ sq_b,
    int H, int W, int p0, int r0, int nw_total, int head_idx) {
    __shared__ float sm_w_eff[128];
    __shared__ float sm_red[64][24];
    __shared__ float sm_qbar[24];
    __shared__ float sm_warp_be[4];
    __shared__ float sm_bias_eff;

    int const tid = threadIdx.x;
    int const win_id = static_cast<int>(blockIdx.x);
    int const wy_local = win_id / nw_total;
    int const wx = win_id - wy_local * nw_total;
    int const oy = r0 + (wy_local << 5);
    int const ox = wx << 5;

    // 1. Precompute w_eff[c] = ln_w[c] * sq_w[c] and bias_eff = sq_b + sum_c ln_b[c] * sq_w[c]
    if (tid < 128) {
        float const sw = __half2float(__ldg(sq_w + tid));
        sm_w_eff[tid] = __half2float(__ldg(ln_w + tid)) * sw;
        float be = __half2float(__ldg(ln_b + tid)) * sw;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) be += __shfl_xor_sync(0xffffffffu, be, off);
        if ((tid & 31) == 0) sm_warp_be[tid >> 5] = be;
    }

    // 2. Accumulate exact W32 window mean of Q[head_idx] across all 1024 pixels
    // Preserve the exact 192-lane mean and its reduction order. Give the
    // independent LN/blend stage all 64 half-warps instead of only twelve.
    if (tid < 192) {
    int const pix_lane = tid / 3;
    int const g = tid - pix_lane * 3;
    int const c_col = head_idx * 24 + g * 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    #pragma unroll 4
    for (int s = 0; s < 16; ++s) {
        int const idx = (s << 6) + pix_lane;
        int const dy = idx >> 5;
        int const dx = idx & 31;
        int const r_band = (oy + dy - p0) * W + (ox + dx);
        uint4 const u = __ldg(reinterpret_cast<uint4 const*>(qkvg + qkvg_u4_byte_off<PACK_QK>(r_band, c_col)));
        float2 const f0 = __half22float2(h2bits(u.x));
        float2 const f1 = __half22float2(h2bits(u.y));
        float2 const f2 = __half22float2(h2bits(u.z));
        float2 const f3 = __half22float2(h2bits(u.w));
        a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
    }
    int const g8 = g * 8;
    sm_red[pix_lane][g8 + 0] = a0; sm_red[pix_lane][g8 + 1] = a1;
    sm_red[pix_lane][g8 + 2] = a2; sm_red[pix_lane][g8 + 3] = a3;
    sm_red[pix_lane][g8 + 4] = a4; sm_red[pix_lane][g8 + 5] = a5;
    sm_red[pix_lane][g8 + 6] = a6; sm_red[pix_lane][g8 + 7] = a7;
    }
    __syncthreads();

    if (tid < 24) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int p = 0; p < 64; ++p) sum += sm_red[p][tid];
        sm_qbar[tid] = sum * (1.0f / 1024.0f);
    }
    if (tid == 0) {
        sm_bias_eff = __half2float(__ldg(sq_b)) + sm_warp_be[0] + sm_warp_be[1] + sm_warp_be[2] + sm_warp_be[3];
    }
    __syncthreads();

    // 3. Per-pixel LN(X) dot sq_w + sq_b -> sigmoid -> in-place Q blend
    int const hw_id = tid >> 4;
    int const lane16 = tid & 15;
    float const bias_eff = sm_bias_eff;
    float4 const w0 = reinterpret_cast<float4 const*>(sm_w_eff)[lane16 * 2 + 0];
    float4 const w1 = reinterpret_cast<float4 const*>(sm_w_eff)[lane16 * 2 + 1];

    #pragma unroll 1
    for (int idx = hw_id; idx < 1024; idx += 64) {
        int const dy = idx >> 5;
        int const dx = idx & 31;
        int const r_band = (oy + dy - p0) * W + (ox + dx);

        uint4 const xv = __ldg(reinterpret_cast<uint4 const*>(X_band + static_cast<size_t>(r_band) * 128u) + lane16);
        float2 const xf0 = __half22float2(h2bits(xv.x));
        float2 const xf1 = __half22float2(h2bits(xv.y));
        float2 const xf2 = __half22float2(h2bits(xv.z));
        float2 const xf3 = __half22float2(h2bits(xv.w));

        unsigned const hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        float sx = (xf0.x + xf0.y) + (xf1.x + xf1.y) + (xf2.x + xf2.y) + (xf3.x + xf3.y);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sx += __shfl_xor_sync(hw_mask, sx, off, 16);
        float const mu = sx * (1.0f / 128.0f);

        float const d0 = xf0.x - mu, d1 = xf0.y - mu, d2 = xf1.x - mu, d3 = xf1.y - mu;
        float const d4 = xf2.x - mu, d5 = xf2.y - mu, d6 = xf3.x - mu, d7 = xf3.y - mu;
        float sq = fmaf(d0, d0, d1 * d1) + fmaf(d2, d2, d3 * d3)
                 + fmaf(d4, d4, d5 * d5) + fmaf(d6, d6, d7 * d7);
        float dw = fmaf(d0, w0.x, d1 * w0.y) + fmaf(d2, w0.z, d3 * w0.w)
                 + fmaf(d4, w1.x, d5 * w1.y) + fmaf(d6, w1.z, d7 * w1.w);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(hw_mask, sq, off, 16);
            dw += __shfl_xor_sync(hw_mask, dw, off, 16);
        }
        float const inv_std = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
        float const logit = fmaf(dw, inv_std, bias_eff);
        float const lam = 1.0f / (1.0f + expf(-logit));
        float const oml = 1.0f - lam;

        if (lane16 < 3) {
            int const qc = head_idx * 24 + lane16 * 8;
            size_t const qoff = qkvg_u4_byte_off<PACK_QK>(r_band, qc);
            uint4 const qv = *reinterpret_cast<uint4 const*>(qkvg + qoff);
            float2 const q0 = __half22float2(h2bits(qv.x));
            float2 const q1 = __half22float2(h2bits(qv.y));
            float2 const q2 = __half22float2(h2bits(qv.z));
            float2 const q3 = __half22float2(h2bits(qv.w));
            int const qb = lane16 * 8;
            __half2 const o0 = __floats2half2_rn(fmaf(oml, q0.x, lam * sm_qbar[qb + 0]), fmaf(oml, q0.y, lam * sm_qbar[qb + 1]));
            __half2 const o1 = __floats2half2_rn(fmaf(oml, q1.x, lam * sm_qbar[qb + 2]), fmaf(oml, q1.y, lam * sm_qbar[qb + 3]));
            __half2 const o2 = __floats2half2_rn(fmaf(oml, q2.x, lam * sm_qbar[qb + 4]), fmaf(oml, q2.y, lam * sm_qbar[qb + 5]));
            __half2 const o3 = __floats2half2_rn(fmaf(oml, q3.x, lam * sm_qbar[qb + 6]), fmaf(oml, q3.y, lam * sm_qbar[qb + 7]));
            *reinterpret_cast<uint4*>(qkvg + qoff) = make_uint4(h2u(o0), h2u(o1), h2u(o2), h2u(o3));
        }
    }
}

// Pass 1 for unaligned (H%32!=0 || W%32!=0): read-only mirror-padded W32 window means -> ws_qbar
template <bool PACK_QK>
__global__ __launch_bounds__(192, 4)
void smooth_query_w32_means_kernel(
    __half const* __restrict__ qkvg,
    float* __restrict__ ws_qbar,
    int H, int W, int p0, int r0, int nw_total, int pb, int pr, int head_idx) {
    __shared__ float sm_red[64][24];

    int const tid = threadIdx.x;
    int const win_id = static_cast<int>(blockIdx.x);
    int const wy_local = win_id / nw_total;
    int const wx = win_id - wy_local * nw_total;
    int const oy = r0 + (wy_local << 5);
    int const ox = wx << 5;

    int const pix_lane = tid / 3;
    int const g = tid - pix_lane * 3;
    int const c_col = head_idx * 24 + g * 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    #pragma unroll 4
    for (int s = 0; s < 16; ++s) {
        int const idx = (s << 6) + pix_lane;
        int const dy = idx >> 5;
        int const dx = idx & 31;
        int const ry = fr_mirror_idx_pad(oy + dy, H, 0, pb);
        int const rx = fr_mirror_idx_pad(ox + dx, W, 0, pr);
        int const r_band = (ry - p0) * W + rx;
        uint4 const u = __ldg(reinterpret_cast<uint4 const*>(qkvg + qkvg_u4_byte_off<PACK_QK>(r_band, c_col)));
        float2 const f0 = __half22float2(h2bits(u.x));
        float2 const f1 = __half22float2(h2bits(u.y));
        float2 const f2 = __half22float2(h2bits(u.z));
        float2 const f3 = __half22float2(h2bits(u.w));
        a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
    }
    int const g8 = g * 8;
    sm_red[pix_lane][g8 + 0] = a0; sm_red[pix_lane][g8 + 1] = a1;
    sm_red[pix_lane][g8 + 2] = a2; sm_red[pix_lane][g8 + 3] = a3;
    sm_red[pix_lane][g8 + 4] = a4; sm_red[pix_lane][g8 + 5] = a5;
    sm_red[pix_lane][g8 + 6] = a6; sm_red[pix_lane][g8 + 7] = a7;
    __syncthreads();

    if (tid < 24) {
        float sum = 0.0f;
        #pragma unroll 8
        for (int p = 0; p < 64; ++p) sum += sm_red[p][tid];
        ws_qbar[static_cast<size_t>(win_id) * 24u + tid] = sum * (1.0f / 1024.0f);
    }
}

// Pass 2 for unaligned (H%32!=0 || W%32!=0): disjoint in-place valid-pixel update using ws_qbar
template <bool PACK_QK>
__global__ __launch_bounds__(192, 4)
void smooth_query_w32_blend_kernel(
    __half* __restrict__ qkvg,
    __half const* __restrict__ X_band,
    __half const* __restrict__ ln_w,
    __half const* __restrict__ ln_b,
    __half const* __restrict__ sq_w,
    __half const* __restrict__ sq_b,
    float const* __restrict__ ws_qbar,
    int H, int W, int p0, int r0, int r1, int nw_total, int head_idx) {
    __shared__ float sm_w_eff[128];
    __shared__ float sm_qbar[24];
    __shared__ float sm_warp_be[4];
    __shared__ float sm_bias_eff;

    int const tid = threadIdx.x;
    int const win_id = static_cast<int>(blockIdx.x);
    int const wy_local = win_id / nw_total;
    int const wx = win_id - wy_local * nw_total;
    int const oy = r0 + (wy_local << 5);
    int const ox = wx << 5;
    int const vh = ((r1 - oy) < 32) ? (r1 - oy) : 32;
    int const vw = ((W - ox) < 32) ? (W - ox) : 32;
    int const valid = vh * vw;
    if (valid <= 0) return;

    if (tid < 128) {
        float const sw = __half2float(__ldg(sq_w + tid));
        sm_w_eff[tid] = __half2float(__ldg(ln_w + tid)) * sw;
        float be = __half2float(__ldg(ln_b + tid)) * sw;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) be += __shfl_xor_sync(0xffffffffu, be, off);
        if ((tid & 31) == 0) sm_warp_be[tid >> 5] = be;
    }
    if (tid < 24) {
        sm_qbar[tid] = __ldg(ws_qbar + static_cast<size_t>(win_id) * 24u + tid);
    }
    __syncthreads();
    if (tid == 0) {
        sm_bias_eff = __half2float(__ldg(sq_b)) + sm_warp_be[0] + sm_warp_be[1] + sm_warp_be[2] + sm_warp_be[3];
    }
    __syncthreads();

    int const hw_id = tid >> 4;
    int const lane16 = tid & 15;
    float const bias_eff = sm_bias_eff;
    float4 const w0 = reinterpret_cast<float4 const*>(sm_w_eff)[lane16 * 2 + 0];
    float4 const w1 = reinterpret_cast<float4 const*>(sm_w_eff)[lane16 * 2 + 1];

    for (int idx = hw_id; idx < valid; idx += 12) {
        int const dy = idx / vw;
        int const dx = idx - dy * vw;
        int const r_band = (oy + dy - p0) * W + (ox + dx);

        uint4 const xv = __ldg(reinterpret_cast<uint4 const*>(X_band + static_cast<size_t>(r_band) * 128u) + lane16);
        float2 const xf0 = __half22float2(h2bits(xv.x));
        float2 const xf1 = __half22float2(h2bits(xv.y));
        float2 const xf2 = __half22float2(h2bits(xv.z));
        float2 const xf3 = __half22float2(h2bits(xv.w));

        unsigned const hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        float sx = (xf0.x + xf0.y) + (xf1.x + xf1.y) + (xf2.x + xf2.y) + (xf3.x + xf3.y);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sx += __shfl_xor_sync(hw_mask, sx, off, 16);
        float const mu = sx * (1.0f / 128.0f);

        float const d0 = xf0.x - mu, d1 = xf0.y - mu, d2 = xf1.x - mu, d3 = xf1.y - mu;
        float const d4 = xf2.x - mu, d5 = xf2.y - mu, d6 = xf3.x - mu, d7 = xf3.y - mu;
        float sq = fmaf(d0, d0, d1 * d1) + fmaf(d2, d2, d3 * d3)
                 + fmaf(d4, d4, d5 * d5) + fmaf(d6, d6, d7 * d7);
        float dw = fmaf(d0, w0.x, d1 * w0.y) + fmaf(d2, w0.z, d3 * w0.w)
                 + fmaf(d4, w1.x, d5 * w1.y) + fmaf(d6, w1.z, d7 * w1.w);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(hw_mask, sq, off, 16);
            dw += __shfl_xor_sync(hw_mask, dw, off, 16);
        }
        float const inv_std = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
        float const logit = fmaf(dw, inv_std, bias_eff);
        float const lam = 1.0f / (1.0f + expf(-logit));
        float const oml = 1.0f - lam;

        if (lane16 < 3) {
            int const qc = head_idx * 24 + lane16 * 8;
            size_t const qoff = qkvg_u4_byte_off<PACK_QK>(r_band, qc);
            uint4 const qv = *reinterpret_cast<uint4 const*>(qkvg + qoff);
            float2 const q0 = __half22float2(h2bits(qv.x));
            float2 const q1 = __half22float2(h2bits(qv.y));
            float2 const q2 = __half22float2(h2bits(qv.z));
            float2 const q3 = __half22float2(h2bits(qv.w));
            int const qb = lane16 * 8;
            __half2 const o0 = __floats2half2_rn(fmaf(oml, q0.x, lam * sm_qbar[qb + 0]), fmaf(oml, q0.y, lam * sm_qbar[qb + 1]));
            __half2 const o1 = __floats2half2_rn(fmaf(oml, q1.x, lam * sm_qbar[qb + 2]), fmaf(oml, q1.y, lam * sm_qbar[qb + 3]));
            __half2 const o2 = __floats2half2_rn(fmaf(oml, q2.x, lam * sm_qbar[qb + 4]), fmaf(oml, q2.y, lam * sm_qbar[qb + 5]));
            __half2 const o3 = __floats2half2_rn(fmaf(oml, q3.x, lam * sm_qbar[qb + 6]), fmaf(oml, q3.y, lam * sm_qbar[qb + 7]));
            *reinterpret_cast<uint4*>(qkvg + qoff) = make_uint4(h2u(o0), h2u(o1), h2u(o2), h2u(o3));
        }
    }
}

int launch_smooth_q_w32_band(
    __half* qkvg,
    __half const* X_band,
    __half const* ln_w,
    __half const* ln_b,
    __half const* sq_w,
    __half const* sq_b,
    float* ws_qbar,
    int H, int W, int p0, int r0, int r1,
    int pack_qk, int head_idx, cudaStream_t stream) noexcept {
    int const nh_band = (r1 - r0 + 31) >> 5;
    int const nw_total = (W + 31) >> 5;
    int const nwin = nh_band * nw_total;
    if (nwin <= 0) return 0;

    bool const aligned32 = ((H & 31) == 0) && ((W & 31) == 0) && ((r0 & 31) == 0) && ((r1 & 31) == 0);
    if (aligned32) {
        if (pack_qk) {
            smooth_query_w32_fused_kernel<true><<<nwin, 1024, 0, stream>>>(
                qkvg, X_band, ln_w, ln_b, sq_w, sq_b, H, W, p0, r0, nw_total, head_idx);
        } else {
            smooth_query_w32_fused_kernel<false><<<nwin, 1024, 0, stream>>>(
                qkvg, X_band, ln_w, ln_b, sq_w, sq_b, H, W, p0, r0, nw_total, head_idx);
        }
    } else {
        if (!ws_qbar) return 1;
        int const pb = (((H + 31) >> 5) << 5) - H;
        int const pr = (nw_total << 5) - W;
        if (pack_qk) {
            smooth_query_w32_means_kernel<true><<<nwin, 192, 0, stream>>>(
                qkvg, ws_qbar, H, W, p0, r0, nw_total, pb, pr, head_idx);
            smooth_query_w32_blend_kernel<true><<<nwin, 192, 0, stream>>>(
                qkvg, X_band, ln_w, ln_b, sq_w, sq_b, ws_qbar, H, W, p0, r0, r1, nw_total, head_idx);
        } else {
            smooth_query_w32_means_kernel<false><<<nwin, 192, 0, stream>>>(
                qkvg, ws_qbar, H, W, p0, r0, nw_total, pb, pr, head_idx);
            smooth_query_w32_blend_kernel<false><<<nwin, 192, 0, stream>>>(
                qkvg, X_band, ln_w, ln_b, sq_w, sq_b, ws_qbar, H, W, p0, r0, r1, nw_total, head_idx);
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// Standalone IPluginV3 wrapper (for unfused graphs or direct unit testing; normally fused into FR_TransformerBlockAdd).
class SmoothQueryPlugin final : public IPluginV3,
                                      public IPluginV3OneCore,
                                      public IPluginV3OneBuild,
                                      public IPluginV3OneRuntime {
    int32_t head_idx_{2}, pack_qk_{0}, hwc8_{0};
    PluginField f_[3];
    PluginFieldCollection fc_{3, f_};
    void init_f() noexcept {
        f_[0] = {"head_idx", &head_idx_, PluginFieldType::kINT32, 1};
        f_[1] = {"pack_qk",  &pack_qk_,  PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8",     &hwc8_,     PluginFieldType::kINT32, 1};
    }

public:
    explicit SmoothQueryPlugin(int32_t h_idx = 2, int32_t pq = 0, int32_t h8 = 0)
        : head_idx_(h_idx), pack_qk_(pq), hwc8_(h8) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) SmoothQueryPlugin(head_idx_, pack_qk_, hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_SmoothQuery"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 6) return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 6 || no != 1 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 6 || no != 1 || p < 0 || p >= 7) return false;
        if (io[p].desc.type != DataType::kHALF) return false;
        bool const is_act = (p == 0 || p == 1 || p == 6);
        return is_act ? fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format == TensorFormat::kLINEAR);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        int const cd = hwc8_ ? 1 : 3;
        return (in && ni == 6 && no == 1 && head_idx_ >= 0 && head_idx_ < 4 &&
                in[0].desc.dims.d[cd] == 448 && in[1].desc.dims.d[cd] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int const maxH = static_cast<int>(in[0].max.d[hd] > 0 ? in[0].max.d[hd] : in[0].desc.dims.d[hd]);
        int const maxW = static_cast<int>(in[0].max.d[wd] > 0 ? in[0].max.d[wd] : in[0].desc.dims.d[wd]);
        size_t const qbar = static_cast<size_t>((maxH + 31) >> 5) * static_cast<size_t>((maxW + 31) >> 5) * 24u * sizeof(float);
        return (qbar + 255u) & ~static_cast<size_t>(255u);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* inputs,
                    void* const* outputs, void* workspace, cudaStream_t stream) noexcept override {
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int const H = static_cast<int>(inDesc[0].dims.d[hd]);
        int const W = static_cast<int>(inDesc[0].dims.d[wd]);
        size_t const bytes = static_cast<size_t>(H) * static_cast<size_t>(W) * 448u * sizeof(__half);
        if (outputs[0] != inputs[0]) {
            if (cudaMemcpyAsync(outputs[0], inputs[0], bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return 1;
        }
        int const eff_pack = (pack_qk_ && (((H * W) & 7) == 0)) ? 1 : 0;
        return launch_smooth_q_w32_band(
            static_cast<__half*>(outputs[0]),
            static_cast<__half const*>(inputs[1]),
            static_cast<__half const*>(inputs[2]),
            static_cast<__half const*>(inputs[3]),
            static_cast<__half const*>(inputs[4]),
            static_cast<__half const*>(inputs[5]),
            static_cast<float*>(workspace),
            H, W, 0, 0, H, eff_pack, head_idx_, stream);
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class SmoothQueryCreator final : public IPluginCreatorV3One {
    PluginField f_[3];
    PluginFieldCollection fc_{3, f_};
public:
    SmoothQueryCreator() {
        f_[0] = {"head_idx", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"pack_qk",  nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"hwc8",     nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_SmoothQuery"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h_idx = 2, pq = 0, h8 = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t const v = *static_cast<int32_t const*>(fc->fields[i].data);
                if (!std::strcmp(fc->fields[i].name, "head_idx")) h_idx = v;
                else if (!std::strcmp(fc->fields[i].name, "pack_qk")) pq = v;
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) h8 = v;
            }
        }
        return new (std::nothrow) SmoothQueryPlugin(h_idx, pq, h8);
    }
};

static SmoothQueryCreator g_sq_creator;

}  // namespace fr_smooth_query

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_smooth_query(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const cs[] = {&fr_smooth_query::g_sq_creator};
    nb = 1;
    return cs;
}

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return fr_get_creators_smooth_query(nb);
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
