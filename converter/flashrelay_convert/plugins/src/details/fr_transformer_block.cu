#define FR_IET_PAIR_V 0
#include "fr_plugin_common.h"
// =========================================================================
// L2-Resident Whole-Block Strip-Fused Transformer Plugin (SM75..SM120 Zero-Spill)
//   - Six_DuoV1 / Six_DuoExit
//   - Fuses FR_NormGemmAttn + FR_BifocalAttnFast + FR_FusedFFN{Add,Sub}
//   - Exact horizontal band schedule along complete Far-window boundaries:
//       * Exact mirror-bounding-interval producer span [p0, p1) for all 4 shift combos
//       * Power-of-2 ring-buffered O_ring (1-cycle bitmask wrap, in-place L2 reuse)
//       * In-place workspace reuse: QKVG_band -> (join) -> H_strip + SUM_strip
//       * Ping-pong reverse band traversal (`rev=1`) for inter-block L2 reuse of Y->X
//       * Automatic L2-adaptive single-band bypass on RTX 5090 (fits L2) & RTX 3080 (<16 MiB L2)
//   - Exact 0.0e+00 bit-parity with unfused NormGemm + Bifocal + FusedFFN
// =========================================================================
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

namespace lg_norm_gemm_host {
int init_norm_gemm_attn() noexcept;
int launch_norm_gemm_attn(
    __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half* O, int M,
    int pack_qk, cudaStream_t stream, int qk_norm = 0) noexcept;
int launch_norm_gemm_near_gate(
    __half const* y, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, __half const* z, __half const* gate,
    __half* X_out, cudaStream_t stream) noexcept;
int launch_norm_gemm_near_any(
    int n_near, int shift, __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, int H, int W_img, cudaStream_t stream) noexcept;
int launch_norm_gemm_near2(
    int shift, __half const* X, __half const* lw, __half const* lb,
    __half const* W, __half const* B, __half const* pq_n, __half const* pk_n,
    __half* QKVG_far, __half* O_out, int H, int W_img, cudaStream_t stream) noexcept;
}  // namespace lg_norm_gemm_host

namespace lg_attn_near_host {
void launch_near_band(
    int n_near, int shift, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    __half* out, int H, int W,
    int wy_off, int nwin_band, int p0, int M_band, int o_ring_mask,
    cudaStream_t stream);
}  // namespace lg_attn_near_host

namespace fr_attn_far_host {
void launch_w32_band(
    int nf, int shifted, int half_qk, int pack_qk, int v_perm,
    const __half* qkvg, const __half* pq, const __half* pk,
    const int4* desc, int ntiles, __half* out,
    int H, int W, int p0, int M_band, int o_ring_mask,
    cudaStream_t stream);
}  // namespace fr_attn_far_host

namespace fr_bifocal_attn {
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
}  // namespace fr_bifocal_attn

namespace fr_rms_condition {
int launch_rms_cond_fp16(__half const* X, __half* Y, int M, cudaStream_t stream) noexcept;
}  // namespace fr_rms_condition

namespace fr_smooth_query {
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
}  // namespace fr_smooth_query

namespace fr_fused_ffn {
int init_fused_ffn() noexcept;
int launch_fused_ffn_band(
    __half const* gw, __half const* gb, __half const* GW, __half const* GB,
    bool do_sub,
    __half const* O_base, int o_ring_mask,
    __half const* X_global, __half const* sub_global,
    __half const* W1, __half const* B1,
    __half const* ln1_w, __half const* ln1_b,
    __half const* fc1_W, __half const* fc1_B,
    float const* ln2_w, float const* ln2_b,
    float const* dw_w, float const* dw_b,
    __half const* fc2_W, __half const* fc2_B,
    __half* Y_out, __half* ws_scratch,
    int H, int W, int ffn_r0, int ffn_r1, int proj_r0, int proj_r1,
    cudaStream_t stream,
    float* Y_rms_out, __half const* exit_w) noexcept;
}  // namespace fr_fused_ffn

namespace fr_transformer_block {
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

// Static Gate97 graph contract: existing slots 1..20 are the packed
// Six_DuoV1 tensors. Slot 0 is pre-merge y; new slots 21 and 22 are z and
// gate. Both outputs are ordinary NHWC half activations (not RMS).
namespace gate97 {
constexpr int Z = 21, Gate = 22, Inputs = 23, Outputs = 2;
static bool format(int i, PluginTensorDesc const& t) noexcept {
    return t.format == TensorFormat::kLINEAR &&
           t.type == (i >= 15 && i <= 18 ? DataType::kFLOAT : DataType::kHALF);
}
static bool valid(int i, PluginTensorDesc const& t) noexcept {
    if (!format(i, t)) return false;
    auto const& d = t.dims;
    switch (i) {
    case 0: case Z: case Inputs: case Inputs + 1:
        return d.nbDims == 4 && d.d[0] == 1 && d.d[1] == 288 && d.d[2] == 288 && d.d[3] == 128;
    case 1: case 2: case 10: case 11: case 12: case 15: case 16: case 18: case 20: case Gate:
        return d.nbDims == 1 && d.d[0] == 128;
    case 3: return d.nbDims == 2 && d.d[0] == 448 && d.d[1] == 128;
    case 4: return d.nbDims == 1 && d.d[0] == 448;
    case 5: case 6: case 7: case 8:
        return d.nbDims == 3 && d.d[0] == 2 && d.d[1] == (i < 7 ? 64 : 1024) && d.d[2] == 8;
    case 9: case 19: return d.nbDims == 2 && d.d[0] == 128 && d.d[1] == 128;
    case 13: return d.nbDims == 2 && d.d[0] == 256 && d.d[1] == 128;
    case 14: return d.nbDims == 1 && d.d[0] == 256;
    case 17: return d.nbDims == 3 && d.d[0] == 3 && d.d[1] == 3 && d.d[2] == 128;
    default: return false;
    }
}
}  // namespace gate97

template <bool DO_SUB, bool GATE = false>
class TransformerBlockPlugin final : public IPluginV3,
                                  public IPluginV3OneCore,
                                  public IPluginV3OneBuild,
                                  public IPluginV3OneRuntime {
    static_assert(!GATE || !DO_SUB);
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
    int nb_in() const noexcept {
        if constexpr (GATE) return gate97::Inputs;
        return off_sq() + (smooth_q_head_ >= 0 ? 2 : 0) + (DO_SUB ? 1 : 0);
    }
    int nb_out() const noexcept {
        if constexpr (GATE) return gate97::Outputs;
        return (!DO_SUB && out_rms_) ? 2 : 1;
    }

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
        return new (std::nothrow) TransformerBlockPlugin<DO_SUB, GATE>(
            n_near_, near_shift_, far_shift_, half_qk_, pack_qk_, v_perm_, hwc8_, rev_, qk_norm_, out_rms_, smooth_q_head_);
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override {
        if constexpr (GATE) return "Six_DuoGate";
        return DO_SUB ? "Six_DuoExit" : "Six_DuoV1";
    }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return nb_out(); }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != nb_out() || ni != nb_in()) return 1;
        out[0] = DataType::kHALF;
        if (no == 2) out[1] = GATE ? DataType::kHALF : DataType::kFLOAT;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder& eb) noexcept override {
        if (!in || !out || ni != nb_in() || no != nb_out() || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        if constexpr (GATE) {
            if (in[gate97::Z].nbDims != 4 || in[gate97::Gate].nbDims != 1) return 1;
            out[1] = in[0];
        } else if (no == 2) {
            out[1] = in[0];
            out[1].d[3] = eb.constant(1);
        }
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        int const req_ni = nb_in();
        int const req_no = nb_out();
        if (!io || ni != req_ni || no != req_no || p < 0 || p >= req_ni + req_no) return false;
        if constexpr (GATE) return gate97::format(p, io[p].desc);
        int const of = off_ffn();
        if (p == ni+1) return !hwc8_ && io[p].desc.format == TensorFormat::kLINEAR && io[p].desc.type == DataType::kFLOAT;
        bool const is_act = (p == 0) || (DO_SUB && p == of + 12) || (p >= req_ni);
        if (is_act ? !fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        bool const is_fp32 = (p >= of + 6 && p <= of + 9);
        return io[p].desc.type == (is_fp32 ? DataType::kFLOAT : DataType::kHALF);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || ni != nb_in() || no != nb_out()) return 1;
        if constexpr (GATE) {
            if (!out) return 1;
            for (int i = 0; i < ni; ++i) if (!gate97::valid(i, in[i].desc)) return 1;
            for (int j = 0; j < no; ++j) if (!gate97::valid(ni + j, out[j].desc)) return 1;
        }
        if constexpr (DO_SUB) {
            auto const& d=in[ni-1].desc.dims;
            if (hwc8_ || d.nbDims!=2 || d.d[0]!=128 || d.d[1]!=128 ||
                in[0].desc.dims.nbDims!=4 || in[0].desc.dims.d[1]!=288 || in[0].desc.dims.d[2]!=288) return 1;
        }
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
                          PluginTensorDesc const* outDesc, int32_t nbOut) noexcept override {
        if constexpr (GATE) {
            if (!inDesc || !outDesc || nbIn != nb_in() || nbOut != nb_out()) return 1;
            for (int i = 0; i < nbIn; ++i) if (!gate97::valid(i, inDesc[i])) return 1;
            for (int j = 0; j < nbOut; ++j) if (!gate97::valid(nbIn + j, outDesc[j])) return 1;
        }
        if constexpr (DO_SUB) {
            if (!inDesc || nbIn!=nb_in() || hwc8_) return 1;
            auto const& e=inDesc[nbIn-1];
            if (e.type!=DataType::kHALF || e.format!=TensorFormat::kLINEAR || e.dims.nbDims!=2 ||
                e.dims.d[0]!=128 || e.dims.d[1]!=128) return 1;
        }
        l2_bytes_ = query_l2_bytes();
        { int dev = 0, maj = 0; if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) sm_major_ = maj; }
        // This packed block is only validated for the static SM120 plan.
        int dev4 = -1, minor4 = -1;
        if (sm_major_ != 12 || cudaGetDevice(&dev4) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor4, cudaDevAttrComputeCapabilityMinor, dev4) != cudaSuccess ||
            minor4 != 0) return 1;
        if (lg_norm_gemm_host::init_norm_gemm_attn() != 0) return 1;
        if (fr_fused_ffn::init_fused_ffn() != 0) return 1;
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
        if constexpr (GATE) {
            // Exactly one full 288x288 producer, both 1024-token far heads
            // and a full FFN. A banded/shifted path would not produce all X.
            if (plan_.bands.size() != 1 || plan_.o_ring_mask >= 0 || !d_desc_) return 1;
            auto const& b = plan_.bands.front();
            if (b.p0 != 0 || b.p1 != 288 || b.ffn_r0 != 0 || b.ffn_r1 != 288 ||
                b.proj_r0 != 0 || b.proj_r1 != 288 || b.far_off != 0 || b.far_cnt != 324) return 1;
        }
        return 0;
    }

    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace || plan_.bands.empty()) return 1;
        if constexpr (GATE) {
            if (!inDesc || !in || !out || !in[0] || !in[gate97::Z] || !in[gate97::Gate] ||
                !out[0] || !out[1] || out[0] == out[1] || out[1] == in[0] ||
                out[1] == in[gate97::Z] || out[1] == in[gate97::Gate]) return 1;
            if (n_near_ != 2 || near_shift_ || far_shift_ || hwc8_ || rev_) return 1;
        }
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int const H = static_cast<int>(inDesc[0].dims.d[hd]);
        int const W = static_cast<int>(inDesc[0].dims.d[wd]);
        if (H != last_H_ || W != last_W_ || H != 288 || W != 288 ||
            inDesc[0].dims.d[0] != 1 || plan_.bands.size() != 1 || plan_.o_ring_mask >= 0 ||
            !half_qk_ || !pack_qk_ || !v_perm_ || qk_norm_ || out_rms_ || smooth_q_head_>=0 ||
            (n_near_ != 1 && n_near_ != 2 && n_near_ != 4)) return 1;

        // In the gated path only dualwindow_gate sees y. Subsequent consumers,
        // notably BOTH the late gate projection and the skip, must read X.
        auto* X      = static_cast<__half const*>(in[0]);
        if constexpr (GATE) X = static_cast<__half const*>(out[1]);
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
        auto* const exit_w = DO_SUB ? static_cast<__half const*>(in[nb_in()-1]) : nullptr;
        if (DO_SUB && !exit_w) return 1;
        auto* sub_in = DO_SUB ? static_cast<__half const*>(in[of + 12]) : nullptr;
        int const osq = off_sq();
        auto* sq_w   = (smooth_q_head_ >= 0) ? static_cast<__half const*>(in[osq + 0]) : nullptr;
        auto* sq_b   = (smooth_q_head_ >= 0) ? static_cast<__half const*>(in[osq + 1]) : nullptr;
        auto* Y_out  = static_cast<__half*>(out[0]);
        auto* Y_rms  = (!DO_SUB && out_rms_) ? static_cast<float*>(out[1]) : nullptr;

        auto* ws_raw = static_cast<char*>(workspace);
        auto* ws_shared = reinterpret_cast<__half*>(ws_raw);
        auto* ws_o      = reinterpret_cast<__half*>(ws_raw + plan_.ws_shared);
        auto* ws_qbar   = (smooth_q_head_ >= 0) ? reinterpret_cast<float*>(ws_raw + plan_.ws_total) : nullptr;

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

            bool const use_ng_near = n_near_==2 && !nsh;
            if (use_ng_near) {
                if constexpr (GATE) {
                    if (lg_norm_gemm_host::launch_norm_gemm_near_gate(
                            static_cast<__half const*>(in[0]), ng_lw, ng_lb, ng_W, ng_B,
                            pq_n, pk_n, ws_shared, ws_o,
                            static_cast<__half const*>(in[gate97::Z]),
                            static_cast<__half const*>(in[gate97::Gate]),
                            static_cast<__half*>(out[1]), stream) != 0) return 1;
                } else if (lg_norm_gemm_host::launch_norm_gemm_near_any(
                        n_near_, nsh, X, ng_lw, ng_lb, ng_W, ng_B, pq_n, pk_n, ws_shared, ws_o, H, W, stream) != 0) {
                    return 1;
                }
                if (nf > 0 && bs.far_cnt > 0) {
                    fr_attn_far_host::launch_w32_band(
                        nf, fsh_flag, half_qk_, eff_pack, v_perm_,
                        ws_shared, pq_f, pk_f, d_desc_ + bs.far_off, bs.far_cnt, ws_o,
                        H, W, 0, M_band, -1, stream);
                }
            } else {
            __half const* X_band = X + static_cast<size_t>(bs.p0) * W * 128u;
            if (lg_norm_gemm_host::launch_norm_gemm_attn(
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
                        if (fr_smooth_query::launch_smooth_q_w32_band(
                                ws_shared, X_band, ng_lw, ng_lb, sq_w, sq_b, ws_qbar,
                                H, W, bs.p0, bs.r0, bs.r1, eff_pack, smooth_q_head_, aux_stream_) != 0) {
                            return 1;
                        }
                    }
                    fr_attn_far_host::launch_w32_band(
                        nf, fsh_flag, half_qk_, eff_pack, v_perm_,
                        ws_shared, pq_f, pk_f, d_desc_ + bs.far_off, bs.far_cnt, ws_o,
                        H, W, bs.p0, M_band, plan_.o_ring_mask, aux_stream_);
                    if (half_qk_) {
                        lg_attn_near_host::launch_near_band(
                            n_near_, nsh, eff_pack, v_perm_,
                            ws_shared, pq_n, pk_n, ws_o, H, W,
                            bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
                    } else {
                        fr_bifocal_attn::launch_near_fp32qk_band(
                            n_near_, nsh, eff_pack, v_perm_,
                            ws_shared, pq_n, pk_n, ws_o, H, W,
                            bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
                    }
                    if (cudaEventRecord(ev_done_, aux_stream_) != cudaSuccess) return 1;
                    if (cudaStreamWaitEvent(stream, ev_done_, 0) != cudaSuccess) return 1;
                } else if (do_far) {
                    if (smooth_q_head_ >= 0) {
                        if (fr_smooth_query::launch_smooth_q_w32_band(
                                ws_shared, X_band, ng_lw, ng_lb, sq_w, sq_b, ws_qbar,
                                H, W, bs.p0, bs.r0, bs.r1, eff_pack, smooth_q_head_, stream) != 0) {
                            return 1;
                        }
                    }
                    fr_attn_far_host::launch_w32_band(
                        nf, fsh_flag, half_qk_, eff_pack, v_perm_,
                        ws_shared, pq_f, pk_f, d_desc_ + bs.far_off, bs.far_cnt, ws_o,
                        H, W, bs.p0, M_band, plan_.o_ring_mask, stream);
                } else if (do_near) {
                    if (half_qk_) {
                        lg_attn_near_host::launch_near_band(
                            n_near_, nsh, eff_pack, v_perm_,
                            ws_shared, pq_n, pk_n, ws_o, H, W,
                            bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
                    } else {
                        fr_bifocal_attn::launch_near_fp32qk_band(
                            n_near_, nsh, eff_pack, v_perm_,
                            ws_shared, pq_n, pk_n, ws_o, H, W,
                            bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
                    }
                }
            } else if (nwin_band > 0) {
                fr_bifocal_attn::launch_near4_band(
                    nsh, half_qk_, eff_pack, v_perm_,
                    ws_shared, pq_n, pk_n, ws_o, H, W,
                    bs.wy0, nwin_band, bs.p0, M_band, plan_.o_ring_mask, stream);
            }
            }

            if (bs.ffn_r1 > bs.ffn_r0) {
                bool const can_fuse_rms = (Y_rms != nullptr) && (B == 1) && (plan_.o_ring_mask < 0)
                                       && (bs.ffn_r0 == 0) && (bs.ffn_r1 == H) && (bs.proj_r0 == 0) && (bs.proj_r1 == H);
                if (Y_rms && !can_fuse_rms) return 1;
                if (fr_fused_ffn::launch_fused_ffn_band(
                        ng_lw, ng_lb, ng_W + 320*128, ng_B + 320,
                        DO_SUB, ws_o, plan_.o_ring_mask, X, sub_in,
                        p_W1, p_B1, ln1_w, ln1_b, fc1_W, fc1_B,
                        ln2_w, ln2_b, dw_w, dw_b, fc2_W, fc2_B,
                        Y_out, ws_shared, H, W,
                        bs.ffn_r0, bs.ffn_r1, bs.proj_r0, bs.proj_r1, stream,
                        can_fuse_rms ? Y_rms : nullptr, exit_w) != 0) {
                    return 1;
                }
            }
        }
        if (Y_rms != nullptr && !(B == 1 && plan_.o_ring_mask < 0)) {
            return 1; // FR316 requires fused scalar output, not a normalized map.
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

template <bool DO_SUB, bool GATE = false>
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
        if constexpr (GATE) return "Six_DuoGate";
        return DO_SUB ? "Six_DuoExit" : "Six_DuoV1";
    }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t nn = 2, ns = 0, fs = 0, hq = 1, pq = 1, vp = 1, h8 = 1, rv = 0, qn = 0, orms = 0, sqh = -1;
        if constexpr (GATE) {
            if (!fc || !fc->fields || fc->nbFields <= 0) return nullptr;
        }
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                if constexpr (GATE) {
                    auto const& f = fc->fields[i];
                    if (!f.name || !f.data || f.type != PluginFieldType::kINT32 || f.length != 1) return nullptr;
                }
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
                else if constexpr (GATE) return nullptr;
            }
        }
        if constexpr (GATE) {
            if (nn != 2 || ns != 0 || fs != 0 || hq != 1 || pq != 1 || vp != 1 || h8 != 0 ||
                rv != 0 || qn != 0 || orms != 0 || sqh != -1) return nullptr;
        }
        return new (std::nothrow) TransformerBlockPlugin<DO_SUB, GATE>(nn, ns, fs, hq, pq, vp, h8, rv, qn, orms, sqh);
    }
};

static TransformerBlockCreator<false> g_sb_add;
static TransformerBlockCreator<true>  g_sb_sub;
static TransformerBlockCreator<false, true> g_sb_gate;

}  // namespace fr_transformer_block

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_transformer_block(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const list[] = {
        &fr_transformer_block::g_sb_add,
        &fr_transformer_block::g_sb_sub,
        &fr_transformer_block::g_sb_gate,
    };
    nb = 3;
    return list;
}
