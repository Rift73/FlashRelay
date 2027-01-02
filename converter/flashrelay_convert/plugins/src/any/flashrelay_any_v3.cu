#include "any_common.cuh"
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <algorithm>
#include <cstring>
#include <new>
#include <vector>

using namespace nvinfer1;

namespace fr_any_v3 {

static inline bool read_i32_field(PluginField const& f, int32_t& dst) noexcept {
    if (!f.name || !f.data || f.type != PluginFieldType::kINT32 || f.length != 1) return false;
    std::memcpy(&dst, f.data, sizeof(int32_t));
    return true;
}

static inline bool read_f32_field(PluginField const& f, float& dst) noexcept {
    if (!f.name || !f.data || f.type != PluginFieldType::kFLOAT32 || f.length != 1) return false;
    std::memcpy(&dst, f.data, sizeof(float));
    return std::isfinite(dst);
}

// =========================================================================================
// L2 Horizontal Band Scheduler
// =========================================================================================

struct BandSpec {
    int r0{0}, r1{0}, p0{0}, p1{0}, wy0{0}, wy1{0}, far_off{0}, far_cnt{0}, ffn_r0{0}, ffn_r1{0}, proj_r0{0}, proj_r1{0};
};
struct BlockPlan {
    std::vector<BandSpec> bands;
    std::vector<int4> far_descs;
    int ring_H{0}, o_ring_mask{-1};
    size_t ws_shared{0}, ws_o{0}, ws_total{0};
};

static void build_plan(
    BlockPlan& plan, int H, int W, int n_near, int near_shift, int far_shift,
    int l2_bytes, int budget_pct, bool reverse_order) {
    plan.bands.clear(); plan.far_descs.clear();
    plan.ring_H = 0; plan.o_ring_mask = -1;
    plan.ws_shared = plan.ws_o = plan.ws_total = 0;
    if (H <= 0 || W <= 0) return;

    int const nf = 4 - n_near;
    int const nsh = near_shift ? 4 : 0;
    int const fsh = far_shift ? 16 : 0;
    size_t const row_qkvg = static_cast<size_t>(W) * 448u * sizeof(__half);
    size_t const full_qkvg = static_cast<size_t>(H) * row_qkvg;

    bool single_band = false;
    int target_h = 128;
    if (l2_bytes < 16 * 1024 * 1024 || H <= 64 ||
        full_qkvg <= (static_cast<size_t>(l2_bytes) * 85u) / 100u) {
        single_band = true;
    } else {
        size_t const budget = (static_cast<size_t>(l2_bytes) * static_cast<size_t>(budget_pct)) / 100u;
        int est = static_cast<int>(budget / row_qkvg);
        target_h = (nf > 0) ? std::max(64, (est / 32) * 32) : std::max(32, (est / 8) * 8);
        if (target_h >= H) single_band = true;
    }

    std::vector<int> bounds;
    bounds.push_back(0);
    if (!single_band) {
        if (nf > 0) {
            std::vector<int> fcuts;
            for (int oy = -fsh + 32; oy < H; oy += 32) if (oy > 0) fcuts.push_back(oy);
            int cur = 0;
            while (H - cur > target_h + 16) {
                int best = -1, best_err = 1 << 30, goal = cur + target_h;
                for (int c : fcuts) {
                    if (c <= cur + 31 || H - c < 32) continue;
                    int err = std::abs(c - goal);
                    if (err < best_err || (err == best_err && c > best)) { best_err = err; best = c; }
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
        pband[pb].r0 = bounds[pb]; pband[pb].r1 = bounds[pb + 1];
        pband[pb].wy0 = 1 << 30;   pband[pb].wy1 = 0;
    }

    int const nh_far = (H + fsh + 31) >> 5;
    int const pb_far = nh_far * 32 - H - fsh;
    std::vector<std::vector<int>> band_far_oys(B);
    std::vector<std::vector<int4>> band_descs(B);
    if (nf > 0) {
        for (int oy = -fsh; oy < H; oy += 32) {
            int const y_first = std::max(0, oy), y_end = std::min(H, oy + 32);
            if (y_end <= y_first) continue;
            int owner = B - 1;
            for (int pb = 0; pb < B; ++pb) if (y_first >= bounds[pb] && y_first < bounds[pb + 1]) { owner = pb; break; }
            band_far_oys[owner].push_back(oy);
            for (int ox = -fsh; ox < W; ox += 32) {
                int const y0 = oy < 0 ? -oy : 0, x0 = ox < 0 ? -ox : 0;
                int const y1 = (H - oy < 32) ? (H - oy) : 32, x1 = (W - ox < 32) ? (W - ox) : 32;
                int const vh = y1 - y0, vw = x1 - x0, valid = vh * vw;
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
        int const y_first = std::max(0, oy), y_last = std::min(H, oy + 8) - 1;
        if (y_last < y_first) continue;
        int const key_y = rev ? y_first : y_last;
        int owner = B - 1;
        for (int pb = 0; pb < B; ++pb) if (key_y >= bounds[pb] && key_y < bounds[pb + 1]) { owner = pb; break; }
        pband[owner].wy0 = std::min(pband[owner].wy0, wy);
        pband[owner].wy1 = std::max(pband[owner].wy1, wy + 1);
    }
    for (int pb = 0; pb < B; ++pb) if (pband[pb].wy0 > pband[pb].wy1) { pband[pb].wy0 = pband[pb].wy1 = 0; }

    plan.bands.resize(B);
    size_t max_qkvg = 0, max_ffn = 0;
    int max_live_span = 0;

    if (!rev) {
        int prev_o_done = 0, prev_ffn_end = 0;
        for (int bi = 0; bi < B; ++bi) {
            int const pb = bi;
            auto& bs = plan.bands[bi];
            bs = pband[pb];
            bs.far_off = static_cast<int>(plan.far_descs.size());
            bs.far_cnt = static_cast<int>(band_descs[pb].size());
            plan.far_descs.insert(plan.far_descs.end(), band_descs[pb].begin(), band_descs[pb].end());

            int min_ry = H, max_ry = -1;
            for (int oy : band_far_oys[pb])
                for (int dy = 0; dy < 32; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, fsh, pb_far);
                    min_ry = std::min(min_ry, ry); max_ry = std::max(max_ry, ry);
                }
            for (int wy = bs.wy0; wy < bs.wy1; ++wy) {
                int const oy = wy * 8 - nsh;
                for (int dy = 0; dy < 8; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, nsh, pb_near);
                    min_ry = std::min(min_ry, ry); max_ry = std::max(max_ry, ry);
                }
            }
            if (min_ry > max_ry) { min_ry = bs.r0; max_ry = bs.r1 - 1; }
            bs.p0 = min_ry; bs.p1 = max_ry + 1;
            max_qkvg = std::max(max_qkvg, static_cast<size_t>(bs.p1 - bs.p0) * row_qkvg);

            int next_near_min_y = H;
            for (int pb2 = pb + 1; pb2 < B; ++pb2)
                if (pband[pb2].wy1 > pband[pb2].wy0)
                    next_near_min_y = std::min(next_near_min_y, std::max(0, pband[pb2].wy0 * 8 - nsh));
            int const o_done = (bi + 1 == B) ? H : std::min(bs.r1, next_near_min_y);

            bs.ffn_r0 = prev_ffn_end;
            bs.ffn_r1 = (bi + 1 == B) ? H : std::max(bs.ffn_r0, o_done - 1);
            if (bs.ffn_r1 > bs.ffn_r0) {
                bs.proj_r0 = std::max(0, bs.ffn_r0 - 1);
                bs.proj_r1 = std::min(H, bs.ffn_r1 + 1);
                size_t const fr_in = static_cast<size_t>(bs.ffn_r1 - bs.ffn_r0);
                size_t const fr_pr = static_cast<size_t>(bs.proj_r1 - bs.proj_r0);
                max_ffn = std::max(max_ffn,
                    align256(fr_in * W * 128u * 2u) + align256(fr_in * W * 128u * 2u) + align256(fr_pr * W * 128u * 2u));
            } else {
                bs.proj_r0 = bs.proj_r1 = bs.ffn_r0;
            }
            int const live_lo = std::min(bs.ffn_r1 > bs.ffn_r0 ? bs.proj_r0 : prev_o_done, prev_o_done);
            int const live_hi = bs.r1 - 1;
            if (live_hi >= live_lo) max_live_span = std::max(max_live_span, live_hi - live_lo + 1);
            prev_o_done = o_done; prev_ffn_end = bs.ffn_r1;
        }
    } else {
        int prev_o_done_lo = H, prev_ffn_r0 = H;
        for (int bi = 0; bi < B; ++bi) {
            int const pb = B - 1 - bi;
            auto& bs = plan.bands[bi];
            bs = pband[pb];
            bs.far_off = static_cast<int>(plan.far_descs.size());
            bs.far_cnt = static_cast<int>(band_descs[pb].size());
            plan.far_descs.insert(plan.far_descs.end(), band_descs[pb].begin(), band_descs[pb].end());

            int min_ry = H, max_ry = -1;
            for (int oy : band_far_oys[pb])
                for (int dy = 0; dy < 32; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, fsh, pb_far);
                    min_ry = std::min(min_ry, ry); max_ry = std::max(max_ry, ry);
                }
            for (int wy = bs.wy0; wy < bs.wy1; ++wy) {
                int const oy = wy * 8 - nsh;
                for (int dy = 0; dy < 8; ++dy) {
                    int const ry = mirror_idx_pad_host(oy + dy, H, nsh, pb_near);
                    min_ry = std::min(min_ry, ry); max_ry = std::max(max_ry, ry);
                }
            }
            if (min_ry > max_ry) { min_ry = bs.r0; max_ry = bs.r1 - 1; }
            bs.p0 = min_ry; bs.p1 = max_ry + 1;
            max_qkvg = std::max(max_qkvg, static_cast<size_t>(bs.p1 - bs.p0) * row_qkvg);

            int later_near_max_end = 0;
            for (int pb2 = 0; pb2 < pb; ++pb2)
                if (pband[pb2].wy1 > pband[pb2].wy0)
                    later_near_max_end = std::max(later_near_max_end, std::min(H, (pband[pb2].wy1 - 1) * 8 - nsh + 8));
            int const o_done_lo = (bi + 1 == B) ? 0 : std::max(bs.r0, later_near_max_end);

            bs.ffn_r1 = prev_ffn_r0;
            bs.ffn_r0 = (bi + 1 == B) ? 0 : std::min(bs.ffn_r1, o_done_lo + 1);
            if (bs.ffn_r1 > bs.ffn_r0) {
                bs.proj_r0 = std::max(0, bs.ffn_r0 - 1);
                bs.proj_r1 = std::min(H, bs.ffn_r1 + 1);
                size_t const fr_in = static_cast<size_t>(bs.ffn_r1 - bs.ffn_r0);
                size_t const fr_pr = static_cast<size_t>(bs.proj_r1 - bs.proj_r0);
                max_ffn = std::max(max_ffn,
                    align256(fr_in * W * 128u * 2u) + align256(fr_in * W * 128u * 2u) + align256(fr_pr * W * 128u * 2u));
            } else {
                bs.proj_r0 = bs.proj_r1 = bs.ffn_r1;
            }
            int const near_hi = (bs.wy1 > bs.wy0) ? std::min(H, (bs.wy1 - 1) * 8 - nsh + 8) : bs.r1;
            int const live_lo = bs.r0;
            int const live_hi = std::max({bs.r1 - 1, near_hi - 1, (bs.ffn_r1 > bs.ffn_r0 ? bs.proj_r1 - 1 : prev_o_done_lo - 1), prev_o_done_lo - 1});
            if (live_hi >= live_lo) max_live_span = std::max(max_live_span, live_hi - live_lo + 1);
            prev_o_done_lo = o_done_lo; prev_ffn_r0 = bs.ffn_r0;
        }
    }

    if (B == 1) {
        plan.ring_H = 0; plan.o_ring_mask = -1;
        plan.ws_o = align256(static_cast<size_t>(H) * W * 128u * sizeof(__half));
    } else {
        int const rh = next_pow2(max_live_span + 4);
        if (rh >= H) {
            plan.ring_H = 0; plan.o_ring_mask = -1;
            plan.ws_o = align256(static_cast<size_t>(H) * W * 128u * sizeof(__half));
        } else {
            plan.ring_H = rh; plan.o_ring_mask = rh - 1;
            plan.ws_o = align256(static_cast<size_t>(rh) * W * 128u * sizeof(__half));
        }
    }
    plan.ws_shared = align256(std::max(max_qkvg, max_ffn));
    plan.ws_total = plan.ws_shared + plan.ws_o;
}

// =========================================================================================
// PLUGIN 1: FR_AnyStdBlock (21 inputs -> 1 output)
// =========================================================================================

class StdBlockPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_near_{2}, near_shift_{0}, far_shift_{0}, half_qk_near_{1}, half_qk_far_{1}, rev_{0};
    PluginField f_[6];
    PluginFieldCollection fc_{6, f_};
    int l2_bytes_{64 * 1024 * 1024};
    int4* d_desc_{nullptr};
    int d_desc_cap_{0};
    int last_H_{0}, last_W_{0};
    BlockPlan plan_;

    void init_f() noexcept {
        f_[0] = {"n_near",       &n_near_,       PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift",   &near_shift_,   PluginFieldType::kINT32, 1};
        f_[2] = {"far_shift",    &far_shift_,    PluginFieldType::kINT32, 1};
        f_[3] = {"half_qk_near", &half_qk_near_, PluginFieldType::kINT32, 1};
        f_[4] = {"half_qk_far",  &half_qk_far_,  PluginFieldType::kINT32, 1};
        f_[5] = {"rev",          &rev_,          PluginFieldType::kINT32, 1};
    }

    template <typename ActT>
    void run_typed(void const* const* in, void* const* out, void* workspace, int H, int W, cudaStream_t stream) noexcept {
        int const nf = 4 - n_near_;
        int const nsh = near_shift_ ? 4 : 0;
        int const fsh = far_shift_ ? 16 : 0;
        int const nw_near = (W + nsh + 7) >> 3;
        int const near_hq = half_qk_near_ ? 1 : 0;
        int const far_hq  = half_qk_far_  ? 1 : 0;

        auto* ws_raw    = static_cast<char*>(workspace);
        auto* ws_shared = reinterpret_cast<__half*>(ws_raw);
        auto* ws_o      = reinterpret_cast<__half*>(ws_raw + plan_.ws_shared);

        auto const* X      = static_cast<ActT const*>(in[0]);
        auto const* ln1_w  = static_cast<float const*>(in[1]);
        auto const* ln1_b  = static_cast<float const*>(in[2]);
        auto const* W_qkvg = static_cast<__half const*>(in[3]);
        auto const* B_qkvg = static_cast<float const*>(in[4]);
        auto const* pq_n   = static_cast<__half const*>(in[5]);
        auto const* pk_n   = static_cast<__half const*>(in[6]);
        auto const* pq_f   = static_cast<__half const*>(in[7]);
        auto const* pk_f   = static_cast<__half const*>(in[8]);
        auto const* W_proj = static_cast<__half const*>(in[9]);
        auto const* B_proj = static_cast<float const*>(in[10]);
        auto const* ln2_w  = static_cast<float const*>(in[11]);
        auto const* ln2_b  = static_cast<float const*>(in[12]);
        auto const* W_fc1  = static_cast<__half const*>(in[13]);
        auto const* B_fc1  = static_cast<float const*>(in[14]);
        auto const* lng_w  = static_cast<float const*>(in[15]);
        auto const* lng_b  = static_cast<float const*>(in[16]);
        auto const* dw_w   = static_cast<float const*>(in[17]);
        auto const* dw_b   = static_cast<float const*>(in[18]);
        auto const* W_fc2  = static_cast<__half const*>(in[19]);
        auto const* B_fc2  = static_cast<float const*>(in[20]);
        auto* Y            = static_cast<ActT*>(out[0]);

        for (size_t bi = 0; bi < plan_.bands.size(); ++bi) {
            auto const& bs = plan_.bands[bi];
            int const M_band = (bs.p1 - bs.p0) * W;
            launch_k1_ln_qkvg<ActT>(X, ln1_w, ln1_b, W_qkvg, B_qkvg, ws_shared, bs.p0 * W, M_band, stream);

            if (nf > 0 && bs.far_cnt > 0) {
                launch_far_disp(nf, fsh, far_hq, ws_shared, pq_f, pk_f,
                                d_desc_ + bs.far_off, bs.far_cnt, ws_o, H, W, bs.p0, plan_.o_ring_mask, stream);
            }
            int const nwin_band = (bs.wy1 - bs.wy0) * nw_near;
            if (nwin_band > 0) {
                launch_near_disp(n_near_, nsh, near_hq, ws_shared, pq_n, pk_n, ws_o, H, W,
                                 bs.wy0, nwin_band, bs.p0, plan_.o_ring_mask, stream);
            }
            if (bs.ffn_r1 > bs.ffn_r0) {
                int const M_proj = (bs.proj_r1 - bs.proj_r0) * W;
                int const M_ffn  = (bs.ffn_r1 - bs.ffn_r0) * W;
                size_t const off_a  = align256(static_cast<size_t>(M_ffn) * 128u * sizeof(ActT));
                size_t const off_gn = off_a + align256(static_cast<size_t>(M_ffn) * 128u * sizeof(__half));
                auto* z_in  = reinterpret_cast<ActT*>(ws_raw);
                auto* a_in  = reinterpret_cast<__half*>(ws_raw + off_a);
                auto* gn_pr = reinterpret_cast<__half*>(ws_raw + off_gn);

                launch_k3_proj_ln2_fc1<ActT, false>(
                    ws_o, nullptr, nullptr, X, W_proj, B_proj, ln2_w, ln2_b, W_fc1, B_fc1, lng_w, lng_b,
                    z_in, a_in, gn_pr, H, W, bs.proj_r0, M_proj, (bs.ffn_r0 - bs.proj_r0) * W, M_ffn,
                    plan_.o_ring_mask, n_near_, stream);

                launch_k4_spatial_dw_fc2_res<ActT>(
                    a_in, gn_pr, z_in, dw_w, dw_b, W_fc2, B_fc2, Y, H, W,
                    bs.ffn_r0, bs.ffn_r1, bs.proj_r0, bs.proj_r1, stream);
            }
        }
    }

public:
    StdBlockPlugin(int32_t nn = 2, int32_t ns = 0, int32_t fs = 0, int32_t hqn = 1, int32_t hqf = 1, int32_t rv = 0)
        : n_near_(nn), near_shift_(ns), far_shift_(fs), half_qk_near_(hqn), half_qk_far_(hqf), rev_(rv) { init_f(); }
    ~StdBlockPlugin() override { if (d_desc_) cudaFree(d_desc_); }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) StdBlockPlugin(n_near_, near_shift_, far_shift_, half_qk_near_, half_qk_far_, rev_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyStdBlock"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 21) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 21 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 21 || no != 1 || p < 0 || p >= 22) return false;
        if (io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 21) return dt == io[0].desc.type;
        bool const is_f16_w = (p == 3 || p == 5 || p == 6 || p == 7 || p == 8 || p == 9 || p == 13 || p == 19);
        return dt == (is_f16_w ? DataType::kHALF : DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 21 || no != 1) return 1;
        if (n_near_ != 1 && n_near_ != 2 && n_near_ != 4) return 1;
        if (in[0].desc.dims.nbDims != 4 || in[0].desc.dims.d[0] != 1 || in[0].desc.dims.d[3] != 128) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const minH = static_cast<int>(in[0].min.d[1] > 0 ? in[0].min.d[1] : in[0].desc.dims.d[1]);
        int const minW = static_cast<int>(in[0].min.d[2] > 0 ? in[0].min.d[2] : in[0].desc.dims.d[2]);
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        if (minH == maxH && minW == maxW) {
            BlockPlan p;
            build_plan(p, maxH, maxW, n_near_, near_shift_, far_shift_, query_l2_bytes(), 62, rev_ != 0);
            return p.ws_total;
        }
        size_t const mt = static_cast<size_t>(maxH) * maxW;
        return align256(mt * 448u * 2u) + align256(mt * 128u * 2u);
    }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni, PluginTensorDesc const*, int32_t) noexcept override {
        if (!in || ni != 21) return 1;
        if (!init_fast_smem_attrs()) return 1;
        l2_bytes_ = query_l2_bytes();
        int const H = static_cast<int>(in[0].dims.d[1]), W = static_cast<int>(in[0].dims.d[2]);
        if (H > 0 && W > 0 && (H != last_H_ || W != last_W_ || (n_near_ < 4 && !d_desc_))) {
            build_plan(plan_, H, W, n_near_, near_shift_, far_shift_, l2_bytes_, 62, rev_ != 0);
            int const nt = static_cast<int>(plan_.far_descs.size());
            if (n_near_ < 4 && nt > 0) {
                if (nt > d_desc_cap_) {
                    if (d_desc_) { cudaFree(d_desc_); d_desc_ = nullptr; d_desc_cap_ = 0; }
                    if (cudaMalloc(&d_desc_, static_cast<size_t>(nt) * sizeof(int4)) != cudaSuccess) return 1;
                    d_desc_cap_ = nt;
                }
                if (cudaMemcpy(d_desc_, plan_.far_descs.data(), static_cast<size_t>(nt) * sizeof(int4), cudaMemcpyHostToDevice) != cudaSuccess)
                    return 1;
            }
            last_H_ = H; last_W_ = W;
        }
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace || plan_.bands.empty()) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]), W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) run_typed<__nv_bfloat16>(in, out, workspace, H, W, stream);
        else                                   run_typed<__half>(in, out, workspace, H, W, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class StdBlockCreator final : public IPluginCreatorV3One {
    PluginField f_[7];
    PluginFieldCollection fc_{7, f_};
public:
    StdBlockCreator() {
        f_[0] = {"n_near",       nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift",   nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"far_shift",    nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"half_qk",      nullptr, PluginFieldType::kINT32, 1};
        f_[4] = {"half_qk_near", nullptr, PluginFieldType::kINT32, 1};
        f_[5] = {"half_qk_far",  nullptr, PluginFieldType::kINT32, 1};
        f_[6] = {"rev",          nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_AnyStdBlock"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t nn = 2, ns = 0, fs = 0, hqn = 1, hqf = 1, rv = 0;
        bool has_hqn = false, has_hqf = false;
        int32_t legacy_hq = 1;
        bool has_legacy = false;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "n_near")) nn = v;
                else if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
                else if (!std::strcmp(fc->fields[i].name, "far_shift")) fs = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) { legacy_hq = v; has_legacy = true; }
                else if (!std::strcmp(fc->fields[i].name, "half_qk_near")) { hqn = v; has_hqn = true; }
                else if (!std::strcmp(fc->fields[i].name, "half_qk_far")) { hqf = v; has_hqf = true; }
                else if (!std::strcmp(fc->fields[i].name, "rev")) rv = v;
            }
        }
        if (has_legacy) {
            if (!has_hqn) hqn = (legacy_hq == 1 || legacy_hq == 3) ? 1 : 0;
            if (!has_hqf) hqf = (legacy_hq != 0) ? 1 : 0;
        }
        return new (std::nothrow) StdBlockPlugin(nn, ns, fs, hqn, hqf, rv);
    }
};

// =========================================================================================
// PLUGIN 2: FR_AnyLnQkvg (5 inputs -> 1 FP16 output, used on the 9 IET blocks)
// =========================================================================================

class LnQkvgPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) LnQkvgPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyLnQkvg"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 5) return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 5 || no != 1) return 1;
        out[0] = in[0];
        out[0].d[3] = b.constant(448);
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 5 || no != 1 || p < 0 || p >= 6 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 3 || p == 5) return dt == DataType::kHALF;
        return dt == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 5 || no != 1) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        return init_fast_smem_attrs() ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[1]) * static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) {
            launch_k1_ln_qkvg<__nv_bfloat16>(
                static_cast<__nv_bfloat16 const*>(in[0]), static_cast<float const*>(in[1]), static_cast<float const*>(in[2]),
                static_cast<__half const*>(in[3]), static_cast<float const*>(in[4]), static_cast<__half*>(out[0]), 0, M, stream);
        } else {
            launch_k1_ln_qkvg<__half>(
                static_cast<__half const*>(in[0]), static_cast<float const*>(in[1]), static_cast<float const*>(in[2]),
                static_cast<__half const*>(in[3]), static_cast<float const*>(in[4]), static_cast<__half*>(out[0]), 0, M, stream);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class LnQkvgCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyLnQkvg"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) LnQkvgPlugin();
    }
};

// =========================================================================================
// PLUGIN 3: FR_AnyIetPostFFN (17 inputs -> 1 output, fuses W8 + IET-unpack + Proj + FFN)
// =========================================================================================

class IetPostFFNPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_near_{2}, near_shift_{0}, half_qk_near_{1};
    PluginField f_[3];
    PluginFieldCollection fc_{3, f_};
    int l2_bytes_{64 * 1024 * 1024};

    void init_f() noexcept {
        f_[0] = {"n_near",       &n_near_,       PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift",   &near_shift_,   PluginFieldType::kINT32, 1};
        f_[2] = {"half_qk_near", &half_qk_near_, PluginFieldType::kINT32, 1};
    }

    static int pick_strip(int H, int W, int l2) noexcept {
        size_t const row_b = static_cast<size_t>(W) * 384u * 2u;
        if (static_cast<size_t>(H) * row_b <= (static_cast<size_t>(l2) * 40u) / 100u) return H;
        int s = static_cast<int>(((static_cast<size_t>(l2) * 35u) / 100u) / row_b);
        s = std::max(32, ((s - 2) / 8) * 8);
        return (s >= H) ? H : s;
    }

    template <typename ActT>
    void run_typed(void const* const* in, void* const* out, void* workspace, int H, int W, cudaStream_t stream) noexcept {
        int const nsh = near_shift_ ? 4 : 0;
        int const nh_n = (H + nsh + 7) >> 3, nw_n = (W + nsh + 7) >> 3;

        size_t const ws_o_bytes = align256(static_cast<size_t>(H) * W * 128u * sizeof(__half));
        auto* ws_raw = static_cast<char*>(workspace);
        auto* ws_o   = reinterpret_cast<__half*>(ws_raw);
        auto* ws_ffn = ws_raw + ws_o_bytes;

        auto const* X      = static_cast<ActT const*>(in[0]);
        auto const* qkvg   = static_cast<__half const*>(in[1]);
        auto const* pq_n   = static_cast<__half const*>(in[2]);
        auto const* pk_n   = static_cast<__half const*>(in[3]);
        auto const* o_far  = static_cast<__half const*>(in[4]);
        auto const* W_proj = static_cast<__half const*>(in[5]);
        auto const* B_proj = static_cast<float const*>(in[6]);
        auto const* ln2_w  = static_cast<float const*>(in[7]);
        auto const* ln2_b  = static_cast<float const*>(in[8]);
        auto const* W_fc1  = static_cast<__half const*>(in[9]);
        auto const* B_fc1  = static_cast<float const*>(in[10]);
        auto const* lng_w  = static_cast<float const*>(in[11]);
        auto const* lng_b  = static_cast<float const*>(in[12]);
        auto const* dw_w   = static_cast<float const*>(in[13]);
        auto const* dw_b   = static_cast<float const*>(in[14]);
        auto const* W_fc2  = static_cast<__half const*>(in[15]);
        auto const* B_fc2  = static_cast<float const*>(in[16]);
        auto* Y            = static_cast<ActT*>(out[0]);

        launch_near_disp(n_near_, nsh, half_qk_near_ ? 1 : 0, qkvg, pq_n, pk_n, ws_o, H, W, 0, nh_n * nw_n, 0, -1, stream);

        int const sh = pick_strip(H, W, l2_bytes_);
        for (int ffn_r0 = 0; ffn_r0 < H; ffn_r0 += sh) {
            int const ffn_r1  = std::min(H, ffn_r0 + sh);
            int const proj_r0 = std::max(0, ffn_r0 - 1);
            int const proj_r1 = std::min(H, ffn_r1 + 1);
            int const M_proj  = (proj_r1 - proj_r0) * W;
            int const M_ffn   = (ffn_r1 - ffn_r0) * W;
            size_t const off_a  = align256(static_cast<size_t>(M_ffn) * 128u * sizeof(ActT));
            size_t const off_gn = off_a + align256(static_cast<size_t>(M_ffn) * 128u * sizeof(__half));
            auto* z_in  = reinterpret_cast<ActT*>(ws_ffn);
            auto* a_in  = reinterpret_cast<__half*>(ws_ffn + off_a);
            auto* gn_pr = reinterpret_cast<__half*>(ws_ffn + off_gn);

            launch_k3_proj_ln2_fc1<ActT, true>(
                ws_o, o_far, qkvg, X, W_proj, B_proj, ln2_w, ln2_b, W_fc1, B_fc1, lng_w, lng_b,
                z_in, a_in, gn_pr, H, W, proj_r0, M_proj, (ffn_r0 - proj_r0) * W, M_ffn, -1, n_near_, stream);

            launch_k4_spatial_dw_fc2_res<ActT>(
                a_in, gn_pr, z_in, dw_w, dw_b, W_fc2, B_fc2, Y, H, W,
                ffn_r0, ffn_r1, proj_r0, proj_r1, stream);
        }
    }

public:
    IetPostFFNPlugin(int32_t nn = 2, int32_t ns = 0, int32_t hqn = 1) : n_near_(nn), near_shift_(ns), half_qk_near_(hqn) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) IetPostFFNPlugin(n_near_, near_shift_, half_qk_near_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyIetPostFFN"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 17) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 17 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 17 || no != 1 || p < 0 || p >= 18 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 17) return dt == io[0].desc.type;
        bool const is_f16 = (p == 1 || p == 2 || p == 3 || p == 4 || p == 5 || p == 9 || p == 15);
        return dt == (is_f16 ? DataType::kHALF : DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 17 || no != 1) return 1;
        if (n_near_ != 1 && n_near_ != 2 && n_near_ != 4) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const mt = static_cast<size_t>(maxH) * maxW;
        return align256(mt * 128u * 2u) + 3u * align256(mt * 128u * 2u);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        if (!init_fast_smem_attrs()) return 1;
        l2_bytes_ = query_l2_bytes();
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]), W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) run_typed<__nv_bfloat16>(in, out, workspace, H, W, stream);
        else                                   run_typed<__half>(in, out, workspace, H, W, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class IetPostFFNCreator final : public IPluginCreatorV3One {
    PluginField f_[4];
    PluginFieldCollection fc_{4, f_};
public:
    IetPostFFNCreator() {
        f_[0] = {"n_near",       nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"near_shift",   nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"half_qk",      nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"half_qk_near", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_AnyIetPostFFN"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t nn = 2, ns = 0, hqn = 1;
        bool has_hqn = false;
        int32_t legacy_hq = 1;
        bool has_legacy = false;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "n_near")) nn = v;
                else if (!std::strcmp(fc->fields[i].name, "near_shift")) ns = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) { legacy_hq = v; has_legacy = true; }
                else if (!std::strcmp(fc->fields[i].name, "half_qk_near")) { hqn = v; has_hqn = true; }
            }
        }
        if (!has_hqn && has_legacy) hqn = (legacy_hq == 1 || legacy_hq == 3) ? 1 : 0;
        return new (std::nothrow) IetPostFFNPlugin(nn, ns, hqn);
    }
};

// =========================================================================================
// PLUGIN 4: FR_AnyStandaloneFFN (11 inputs -> 1 output, fuses X + FFN(LN(X)))
// =========================================================================================

class StandaloneFFNPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
    int l2_bytes_{64 * 1024 * 1024};

    template <typename ActT>
    void run_typed(void const* const* in, void* const* out, void* workspace, int H, int W, cudaStream_t stream) noexcept {
        auto const* X     = static_cast<ActT const*>(in[0]);
        auto const* ln_w  = static_cast<float const*>(in[1]);
        auto const* ln_b  = static_cast<float const*>(in[2]);
        auto const* W_fc1 = static_cast<__half const*>(in[3]);
        auto const* B_fc1 = static_cast<float const*>(in[4]);
        auto const* lng_w = static_cast<float const*>(in[5]);
        auto const* lng_b = static_cast<float const*>(in[6]);
        auto const* dw_w  = static_cast<float const*>(in[7]);
        auto const* dw_b  = static_cast<float const*>(in[8]);
        auto const* W_fc2 = static_cast<__half const*>(in[9]);
        auto const* B_fc2 = static_cast<float const*>(in[10]);
        auto* Y           = static_cast<ActT*>(out[0]);

        auto* ws_raw = static_cast<char*>(workspace);
        size_t const row_b = static_cast<size_t>(W) * 256u * 2u;
        int sh = static_cast<int>(((static_cast<size_t>(l2_bytes_) * 45u) / 100u) / row_b);
        sh = std::max(32, ((sh - 2) / 8) * 8);
        if (sh >= H) sh = H;

        for (int ffn_r0 = 0; ffn_r0 < H; ffn_r0 += sh) {
            int const ffn_r1  = std::min(H, ffn_r0 + sh);
            int const proj_r0 = std::max(0, ffn_r0 - 1);
            int const proj_r1 = std::min(H, ffn_r1 + 1);
            int const M_proj  = (proj_r1 - proj_r0) * W;
            int const M_ffn   = (ffn_r1 - ffn_r0) * W;
            size_t const off_gn = align256(static_cast<size_t>(M_ffn) * 128u * sizeof(__half));
            auto* a_in  = reinterpret_cast<__half*>(ws_raw);
            auto* gn_pr = reinterpret_cast<__half*>(ws_raw + off_gn);

            launch_k_standalone_ln_fc1<ActT>(
                X, ln_w, ln_b, W_fc1, B_fc1, lng_w, lng_b, a_in, gn_pr,
                proj_r0 * W, M_proj, (ffn_r0 - proj_r0) * W, M_ffn, stream);

            launch_k4_spatial_dw_fc2_res<ActT>(
                a_in, gn_pr, X + static_cast<size_t>(ffn_r0) * W * 128u,
                dw_w, dw_b, W_fc2, B_fc2, Y, H, W, ffn_r0, ffn_r1, proj_r0, proj_r1, stream);
        }
    }

public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) StandaloneFFNPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyStandaloneFFN"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 11) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 11 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 11 || no != 1 || p < 0 || p >= 12 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 11) return dt == io[0].desc.type;
        return dt == ((p == 3 || p == 9) ? DataType::kHALF : DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 11 || no != 1) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const mt = static_cast<size_t>(maxH) * maxW;
        return 2u * align256(mt * 128u * 2u);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        if (!init_fast_smem_attrs()) return 1;
        l2_bytes_ = query_l2_bytes();
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]), W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) run_typed<__nv_bfloat16>(in, out, workspace, H, W, stream);
        else                                   run_typed<__half>(in, out, workspace, H, W, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class StandaloneFFNCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyStandaloneFFN"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) StandaloneFFNPlugin();
    }
};

// =========================================================================================
// PLUGIN 5: FR_AnyRegionalATD (6 inputs -> 1 output)
// =========================================================================================

class RegionalATDPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) RegionalATDPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyRegionalATD"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 6) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 6 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 6 || no != 1 || p < 0 || p >= 7 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 1 || p == 6) return dt == io[0].desc.type;
        return dt == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 6 || no != 1) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const nt = static_cast<size_t>((maxH + 31) / 32) * static_cast<size_t>((maxW + 31) / 32);
        return align256(nt * 64 * 128 * 4u) + align256(nt * 64 * 4u) + align256(nt * 64 * 128 * 2u);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]), W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) {
            launch_regional_atd<__nv_bfloat16>(
                static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                static_cast<float const*>(in[2]), static_cast<float const*>(in[3]),
                static_cast<float const*>(in[4]), static_cast<float const*>(in[5]),
                static_cast<__nv_bfloat16*>(out[0]), workspace, H, W, stream);
        } else {
            launch_regional_atd<__half>(
                static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                static_cast<float const*>(in[2]), static_cast<float const*>(in[3]),
                static_cast<float const*>(in[4]), static_cast<float const*>(in[5]),
                static_cast<__half*>(out[0]), workspace, H, W, stream);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class RegionalATDCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyRegionalATD"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) RegionalATDPlugin();
    }
};

// =========================================================================================
// PLUGIN 6: FR_AnyHaar32 (6 inputs -> 1 output, STRICT IEEE, bounds-checked perm_idx)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(128, 4)
void haar32_prep_kernel(
    ActT const* __restrict__ g_state,
    ActT const* __restrict__ t_act,
    ActT const* __restrict__ p_bar,
    ActT const* __restrict__ full,
    int32_t const* __restrict__ perm_idx,
    float const* __restrict__ perm_sgn,
    ActT* __restrict__ src_out,
    int ht, int wt)
{
    int const pix = blockIdx.x;
    int const ty = pix / wt, tx = pix - ty * wt;
    int const c = threadIdx.x;
    int const warp = c >> 5, lane = c & 31;

    __shared__ float sm_red[4];
    __shared__ float sm_nh[128];

    float gv = act_to_f32<ActT>(g_state[static_cast<size_t>(pix) * 128 + c]);
    float gsum = gv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
    if (lane == 0) sm_red[warp] = gsum;
    __syncthreads();
    float const gmean = (sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.f / 128.f);
    float const gd = gv - gmean;
    float gsq = gd * gd;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gsq += __shfl_xor_sync(0xffffffffu, gsq, off);
    __syncthreads();
    if (lane == 0) sm_red[warp] = gsq;
    __syncthreads();
    float const ng = gd * rsqrtf((sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.f / 128.f) + 1e-5f);

    int const hp = ht * 2, wp = wt * 2;
    size_t const plane_hw = static_cast<size_t>(hp) * wp;
    int const sub = c >> 5, ch32 = c & 31;
    ActT const* plane = (ch32 < 16) ? (t_act + ch32 * plane_hw)
                      : ((ch32 < 24) ? (p_bar + (ch32 - 16) * plane_hw)
                                     : (full  + (ch32 - 24) * plane_hw));
    size_t const r0 = static_cast<size_t>(2 * ty) * wp + 2 * tx;
    float const k00 = act_to_f32<ActT>(plane[r0]);
    float const k01 = act_to_f32<ActT>(plane[r0 + 1]);
    float const k10 = act_to_f32<ActT>(plane[r0 + wp]);
    float const k11 = act_to_f32<ActT>(plane[r0 + wp + 1]);
    float hv = 0.f;
    if (sub == 0)      hv = 0.5f * ((k00 + k01) + (k10 + k11));
    else if (sub == 1) hv = 0.5f * ((k00 - k01) + (k10 - k11));
    else if (sub == 2) hv = 0.5f * ((k00 + k01) - (k10 + k11));
    else               hv = 0.5f * ((k00 - k01) + (k11 - k10));
    hv = act_to_f32<ActT>(f32_to_act<ActT>(hv));

    float hsum = hv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xffffffffu, hsum, off);
    __syncthreads();
    if (lane == 0) sm_red[warp] = hsum;
    __syncthreads();
    float const hmean = (sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.f / 128.f);
    float const hd = hv - hmean;
    float hsq = hd * hd;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hsq += __shfl_xor_sync(0xffffffffu, hsq, off);
    __syncthreads();
    if (lane == 0) sm_red[warp] = hsq;
    __syncthreads();
    sm_nh[c] = hd * rsqrtf((sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.f / 128.f) + 1e-5f);
    __syncthreads();

    int const pidx = perm_idx[c];
    float const pi_nh = (static_cast<unsigned>(pidx) < 128u) ? (sm_nh[pidx] * perm_sgn[c]) : 0.f;
    float const src_f = 0.9354143466934853f * ng + 0.3535533905932738f * pi_nh;
    src_out[static_cast<size_t>(pix) * 128 + c] = f32_to_act<ActT>(src_f);
}

class Haar32Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Haar32Plugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyHaar32"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 6) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 6 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 6 || no != 1 || p < 0 || p >= 7 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 1 || p == 2 || p == 3 || p == 6) return dt == io[0].desc.type;
        if (p == 4) return dt == DataType::kINT32;
        return dt == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 6 || no != 1) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const ht = static_cast<int>(inDesc[0].dims.d[1]), wt = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) {
            haar32_prep_kernel<__nv_bfloat16><<<ht * wt, 128, 0, stream>>>(
                static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                static_cast<__nv_bfloat16 const*>(in[2]), static_cast<__nv_bfloat16 const*>(in[3]),
                static_cast<int32_t const*>(in[4]), static_cast<float const*>(in[5]),
                static_cast<__nv_bfloat16*>(out[0]), ht, wt);
        } else {
            haar32_prep_kernel<__half><<<ht * wt, 128, 0, stream>>>(
                static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                static_cast<__half const*>(in[2]), static_cast<__half const*>(in[3]),
                static_cast<int32_t const*>(in[4]), static_cast<float const*>(in[5]),
                static_cast<__half*>(out[0]), ht, wt);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class Haar32Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyHaar32"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) Haar32Plugin();
    }
};

// =========================================================================================
// PLUGIN 7: FR_AnyPlusFuse27 (STRICT IEEE)
// =========================================================================================

namespace plus27 {

constexpr int TW = 16, TH = 8, Threads = TW * TH;
constexpr int Pitch = TW + 2, Cells = Pitch * (TH + 2);
constexpr int Rows = 48, Padded = Rows * (Threads / 32);

struct Frag { float x, y, z, w; };

template <typename ActT>
__device__ __forceinline__ void mma_frag(uint4 a, unsigned b0, unsigned b1, Frag& v) {
    mma_m16n8k16_act_f32<ActT>(v.x, v.y, v.z, v.w, a.x, a.y, a.z, a.w, b0, b1, v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ float mul_ftz(float a, float b) {
    float z; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(a), "f"(b)); return z;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float z; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(a), "f"(b)); return z;
}
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
    float z; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(z) : "f"(a), "f"(b), "f"(c)); return z;
}
__device__ __forceinline__ float2 phases(float v0, float v1, float v2, float v3, float v4) {
    constexpr float W0 = -9.f / 256.f, W1 = 67.f / 256.f, W2 = 225.f / 256.f, W3 = -27.f / 256.f;
    float const first = mul_ftz(v0, -W0);
    float const center = mul_ftz(v2, W2);
    float even = fma_ftz(v1, W1, -first);
    float odd  = fma_ftz(v1, W3, center);
    even = add_ftz(even, center);
    odd  = fma_ftz(v3, W1, odd);
    return make_float2(fma_ftz(v3, W3, even), fma_ftz(v4, W0, odd));
}

struct Partial { float value[3][4][Padded][4]; };
struct Cubic { float lr[3][TH + 4][TW + 4]; float2 horiz[3][TH + 4][TW]; };
union Scratch { Partial partial; Cubic cubic; };

template <typename ActT, int Groups, int First>
__device__ __forceinline__ void accumulate(
    Frag (&acc)[3][6], uint2 const* __restrict__ src, int const (&pixel)[6],
    uint2 const* __restrict__ weights) {
    int const lane = threadIdx.x & 31;
    int const ch = lane & 3;
    #pragma unroll
    for (int k = 0; k < Groups; ++k) {
        uint2 a[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            if constexpr (First == 0) {
                a[i] = (ch < 3) ? src[pixel[i] * 3 + ch] : make_uint2(0, 0);
            } else {
                a[i] = src[pixel[i] * (4 * Groups) + k * 4 + ch];
            }
        }
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            uint2 b = weights[((First + k) * 6 + j) * 32 + lane];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                uint2 lo = a[2 * i], hi = a[2 * i + 1];
                mma_frag<ActT>(make_uint4(lo.x, hi.x, lo.y, hi.y), b.x, b.y, acc[i][j]);
            }
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void project(
    Partial& sm, int bx, int by, int H_in, int W_in, int W_pad,
    uint2 const* rgb, uint2 const* t, uint2 const* proj,
    uint2 const* weights)
{
    int const lane = threadIdx.x & 31;
    int const row = (threadIdx.x >> 5) * Rows + (lane >> 2);
    int const phase = lane & 3;
    int pixel[6];
    bool valid[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int const r = row + 8 * i;
        int const x = bx + r % Pitch - 1, y = by + r / Pitch - 1;
        valid[i] = (r < Cells) && (static_cast<unsigned>(x) < static_cast<unsigned>(W_in))
                               && (static_cast<unsigned>(y) < static_cast<unsigned>(H_in));
        pixel[i] = valid[i] ? (y * W_pad + x) : 0;
    }
    Frag acc[3][6]{};
    accumulate<ActT, 1, 0>(acc, rgb,  pixel, weights);
    accumulate<ActT, 2, 1>(acc, t,    pixel, weights);
    accumulate<ActT, 4, 3>(acc, proj, pixel, weights);

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            Frag f = acc[i][j];
            int const s = row + 16 * i, mask = 2 * (j & 1);
            auto& dst = sm.value[j >> 1];
            dst[mask    ][s    ][phase] = valid[2 * i    ] ? f.x : 0.f;
            dst[mask + 1][s    ][phase] = valid[2 * i    ] ? f.y : 0.f;
            dst[mask    ][s + 8][phase] = valid[2 * i + 1] ? f.z : 0.f;
            dst[mask + 1][s + 8][phase] = valid[2 * i + 1] ? f.w : 0.f;
        }
    }
}

template <typename ActT, bool EMIT_BASE>
__global__ __launch_bounds__(Threads, 2)
void plus_fuse27_any(
    float const* __restrict__ input,
    uint2 const* __restrict__ rgb,
    uint2 const* __restrict__ t,
    uint2 const* __restrict__ proj,
    uint2 const* __restrict__ weights,
    float* __restrict__ output,
    float* __restrict__ base_out,
    int H_in, int W_in, int W_pad)
{
    __shared__ Scratch buf;
    __shared__ float corr[3][Threads][4];
    int const tid = threadIdx.x;
    int const bx = blockIdx.x * TW, by = blockIdx.y * TH;
    project<ActT>(buf.partial, bx, by, H_in, W_in, W_pad, rgb, t, proj, weights);
    __syncthreads();

    int const ph = tid & 3;
    int const dx = (ph & 1) ? 1 : -1;
    int const dy = (ph & 2) ? Pitch : -Pitch;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int const p = (tid >> 2) + i * (Threads / 4);
        int const r = (1 + p / TW) * Pitch + 1 + p % TW;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            auto& v = buf.partial.value[c];
            corr[c][p][ph] = (v[0][r][ph] + v[1][r + dx][ph]) + (v[2][r + dy][ph] + v[3][r + dy + dx][ph]);
        }
    }
    __syncthreads();

    Cubic& sm = buf.cubic;
    size_t const lr_plane = static_cast<size_t>(H_in) * W_in;
    #pragma unroll
    for (int i = tid; i < (TH + 4) * (TW + 4); i += Threads) {
        int const ly = i / (TW + 4), lx = i % (TW + 4);
        int const gy = min(H_in - 1, max(0, by + ly - 2));
        int const gx = min(W_in - 1, max(0, bx + lx - 2));
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            sm.lr[c][ly][lx] = input[c * lr_plane + static_cast<size_t>(gy) * W_in + gx];
    }
    __syncthreads();

    #pragma unroll
    for (int i = tid; i < (TH + 4) * TW; i += Threads) {
        int const ly = i / TW, lx = i % TW;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float const* v = &sm.lr[c][ly][lx];
            sm.horiz[c][ly][lx] = phases(v[0], v[1], v[2], v[3], v[4]);
        }
    }
    __syncthreads();

    int const tx = tid % TW, ty = tid / TW, gx = bx + tx, gy = by + ty;
    if (gx >= W_in || gy >= H_in) return;

    int const HR_H = 2 * H_in, HR_W = 2 * W_in;
    size_t const hr_plane = static_cast<size_t>(HR_H) * HR_W;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        uint2 residual = rgb[(static_cast<size_t>(gy) * W_pad + gx) * 3 + c];
        float2 r0 = u32_to_f2<ActT>(residual.x);
        float2 r1 = u32_to_f2<ActT>(residual.y);
        auto& d = corr[c][tid];
        float2 v0 = sm.horiz[c][ty    ][tx], v1 = sm.horiz[c][ty + 1][tx];
        float2 v2 = sm.horiz[c][ty + 2][tx], v3 = sm.horiz[c][ty + 3][tx];
        float2 v4 = sm.horiz[c][ty + 4][tx];
        float2 l = phases(v0.x, v1.x, v2.x, v3.x, v4.x);
        float2 r = phases(v0.y, v1.y, v2.y, v3.y, v4.y);

        size_t const dst_off = c * hr_plane + static_cast<size_t>(2 * gy) * HR_W + 2 * gx;
        float* dst = output + dst_off;
        *reinterpret_cast<float2*>(dst)        = make_float2(__fadd_rn(__fadd_rn(r0.x, d[0]), l.x),
                                                             __fadd_rn(__fadd_rn(r0.y, d[1]), r.x));
        *reinterpret_cast<float2*>(dst + HR_W) = make_float2(__fadd_rn(__fadd_rn(r1.x, d[2]), l.y),
                                                             __fadd_rn(__fadd_rn(r1.y, d[3]), r.y));
        if constexpr (EMIT_BASE) {
            float* bdst = base_out + dst_off;
            *reinterpret_cast<float2*>(bdst)        = make_float2(l.x, r.x);
            *reinterpret_cast<float2*>(bdst + HR_W) = make_float2(l.y, r.y);
        }
    }
}

}  // namespace plus27

class PlusFuse27Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t emit_base_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};

    void init_f() noexcept { f_[0] = {"emit_base", &emit_base_, PluginFieldType::kINT32, 1}; }
    int nb_out() const noexcept { return emit_base_ ? 2 : 1; }

public:
    explicit PlusFuse27Plugin(int32_t eb = 0) : emit_base_(eb) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) PlusFuse27Plugin(emit_base_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyPlusFuse27"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return nb_out(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != nb_out() || ni != 5) return 1;
        out[0] = DataType::kFLOAT;
        if (no == 2) out[1] = DataType::kFLOAT;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 5 || no != nb_out()) return 1;
        out[0].nbDims = 4;
        out[0].d[0] = in[0].d[0];
        out[0].d[1] = b.constant(3);
        out[0].d[2] = b.operation(DimensionOperation::kPROD, *in[0].d[2], *b.constant(2));
        out[0].d[3] = b.operation(DimensionOperation::kPROD, *in[0].d[3], *b.constant(2));
        if (no == 2) out[1] = out[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 5 || no != nb_out() || p < 0 || p >= 5 + no || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0 || p >= 5) return dt == DataType::kFLOAT;
        if (p == 1) return dt == DataType::kBF16 || dt == DataType::kHALF;
        return dt == io[1].desc.type;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 5 || no != nb_out()) return 1;
        auto const& weights = in[4].desc.dims;
        if (weights.nbDims != 4 || weights.d[0] != 7 || weights.d[1] != 6 ||
            weights.d[2] != 32 || weights.d[3] != 4) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[1] == 3) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H_in  = static_cast<int>(inDesc[0].dims.d[2]);
        int const W_in  = static_cast<int>(inDesc[0].dims.d[3]);
        int const W_pad = static_cast<int>(inDesc[1].dims.d[2]);
        dim3 const grid((W_in + plus27::TW - 1) / plus27::TW, (H_in + plus27::TH - 1) / plus27::TH);
        float* base_ptr = emit_base_ ? static_cast<float*>(out[1]) : nullptr;
        if (inDesc[1].type == DataType::kBF16) {
            if (emit_base_) {
                plus27::plus_fuse27_any<__nv_bfloat16, true><<<grid, plus27::Threads, 0, stream>>>(
                    static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]), static_cast<uint2 const*>(in[2]),
                    static_cast<uint2 const*>(in[3]), static_cast<uint2 const*>(in[4]),
                    static_cast<float*>(out[0]), base_ptr, H_in, W_in, W_pad);
            } else {
                plus27::plus_fuse27_any<__nv_bfloat16, false><<<grid, plus27::Threads, 0, stream>>>(
                    static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]), static_cast<uint2 const*>(in[2]),
                    static_cast<uint2 const*>(in[3]), static_cast<uint2 const*>(in[4]),
                    static_cast<float*>(out[0]), nullptr, H_in, W_in, W_pad);
            }
        } else {
            if (emit_base_) {
                plus27::plus_fuse27_any<__half, true><<<grid, plus27::Threads, 0, stream>>>(
                    static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]), static_cast<uint2 const*>(in[2]),
                    static_cast<uint2 const*>(in[3]), static_cast<uint2 const*>(in[4]),
                    static_cast<float*>(out[0]), base_ptr, H_in, W_in, W_pad);
            } else {
                plus27::plus_fuse27_any<__half, false><<<grid, plus27::Threads, 0, stream>>>(
                    static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]), static_cast<uint2 const*>(in[2]),
                    static_cast<uint2 const*>(in[3]), static_cast<uint2 const*>(in[4]),
                    static_cast<float*>(out[0]), nullptr, H_in, W_in, W_pad);
            }
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class PlusFuse27Creator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    PlusFuse27Creator() { f_[0] = {"emit_base", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnyPlusFuse27"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t eb = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "emit_base")) eb = v;
            }
        }
        return new (std::nothrow) PlusFuse27Plugin(eb);
    }
};

// =========================================================================================
// PLUGIN 8: FR_AnyOriginShift
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void origin_shift_mode0_kernel(
    ActT const* __restrict__ s_in,
    ActT const* __restrict__ j_in,
    ActT* __restrict__ bs_nhwc,
    ActT* __restrict__ gs_nchw,
    int ht, int wt)
{
    __shared__ ActT sm_g[32][33];
    int const n_pix = ht * wt;
    int const p0 = static_cast<int>(blockIdx.x) * 32;
    int const c_base = static_cast<int>(blockIdx.y) * 32;
    int const ty = threadIdx.x >> 5;
    int const tx = threadIdx.x & 31;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const lp = ty + it * 8;
        int const pix = p0 + lp;
        int const c = c_base + tx;
        if (pix < n_pix) {
            int const y = pix / wt, x = pix - y * wt;
            int const oc = c >> 2, qy = (c >> 1) & 1, qx = c & 1;
            int const ny = (qy == 0) ? y : ((y + 1 < ht) ? (y + 1) : (ht - 1));
            int const py = (qy == 0) ? 1 : 0;
            int const nx = (qx == 0) ? x : ((x + 1 < wt) ? (x + 1) : (wt - 1));
            int const px = (qx == 0) ? 1 : 0;
            int const src_c = (oc << 2) | (py << 1) | px;

            float const sv = act_to_f32<ActT>(s_in[static_cast<size_t>(pix) * 128 + c]);
            float const jv = act_to_f32<ActT>(j_in[(static_cast<size_t>(ny) * wt + nx) * 128 + src_c]);
            ActT const b_act = f32_to_act<ActT>(sv + jv);
            bs_nhwc[static_cast<size_t>(pix) * 128 + c] = b_act;
            sm_g[tx][lp] = f32_to_act<ActT>(exact_gelu(act_to_f32<ActT>(b_act)));
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const lc = ty + it * 8;
        int const pix = p0 + tx;
        if (pix < n_pix) {
            gs_nchw[static_cast<size_t>(c_base + lc) * n_pix + pix] = sm_g[lc][tx];
        }
    }
}

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void origin_shift_mode0_hwc_kernel(
    ActT const* __restrict__ s_in,
    ActT const* __restrict__ j_in,
    ActT* __restrict__ bs_nhwc,
    ActT* __restrict__ gs_nhwc,
    int ht, int wt)
{
    int const n_pix = ht * wt;
    int const idx = blockIdx.x * 256 + threadIdx.x;
    int const pix = idx >> 7;
    if (pix >= n_pix) return;
    int const c = idx & 127;
    int const y = pix / wt, x = pix - y * wt;
    int const oc = c >> 2, qy = (c >> 1) & 1, qx = c & 1;
    int const ny = (qy == 0) ? y : ((y + 1 < ht) ? (y + 1) : (ht - 1));
    int const py = (qy == 0) ? 1 : 0;
    int const nx = (qx == 0) ? x : ((x + 1 < wt) ? (x + 1) : (wt - 1));
    int const px = (qx == 0) ? 1 : 0;
    int const src_c = (oc << 2) | (py << 1) | px;

    size_t const dst_off = static_cast<size_t>(pix) * 128u + c;
    float const sv = act_to_f32<ActT>(s_in[dst_off]);
    float const jv = act_to_f32<ActT>(j_in[(static_cast<size_t>(ny) * wt + nx) * 128u + src_c]);
    ActT const b_act = f32_to_act<ActT>(sv + jv);
    bs_nhwc[dst_off] = b_act;
    gs_nhwc[dst_off] = f32_to_act<ActT>(exact_gelu(act_to_f32<ActT>(b_act)));
}

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void origin_shift_mode2_kernel(
    ActT const* __restrict__ s_in,
    ActT const* __restrict__ j_in,
    ActT* __restrict__ bs_nhwc,
    int ht, int wt)
{
    int const n_pix = ht * wt;
    int const idx = blockIdx.x * 256 + threadIdx.x;
    int const pix = idx >> 7;
    if (pix >= n_pix) return;
    int const c = idx & 127;
    int const y = pix / wt, x = pix - y * wt;
    int const oc = c >> 2, qy = (c >> 1) & 1, qx = c & 1;
    int const ny = (qy == 0) ? y : ((y + 1 < ht) ? (y + 1) : (ht - 1));
    int const py = (qy == 0) ? 1 : 0;
    int const nx = (qx == 0) ? x : ((x + 1 < wt) ? (x + 1) : (wt - 1));
    int const px = (qx == 0) ? 1 : 0;
    int const src_c = (oc << 2) | (py << 1) | px;

    size_t const dst_off = static_cast<size_t>(pix) * 128u + c;
    float const sv = act_to_f32<ActT>(s_in[dst_off]);
    float const jv = act_to_f32<ActT>(j_in[(static_cast<size_t>(ny) * wt + nx) * 128u + src_c]);
    bs_nhwc[dst_off] = f32_to_act<ActT>(sv + jv);
}

template <typename ActT>
__global__ __launch_bounds__(128, 4)
void origin_shift_mode1_kernel(
    ActT const* __restrict__ s_in,
    ActT* __restrict__ s00_nhwc,
    int ht, int wt)
{
    int const pix = blockIdx.x;
    int const y = pix / wt, x = pix - y * wt;
    int const c = threadIdx.x;
    int const oc = c >> 2, qy = (c >> 1) & 1, qx = c & 1;

    bool const vy = (qy == 1) || (y > 0);
    bool const vx = (qx == 1) || (x > 0);
    ActT val = f32_to_act<ActT>(0.f);
    if (vy && vx) {
        int const ny = (qy == 1) ? y : (y - 1);
        int const py = 1 - qy;
        int const nx = (qx == 1) ? x : (x - 1);
        int const px = 1 - qx;
        val = s_in[(static_cast<size_t>(ny) * wt + nx) * 128 + ((oc << 2) | (py << 1) | px)];
    }
    s00_nhwc[static_cast<size_t>(pix) * 128 + c] = val;
}

class OriginShiftPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t mode_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"mode", &mode_, PluginFieldType::kINT32, 1}; }
    int nb_in() const noexcept { return mode_ == 1 ? 1 : 2; }
    int nb_out() const noexcept { return mode_ == 0 ? 2 : 1; }
public:
    explicit OriginShiftPlugin(int32_t m = 0) : mode_(m) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) OriginShiftPlugin(mode_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyOriginShift"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return nb_out(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != nb_out() || ni != nb_in()) return 1;
        out[0] = in[0];
        if (no == 2) out[1] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != nb_in() || no != nb_out()) return 1;
        out[0] = in[0];
        if (no == 2) {
            out[1].nbDims = 4;
            out[1].d[0] = in[0].d[0];
            out[1].d[1] = in[0].d[3];
            out[1].d[2] = in[0].d[1];
            out[1].d[3] = in[0].d[2];
        }
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != nb_in() || no != nb_out() || p < 0 || p >= ni + no) return false;
        auto const fmt = io[p].desc.format;
        if (mode_ == 0 && p == 3) {
            if (fmt != TensorFormat::kLINEAR && fmt != TensorFormat::kHWC8) return false;
        } else if (fmt != TensorFormat::kLINEAR) {
            return false;
        }
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        return io[p].desc.type == io[0].desc.type;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != nb_in() || no != nb_out() || (mode_ != 0 && mode_ != 1 && mode_ != 2)) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const* outDesc, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const ht = static_cast<int>(inDesc[0].dims.d[1]), wt = static_cast<int>(inDesc[0].dims.d[2]);
        if (mode_ == 0) {
            bool const out1_hwc = (outDesc[1].format == TensorFormat::kHWC8);
            if (out1_hwc) {
                int const blocks = (ht * wt + 1) / 2;
                if (inDesc[0].type == DataType::kBF16) {
                    origin_shift_mode0_hwc_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                        static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                        static_cast<__nv_bfloat16*>(out[0]), static_cast<__nv_bfloat16*>(out[1]), ht, wt);
                } else {
                    origin_shift_mode0_hwc_kernel<__half><<<blocks, 256, 0, stream>>>(
                        static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                        static_cast<__half*>(out[0]), static_cast<__half*>(out[1]), ht, wt);
                }
            } else {
                dim3 const grid((ht * wt + 31) / 32, 4);
                if (inDesc[0].type == DataType::kBF16) {
                    origin_shift_mode0_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
                        static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                        static_cast<__nv_bfloat16*>(out[0]), static_cast<__nv_bfloat16*>(out[1]), ht, wt);
                } else {
                    origin_shift_mode0_kernel<__half><<<grid, 256, 0, stream>>>(
                        static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                        static_cast<__half*>(out[0]), static_cast<__half*>(out[1]), ht, wt);
                }
            }
        } else if (mode_ == 2) {
            int const blocks = (ht * wt + 1) / 2;
            if (inDesc[0].type == DataType::kBF16) {
                origin_shift_mode2_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                    static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                    static_cast<__nv_bfloat16*>(out[0]), ht, wt);
            } else {
                origin_shift_mode2_kernel<__half><<<blocks, 256, 0, stream>>>(
                    static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                    static_cast<__half*>(out[0]), ht, wt);
            }
        } else {
            if (inDesc[0].type == DataType::kBF16) {
                origin_shift_mode1_kernel<__nv_bfloat16><<<ht * wt, 128, 0, stream>>>(
                    static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16*>(out[0]), ht, wt);
            } else {
                origin_shift_mode1_kernel<__half><<<ht * wt, 128, 0, stream>>>(
                    static_cast<__half const*>(in[0]), static_cast<__half*>(out[0]), ht, wt);
            }
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class OriginShiftCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    OriginShiftCreator() { f_[0] = {"mode", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnyOriginShift"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t m = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "mode")) m = v;
            }
        }
        return new (std::nothrow) OriginShiftPlugin(m);
    }
};

// =========================================================================================
// PLUGIN 9: FR_AnyPaNchwToNhwc (PTX MMA + cp.async + Register Epilogue, 0 SMEM round-trip!)
// =========================================================================================

template <typename ActT, bool IS_HWC>
__global__ __launch_bounds__(256, 2)
void pa_nchw_to_nhwc_128_kernel(
    ActT const* __restrict__ x_in,
    ActT const* __restrict__ w_pa,
    float const* __restrict__ b_pa,
    ActT* __restrict__ y_nhwc,
    int HW, float scale)
{
    __shared__ __align__(16) ActT sm_x[64][128];     // 16,384 B (swz128)
    __shared__ __align__(16) ActT sm_w[2][64][64];   // 16,384 B (swz64)

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const g = lane >> 2, t4 = lane & 3;
    int const p0 = blockIdx.x * 64;

    auto load_w = [&](int nb, int ks, int st) FR_ANY_LAMBDA_INLINE {
        int const k_base = ks * 64, col0 = nb * 64;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u = tid + it * 256;
            int const r = u >> 3, c8 = u & 7;
            cp_async_16(&sm_w[st][r][swz64(r, c8) * 8],
                        w_pa + static_cast<size_t>(k_base + r) * 128u + col0 + c8 * 8);
        }
        cp_async_commit();
    };
    load_w(0, 0, 0);

    if constexpr (IS_HWC) {
        // Direct vectorized NHWC (kHWC8) staging via cp.async — zero NCHW transpose!
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int const u = tid + it * 256;
            int const lp = u >> 4, c8 = u & 15;
            int const gp = p0 + lp;
            bool const ok = gp < HW;
            ActT const* src = ok ? (x_in + static_cast<size_t>(gp) * 128u + c8 * 8) : x_in;
            cp_async_16_cg_z(&sm_x[lp][swz128(lp, c8) * 8], src, ok ? 16 : 0);
        }
        cp_async_commit();
    } else {
        // Coalesced NCHW load (64 contiguous pixels per channel) -> swizzled sm_x
        for (int idx = tid; idx < 128 * 64; idx += 256) {
            int const c = idx >> 6, lp = idx & 63;
            int const gp = p0 + lp;
            ActT const v = (gp < HW) ? __ldg(x_in + static_cast<size_t>(c) * HW + gp) : f32_to_act<ActT>(0.f);
            sm_x[lp][swz128(lp, c >> 3) * 8 + (c & 7)] = v;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    auto mma_k64 = [&](int ks, int st, float (&acc)[4][4]) FR_ANY_LAMBDA_INLINE {
        int const ar = wm * 16 + (lane & 15);
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            unsigned a0, a1, a2, a3;
            int const ac8 = ks * 8 + kh * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, &sm_x[ar][swz128(ar, ac8) * 8]);
            int const vr = kh * 16 + (lane & 15);
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const vc8 = swz64(vr, wn * 4 + nj2 * 2 + (lane >> 4));
                ldmatrix_x4_trans(b0, b1, b2, b3, &sm_w[st][vr][vc8 * 8]);
                auto& rA = acc[nj2 * 2 + 0];
                auto& rB = acc[nj2 * 2 + 1];
                mma_m16n8k16_act_f32<ActT>(rA[0], rA[1], rA[2], rA[3], a0, a1, a2, a3, b0, b1, rA[0], rA[1], rA[2], rA[3]);
                mma_m16n8k16_act_f32<ActT>(rB[0], rB[1], rB[2], rB[3], a0, a1, a2, a3, b2, b3, rB[0], rB[1], rB[2], rB[3]);
            }
        }
    };

    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
        load_w(nb, 1, 1);
        float acc[4][4] = {};
        mma_k64(0, 0, acc);
        cp_async_wait<0>(); __syncthreads();
        if (nb == 0) load_w(1, 0, 0);
        mma_k64(1, 1, acc);

        int const col = nb * 64 + wn * 32 + t4 * 8;
        int const c8 = col >> 3;
        float4 const b0 = __ldg(reinterpret_cast<float4 const*>(b_pa + col));
        float4 const b1 = __ldg(reinterpret_cast<float4 const*>(b_pa + col + 4));

        auto ep_row = [&](int r_loc, float e0, float e1, float e2, float e3,
                          float o0, float o1, float o2, float o3) FR_ANY_LAMBDA_INLINE {
            uint4 const qe = quad_transpose_4x4(__float_as_uint(e0), __float_as_uint(e1), __float_as_uint(e2), __float_as_uint(e3), t4);
            uint4 const qo = quad_transpose_4x4(__float_as_uint(o0), __float_as_uint(o1), __float_as_uint(o2), __float_as_uint(o3), t4);
            int const gp = p0 + r_loc;
            if (gp < HW) {
                uint4 const ux = *reinterpret_cast<uint4 const*>(&sm_x[r_loc][swz128(r_loc, c8) * 8]);
                float2 const x0 = u32_to_f2<ActT>(ux.x), x1 = u32_to_f2<ActT>(ux.y);
                float2 const x2 = u32_to_f2<ActT>(ux.z), x3 = u32_to_f2<ActT>(ux.w);
                uint4 yo;
                yo.x = f2_to_u32<ActT>(x0.x * (scale / (1.0f + __expf(-(__uint_as_float(qe.x) + b0.x)))),
                                       x0.y * (scale / (1.0f + __expf(-(__uint_as_float(qo.x) + b0.y)))));
                yo.y = f2_to_u32<ActT>(x1.x * (scale / (1.0f + __expf(-(__uint_as_float(qe.y) + b0.z)))),
                                       x1.y * (scale / (1.0f + __expf(-(__uint_as_float(qo.y) + b0.w)))));
                yo.z = f2_to_u32<ActT>(x2.x * (scale / (1.0f + __expf(-(__uint_as_float(qe.z) + b1.x)))),
                                       x2.y * (scale / (1.0f + __expf(-(__uint_as_float(qo.z) + b1.y)))));
                yo.w = f2_to_u32<ActT>(x3.x * (scale / (1.0f + __expf(-(__uint_as_float(qe.w) + b1.z)))),
                                       x3.y * (scale / (1.0f + __expf(-(__uint_as_float(qo.w) + b1.w)))));
                *reinterpret_cast<uint4*>(y_nhwc + static_cast<size_t>(gp) * 128u + col) = yo;
            }
        };
        int const r0_w = wm * 16 + g;
        ep_row(r0_w,     acc[0][0], acc[1][0], acc[2][0], acc[3][0], acc[0][1], acc[1][1], acc[2][1], acc[3][1]);
        ep_row(r0_w + 8, acc[0][2], acc[1][2], acc[2][2], acc[3][2], acc[0][3], acc[1][3], acc[2][3], acc[3][3]);

        if (nb == 0) { cp_async_wait<0>(); __syncthreads(); }
    }
}

template <typename ActT, bool IS_HWC>
__global__ __launch_bounds__(256, 3)
void pa_nchw_to_nhwc_64_kernel(
    ActT const* __restrict__ x_in,
    ActT const* __restrict__ w_pa,
    float const* __restrict__ b_pa,
    ActT* __restrict__ y_nhwc,
    int HW, float scale)
{
    __shared__ __align__(16) ActT sm_x[64][64];  // 8,192 B (swz64)
    __shared__ __align__(16) ActT sm_w[64][64];  // 8,192 B (swz64)

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const g = lane >> 2, t4 = lane & 3;
    int const p0 = blockIdx.x * 64;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int const u = tid + it * 256;
        int const r = u >> 3, c8 = u & 7;
        cp_async_16(&sm_w[r][swz64(r, c8) * 8], w_pa + static_cast<size_t>(r) * 64u + c8 * 8);
    }
    cp_async_commit();

    if constexpr (IS_HWC) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u = tid + it * 256;
            int const lp = u >> 3, c8 = u & 7;
            int const gp = p0 + lp;
            bool const ok = gp < HW;
            ActT const* src = ok ? (x_in + static_cast<size_t>(gp) * 64u + c8 * 8) : x_in;
            cp_async_16_cg_z(&sm_x[lp][swz64(lp, c8) * 8], src, ok ? 16 : 0);
        }
        cp_async_commit();
    } else {
        for (int idx = tid; idx < 64 * 64; idx += 256) {
            int const c = idx >> 6, lp = idx & 63;
            int const gp = p0 + lp;
            ActT const v = (gp < HW) ? __ldg(x_in + static_cast<size_t>(c) * HW + gp) : f32_to_act<ActT>(0.f);
            sm_x[lp][swz64(lp, c >> 3) * 8 + (c & 7)] = v;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    float acc[4][4] = {};
    int const ar = wm * 16 + (lane & 15);
    #pragma unroll
    for (int kh = 0; kh < 4; ++kh) {
        unsigned a0, a1, a2, a3;
        int const ac8 = kh * 2 + (lane >> 4);
        ldmatrix_x4(a0, a1, a2, a3, &sm_x[ar][swz64(ar, ac8) * 8]);
        int const vr = kh * 16 + (lane & 15);
        #pragma unroll
        for (int nj2 = 0; nj2 < 2; ++nj2) {
            unsigned b0, b1, b2, b3;
            int const vc8 = swz64(vr, wn * 4 + nj2 * 2 + (lane >> 4));
            ldmatrix_x4_trans(b0, b1, b2, b3, &sm_w[vr][vc8 * 8]);
            auto& rA = acc[nj2 * 2 + 0];
            auto& rB = acc[nj2 * 2 + 1];
            mma_m16n8k16_act_f32<ActT>(rA[0], rA[1], rA[2], rA[3], a0, a1, a2, a3, b0, b1, rA[0], rA[1], rA[2], rA[3]);
            mma_m16n8k16_act_f32<ActT>(rB[0], rB[1], rB[2], rB[3], a0, a1, a2, a3, b2, b3, rB[0], rB[1], rB[2], rB[3]);
        }
    }

    int const col = wn * 32 + t4 * 8;
    int const c8 = col >> 3;
    float4 const b0 = __ldg(reinterpret_cast<float4 const*>(b_pa + col));
    float4 const b1 = __ldg(reinterpret_cast<float4 const*>(b_pa + col + 4));

    auto ep_row = [&](int r_loc, float e0, float e1, float e2, float e3,
                      float o0, float o1, float o2, float o3) FR_ANY_LAMBDA_INLINE {
        uint4 const qe = quad_transpose_4x4(__float_as_uint(e0), __float_as_uint(e1), __float_as_uint(e2), __float_as_uint(e3), t4);
        uint4 const qo = quad_transpose_4x4(__float_as_uint(o0), __float_as_uint(o1), __float_as_uint(o2), __float_as_uint(o3), t4);
        int const gp = p0 + r_loc;
        if (gp < HW) {
            uint4 const ux = *reinterpret_cast<uint4 const*>(&sm_x[r_loc][swz64(r_loc, c8) * 8]);
            float2 const x0 = u32_to_f2<ActT>(ux.x), x1 = u32_to_f2<ActT>(ux.y);
            float2 const x2 = u32_to_f2<ActT>(ux.z), x3 = u32_to_f2<ActT>(ux.w);
            uint4 yo;
            yo.x = f2_to_u32<ActT>(x0.x * (scale / (1.0f + __expf(-(__uint_as_float(qe.x) + b0.x)))),
                                   x0.y * (scale / (1.0f + __expf(-(__uint_as_float(qo.x) + b0.y)))));
            yo.y = f2_to_u32<ActT>(x1.x * (scale / (1.0f + __expf(-(__uint_as_float(qe.y) + b0.z)))),
                                   x1.y * (scale / (1.0f + __expf(-(__uint_as_float(qo.y) + b0.w)))));
            yo.z = f2_to_u32<ActT>(x2.x * (scale / (1.0f + __expf(-(__uint_as_float(qe.z) + b1.x)))),
                                   x2.y * (scale / (1.0f + __expf(-(__uint_as_float(qo.z) + b1.y)))));
            yo.w = f2_to_u32<ActT>(x3.x * (scale / (1.0f + __expf(-(__uint_as_float(qe.w) + b1.z)))),
                                   x3.y * (scale / (1.0f + __expf(-(__uint_as_float(qo.w) + b1.w)))));
            *reinterpret_cast<uint4*>(y_nhwc + static_cast<size_t>(gp) * 64u + col) = yo;
        }
    };
    int const r0_w = wm * 16 + g;
    ep_row(r0_w,     acc[0][0], acc[1][0], acc[2][0], acc[3][0], acc[0][1], acc[1][1], acc[2][1], acc[3][1]);
    ep_row(r0_w + 8, acc[0][2], acc[1][2], acc[2][2], acc[3][2], acc[0][3], acc[1][3], acc[2][3], acc[3][3]);
}

template <typename ActT>
__global__ __launch_bounds__(128, 4)
void pa_nchw_to_nhwc_12_kernel(
    ActT const* __restrict__ x_nchw,
    ActT const* __restrict__ w_pa,
    float const* __restrict__ b_pa,
    ActT* __restrict__ y_nhwc,
    int HW, float scale)
{
    __shared__ __align__(16) ActT sm_x[64][16];
    __shared__ __align__(16) ActT sm_w[16][16];
    __shared__ float sm_b[16];

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const g = lane >> 2, t4 = lane & 3;
    int const p0 = blockIdx.x * 64;

    if (tid < 16) sm_b[tid] = __ldg(b_pa + tid);
    for (int idx = tid; idx < 16 * 16; idx += 128) sm_w[idx >> 4][idx & 15] = __ldg(w_pa + idx);
    for (int idx = tid; idx < 12 * 64; idx += 128) {
        int const c = idx >> 6, lp = idx & 63, gp = p0 + lp;
        sm_x[lp][c] = (gp < HW) ? __ldg(x_nchw + static_cast<size_t>(c) * HW + gp) : f32_to_act<ActT>(0.f);
    }
    for (int idx = tid; idx < 4 * 64; idx += 128) sm_x[idx & 63][12 + (idx >> 6)] = f32_to_act<ActT>(0.f);
    __syncthreads();

    unsigned a0, a1, a2, a3, b0, b1, b2, b3;
    int const ar = warp * 16 + (lane & 15);
    ldmatrix_x4(a0, a1, a2, a3, &sm_x[ar][(lane >> 4) * 8]);
    ldmatrix_x4_trans(b0, b1, b2, b3, &sm_w[lane & 15][(lane >> 4) * 8]);
    float d0a = 0.f, d1a = 0.f, d2a = 0.f, d3a = 0.f;
    float d0b = 0.f, d1b = 0.f, d2b = 0.f, d3b = 0.f;
    mma_m16n8k16_act_f32<ActT>(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b1, d0a, d1a, d2a, d3a);
    mma_m16n8k16_act_f32<ActT>(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b2, b3, d0b, d1b, d2b, d3b);

    auto write_pair = [&](int r_loc, int col, float v0, float v1) FR_ANY_LAMBDA_INLINE {
        int const gp = p0 + r_loc;
        if (gp < HW && col < 12) {
            float const x0 = act_to_f32<ActT>(sm_x[r_loc][col]);
            float const x1 = act_to_f32<ActT>(sm_x[r_loc][col + 1]);
            ActT* dst = y_nhwc + static_cast<size_t>(gp) * 12u + col;
            dst[0] = f32_to_act<ActT>(x0 * (scale / (1.0f + __expf(-(v0 + sm_b[col])))));
            dst[1] = f32_to_act<ActT>(x1 * (scale / (1.0f + __expf(-(v1 + sm_b[col + 1])))));
        }
    };
    int const r0_w = warp * 16 + g;
    write_pair(r0_w,     2 * t4,     d0a, d1a);
    write_pair(r0_w + 8, 2 * t4,     d2a, d3a);
    write_pair(r0_w,     8 + 2 * t4, d0b, d1b);
    write_pair(r0_w + 8, 8 + 2 * t4, d2b, d3b);
}

class PaNchwToNhwcPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t scale2_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"scale2", &scale2_, PluginFieldType::kINT32, 1}; }
public:
    explicit PaNchwToNhwcPlugin(int32_t s2 = 0) : scale2_(s2) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) PaNchwToNhwcPlugin(scale2_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyPaNchwToNhwc"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 3) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != 1) return 1;
        out[0].nbDims = 4;
        out[0].d[0] = in[0].d[0];
        out[0].d[1] = in[0].d[2];
        out[0].d[2] = in[0].d[3];
        out[0].d[3] = in[0].d[1];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 3 || no != 1 || p < 0 || p >= 4) return false;
        if (p == 0) {
            auto const dt = io[0].desc.type;
            if (dt != DataType::kBF16 && dt != DataType::kHALF) return false;
            int const c = static_cast<int>(io[0].desc.dims.d[1]);
            auto const fmt = io[0].desc.format;
            if (c == 64 || c == 128) return fmt == TensorFormat::kLINEAR || fmt == TensorFormat::kHWC8;
            return fmt == TensorFormat::kLINEAR;
        }
        if (io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 1 || p == 3) return io[p].desc.type == io[0].desc.type;
        return io[p].desc.type == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 3 || no != 1 || in[0].desc.dims.nbDims != 4) return 1;
        int const c = static_cast<int>(in[0].desc.dims.d[1]);
        return (c == 12 || c == 64 || c == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const C  = static_cast<int>(inDesc[0].dims.d[1]);
        int const HW = static_cast<int>(inDesc[0].dims.d[2]) * static_cast<int>(inDesc[0].dims.d[3]);
        int const grid = (HW + 63) / 64;
        float const sc = scale2_ ? 2.0f : 1.0f;
        bool const is_hwc = (inDesc[0].format == TensorFormat::kHWC8);
        if (inDesc[0].type == DataType::kBF16) {
            auto const* x = static_cast<__nv_bfloat16 const*>(in[0]);
            auto const* w = static_cast<__nv_bfloat16 const*>(in[1]);
            auto const* b = static_cast<float const*>(in[2]);
            auto* y       = static_cast<__nv_bfloat16*>(out[0]);
            if (C == 12)      pa_nchw_to_nhwc_12_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(x, w, b, y, HW, sc);
            else if (C == 64) {
                if (is_hwc) pa_nchw_to_nhwc_64_kernel<__nv_bfloat16, true><<<grid, 256, 0, stream>>>(x, w, b, y, HW, sc);
                else        pa_nchw_to_nhwc_64_kernel<__nv_bfloat16, false><<<grid, 256, 0, stream>>>(x, w, b, y, HW, sc);
            } else {
                if (is_hwc) pa_nchw_to_nhwc_128_kernel<__nv_bfloat16, true><<<grid, 256, 0, stream>>>(x, w, b, y, HW, sc);
                else        pa_nchw_to_nhwc_128_kernel<__nv_bfloat16, false><<<grid, 256, 0, stream>>>(x, w, b, y, HW, sc);
            }
        } else {
            auto const* x = static_cast<__half const*>(in[0]);
            auto const* w = static_cast<__half const*>(in[1]);
            auto const* b = static_cast<float const*>(in[2]);
            auto* y       = static_cast<__half*>(out[0]);
            if (C == 12)      pa_nchw_to_nhwc_12_kernel<__half><<<grid, 128, 0, stream>>>(x, w, b, y, HW, sc);
            else if (C == 64) {
                if (is_hwc) pa_nchw_to_nhwc_64_kernel<__half, true><<<grid, 256, 0, stream>>>(x, w, b, y, HW, sc);
                else        pa_nchw_to_nhwc_64_kernel<__half, false><<<grid, 256, 0, stream>>>(x, w, b, y, HW, sc);
            } else {
                if (is_hwc) pa_nchw_to_nhwc_128_kernel<__half, true><<<grid, 256, 0, stream>>>(x, w, b, y, HW, sc);
                else        pa_nchw_to_nhwc_128_kernel<__half, false><<<grid, 256, 0, stream>>>(x, w, b, y, HW, sc);
            }
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class PaNchwToNhwcCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    PaNchwToNhwcCreator() { f_[0] = {"scale2", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnyPaNchwToNhwc"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t s2 = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "scale2")) s2 = v;
            }
        }
        return new (std::nothrow) PaNchwToNhwcPlugin(s2);
    }
};

// =========================================================================================
// PLUGIN 10: FR_AnyEcaAdd (Bit-Deterministic Single-Pass Gate Finalize + 4-row Scale-Add)
// =========================================================================================

constexpr int ECA_BLOCKS = 64;

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void eca_reduce_det_kernel(ActT const* __restrict__ z_nhwc, float* __restrict__ part_buf, int M) {
    int const tid = threadIdx.x;
    int const c8  = (tid & 15) * 8;
    int const row_in_blk = (tid >> 4);

    float acc[8] = {};
    for (int p = blockIdx.x * 16 + row_in_blk; p < M; p += ECA_BLOCKS * 16) {
        uint4 u = __ldg(reinterpret_cast<uint4 const*>(z_nhwc + static_cast<size_t>(p) * 128 + c8));
        unsigned const* up = reinterpret_cast<unsigned const*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = u32_to_f2<ActT>(up[k]);
            acc[2 * k]     += f.x;
            acc[2 * k + 1] += f.y;
        }
    }
    int const lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 16);
    __shared__ float sm_w[8][128];
    if ((lane & 16) == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) sm_w[warp][c8 + k] = acc[k];
    }
    __syncthreads();
    if (tid < 128) {
        float tot = (sm_w[0][tid] + sm_w[1][tid]) + (sm_w[2][tid] + sm_w[3][tid])
                  + (sm_w[4][tid] + sm_w[5][tid]) + (sm_w[6][tid] + sm_w[7][tid]);
        part_buf[blockIdx.x * 128 + tid] = tot;
    }
}

__global__ __launch_bounds__(256, 1)
void eca_finalize_gates_kernel(float* __restrict__ part_buf, float const* __restrict__ w3, float inv_M) {
    __shared__ float sm_part[2][128];
    __shared__ float sm_mean[130];
    int const tid = threadIdx.x;
    int const q = tid >> 7, c = tid & 127;
    float s = 0.f;
    #pragma unroll
    for (int b = 0; b < 32; ++b) s += part_buf[(q * 32 + b) * 128 + c];
    sm_part[q][c] = s;
    __syncthreads();
    if (tid < 128) sm_mean[tid + 1] = (sm_part[0][tid] + sm_part[1][tid]) * inv_M;
    if (tid == 0) { sm_mean[0] = 0.f; sm_mean[129] = 0.f; }
    __syncthreads();
    if (tid < 128) {
        float const v = sm_mean[tid] * w3[0] + sm_mean[tid + 1] * w3[1] + sm_mean[tid + 2] * w3[2];
        part_buf[tid] = 2.0f / (1.0f + __expf(-v));
    }
}

template <typename ActT, bool HAS_SKIP>
__global__ __launch_bounds__(256, 4)
void eca_scale_add_kernel(
    ActT const* __restrict__ base_nhwc,
    ActT const* __restrict__ z_nhwc,
    float const* __restrict__ gate_buf,
    ActT const* __restrict__ skip_nhwc,
    float const* __restrict__ skip_gain,
    ActT* __restrict__ out_nhwc,
    int M)
{
    __shared__ float sm_gate[128];
    __shared__ float sm_gain[128];
    int const tid = threadIdx.x;
    if (tid < 128) {
        sm_gate[tid] = __ldg(gate_buf + tid);
        if constexpr (HAS_SKIP) sm_gain[tid] = __ldg(skip_gain + tid);
    }
    __syncthreads();

    int const c8 = (tid & 15) * 8;
    float g8[8];
    float sg8[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        g8[k] = sm_gate[c8 + k];
        if constexpr (HAS_SKIP) sg8[k] = sm_gain[c8 + k];
    }

    int const base_p = blockIdx.x * 64 + (tid >> 4);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int const p = base_p + it * 16;
        if (p < M) {
            size_t const off = static_cast<size_t>(p) * 128u + c8;
            uint4 const ub = __ldg(reinterpret_cast<uint4 const*>(base_nhwc + off));
            uint4 const uz = __ldg(reinterpret_cast<uint4 const*>(z_nhwc + off));
            float2 b0 = u32_to_f2<ActT>(ub.x), z0 = u32_to_f2<ActT>(uz.x);
            float2 b1 = u32_to_f2<ActT>(ub.y), z1 = u32_to_f2<ActT>(uz.y);
            float2 b2 = u32_to_f2<ActT>(ub.z), z2 = u32_to_f2<ActT>(uz.z);
            float2 b3 = u32_to_f2<ActT>(ub.w), z3 = u32_to_f2<ActT>(uz.w);
            if constexpr (HAS_SKIP) {
                uint4 const us = __ldg(reinterpret_cast<uint4 const*>(skip_nhwc + off));
                float2 const s0 = u32_to_f2<ActT>(us.x);
                float2 const s1 = u32_to_f2<ActT>(us.y);
                float2 const s2 = u32_to_f2<ActT>(us.z);
                float2 const s3 = u32_to_f2<ActT>(us.w);
                b0.x = fmaf(s0.x, sg8[0], b0.x); b0.y = fmaf(s0.y, sg8[1], b0.y);
                b1.x = fmaf(s1.x, sg8[2], b1.x); b1.y = fmaf(s1.y, sg8[3], b1.y);
                b2.x = fmaf(s2.x, sg8[4], b2.x); b2.y = fmaf(s2.y, sg8[5], b2.y);
                b3.x = fmaf(s3.x, sg8[6], b3.x); b3.y = fmaf(s3.y, sg8[7], b3.y);
            }
            uint4 yo;
            yo.x = f2_to_u32<ActT>(fmaf(z0.x, g8[0], b0.x), fmaf(z0.y, g8[1], b0.y));
            yo.y = f2_to_u32<ActT>(fmaf(z1.x, g8[2], b1.x), fmaf(z1.y, g8[3], b1.y));
            yo.z = f2_to_u32<ActT>(fmaf(z2.x, g8[4], b2.x), fmaf(z2.y, g8[5], b2.y));
            yo.w = f2_to_u32<ActT>(fmaf(z3.x, g8[6], b3.x), fmaf(z3.y, g8[7], b3.y));
            *reinterpret_cast<uint4*>(out_nhwc + off) = yo;
        }
    }
}

class EcaAddPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t has_skip_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"has_skip", &has_skip_, PluginFieldType::kINT32, 1}; }
    int nb_in() const noexcept { return has_skip_ ? 5 : 3; }
public:
    explicit EcaAddPlugin(int32_t hs = 0) : has_skip_(hs ? 1 : 0) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) EcaAddPlugin(has_skip_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyEcaAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != nb_in()) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != nb_in() || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != nb_in() || no != 1 || p < 0 || p >= ni + 1 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        if (p == 1 || p == ni || (has_skip_ && p == 3)) return io[p].desc.type == io[0].desc.type;
        return io[p].desc.type == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != nb_in() || no != 1) return 1;
        if (in[0].desc.dims.nbDims != 4 || in[0].desc.dims.d[0] != 1 || in[0].desc.dims.d[3] != 128) return 1;
        if (has_skip_) {
            if (in[3].desc.dims.nbDims != 4 || in[3].desc.dims.d[0] != 1 || in[3].desc.dims.d[3] != 128) return 1;
            if (in[4].desc.dims.nbDims != 1 || in[4].desc.dims.d[0] != 128) return 1;
        }
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        return ECA_BLOCKS * 128 * sizeof(float);
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const M = static_cast<int>(inDesc[0].dims.d[1]) * static_cast<int>(inDesc[0].dims.d[2]);
        float* part_buf = static_cast<float*>(workspace);
        float const inv_M = 1.0f / static_cast<float>(M);
        int const add_grid = (M + 63) / 64;
        if (inDesc[0].type == DataType::kBF16) {
            eca_reduce_det_kernel<__nv_bfloat16><<<ECA_BLOCKS, 256, 0, stream>>>(
                static_cast<__nv_bfloat16 const*>(in[1]), part_buf, M);
            eca_finalize_gates_kernel<<<1, 256, 0, stream>>>(part_buf, static_cast<float const*>(in[2]), inv_M);
            if (has_skip_) {
                eca_scale_add_kernel<__nv_bfloat16, true><<<add_grid, 256, 0, stream>>>(
                    static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                    part_buf, static_cast<__nv_bfloat16 const*>(in[3]), static_cast<float const*>(in[4]),
                    static_cast<__nv_bfloat16*>(out[0]), M);
            } else {
                eca_scale_add_kernel<__nv_bfloat16, false><<<add_grid, 256, 0, stream>>>(
                    static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                    part_buf, nullptr, nullptr, static_cast<__nv_bfloat16*>(out[0]), M);
            }
        } else {
            eca_reduce_det_kernel<__half><<<ECA_BLOCKS, 256, 0, stream>>>(
                static_cast<__half const*>(in[1]), part_buf, M);
            eca_finalize_gates_kernel<<<1, 256, 0, stream>>>(part_buf, static_cast<float const*>(in[2]), inv_M);
            if (has_skip_) {
                eca_scale_add_kernel<__half, true><<<add_grid, 256, 0, stream>>>(
                    static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                    part_buf, static_cast<__half const*>(in[3]), static_cast<float const*>(in[4]),
                    static_cast<__half*>(out[0]), M);
            } else {
                eca_scale_add_kernel<__half, false><<<add_grid, 256, 0, stream>>>(
                    static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                    part_buf, nullptr, nullptr, static_cast<__half*>(out[0]), M);
            }
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class EcaAddCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    EcaAddCreator() { f_[0] = {"has_skip", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnyEcaAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t hs = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "has_skip")) hs = v;
            }
        }
        return new (std::nothrow) EcaAddPlugin(hs);
    }
};

// =========================================================================================
// PLUGIN 11: FR_AnyLayerNorm (STRICT IEEE)
// =========================================================================================

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void layernorm_128_kernel(
    ActT const* __restrict__ x,
    float const* __restrict__ w,
    float const* __restrict__ b,
    ActT* __restrict__ y,
    int M)
{
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int const c0 = lane * 4;
    size_t const off = static_cast<size_t>(row) * 128u + c0;
    uint2 const u = __ldg(reinterpret_cast<uint2 const*>(x + off));
    float2 const f0 = u32_to_f2<ActT>(u.x);
    float2 const f1 = u32_to_f2<ActT>(u.y);
    float sum = (f0.x + f0.y) + (f1.x + f1.y);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    float const mean = sum * (1.0f / 128.0f);
    float const d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float sq = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
    float4 const lw = __ldg(reinterpret_cast<float4 const*>(w + c0));
    float4 const lb = __ldg(reinterpret_cast<float4 const*>(b + c0));
    uint2 yo;
    yo.x = f2_to_u32<ActT>(fmaf(d0 * inv, lw.x, lb.x), fmaf(d1 * inv, lw.y, lb.y));
    yo.y = f2_to_u32<ActT>(fmaf(d2 * inv, lw.z, lb.z), fmaf(d3 * inv, lw.w, lb.w));
    *reinterpret_cast<uint2*>(y + off) = yo;
}

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void layernorm_48_kernel(
    ActT const* __restrict__ x,
    float const* __restrict__ w,
    float const* __restrict__ b,
    ActT* __restrict__ y,
    int M)
{
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int const c0 = lane * 2;
    size_t const off = static_cast<size_t>(row) * 48u + c0;
    float2 f = make_float2(0.f, 0.f);
    if (lane < 24) {
        unsigned const u = __ldg(reinterpret_cast<unsigned const*>(x + off));
        f = u32_to_f2<ActT>(u);
    }
    float sum = f.x + f.y;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    float const mean = sum * (1.0f / 48.0f);
    float d0 = 0.f, d1 = 0.f, sq = 0.f;
    if (lane < 24) {
        d0 = f.x - mean; d1 = f.y - mean;
        sq = d0 * d0 + d1 * d1;
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    float const inv = rsqrtf(sq * (1.0f / 48.0f) + 1e-5f);
    if (lane < 24) {
        float2 const lw = __ldg(reinterpret_cast<float2 const*>(w + c0));
        float2 const lb = __ldg(reinterpret_cast<float2 const*>(b + c0));
        unsigned const yo = f2_to_u32<ActT>(fmaf(d0 * inv, lw.x, lb.x), fmaf(d1 * inv, lw.y, lb.y));
        *reinterpret_cast<unsigned*>(y + off) = yo;
    }
}

template <typename ActT>
__global__ __launch_bounds__(256, 4)
void layernorm_gen_kernel(
    ActT const* __restrict__ x,
    float const* __restrict__ w,
    float const* __restrict__ b,
    ActT* __restrict__ y,
    int M, int C, float inv_C)
{
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    size_t const base = static_cast<size_t>(row) * static_cast<size_t>(C);
    float sum = 0.f;
    for (int c = lane; c < C; c += 32) sum += act_to_f32<ActT>(x[base + c]);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    float const mean = sum * inv_C;
    float sq = 0.f;
    for (int c = lane; c < C; c += 32) {
        float const d = act_to_f32<ActT>(x[base + c]) - mean;
        sq = fmaf(d, d, sq);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    float const inv = rsqrtf(sq * inv_C + 1e-5f);
    for (int c = lane; c < C; c += 32) {
        float const d = act_to_f32<ActT>(x[base + c]) - mean;
        y[base + c] = f32_to_act<ActT>(fmaf(d * inv, w[c], b[c]));
    }
}

class LayerNormPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) LayerNormPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyLayerNorm"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 3) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 3 || no != 1 || p < 0 || p >= 4 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        if (p == 3) return io[3].desc.type == io[0].desc.type;
        return io[p].desc.type == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (!in || ni != 3 || no != 1 || in[0].desc.dims.nbDims < 2) ? 1 : 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const nd = inDesc[0].dims.nbDims;
        int const C = static_cast<int>(inDesc[0].dims.d[nd - 1]);
        int M = 1;
        for (int i = 0; i < nd - 1; ++i) M *= static_cast<int>(inDesc[0].dims.d[i]);
        int const grid = (M + 7) / 8;
        auto const* w = static_cast<float const*>(in[1]);
        auto const* b = static_cast<float const*>(in[2]);
        if (inDesc[0].type == DataType::kBF16) {
            auto const* x = static_cast<__nv_bfloat16 const*>(in[0]);
            auto* y = static_cast<__nv_bfloat16*>(out[0]);
            if (C == 128)     layernorm_128_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(x, w, b, y, M);
            else if (C == 48) layernorm_48_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(x, w, b, y, M);
            else              layernorm_gen_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(x, w, b, y, M, C, 1.0f / static_cast<float>(C));
        } else {
            auto const* x = static_cast<__half const*>(in[0]);
            auto* y = static_cast<__half*>(out[0]);
            if (C == 128)     layernorm_128_kernel<__half><<<grid, 256, 0, stream>>>(x, w, b, y, M);
            else if (C == 48) layernorm_48_kernel<__half><<<grid, 256, 0, stream>>>(x, w, b, y, M);
            else              layernorm_gen_kernel<__half><<<grid, 256, 0, stream>>>(x, w, b, y, M, C, 1.0f / static_cast<float>(C));
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class LayerNormCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyLayerNorm"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) LayerNormPlugin();
    }
};

// =========================================================================================
// PLUGIN 12: FR_AnySixDenseAdd (Dispatches PTX MMA kernel in any_fast_kernels.cu)
// =========================================================================================

class SixDenseAddPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t depth_{6};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"depth", &depth_, PluginFieldType::kINT32, 1}; }
public:
    explicit SixDenseAddPlugin(int32_t depth = 6) : depth_(depth) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) SixDenseAddPlugin(depth_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnySixDenseAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != depth_ + 3) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != depth_ + 3 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != depth_ + 3 || no != 1 || p < 0 || p >= ni + 1 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        if (p == depth_ + 2) return io[p].desc.type == DataType::kFLOAT;
        return io[p].desc.type == io[0].desc.type;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || (depth_ != 6 && depth_ != 7) || ni != depth_ + 3 || no != 1) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[3] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        return init_fast_smem_attrs() ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[1]) * static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) {
            __nv_bfloat16 const* taps[7];
            for (int d = 0; d < depth_; ++d) taps[d] = static_cast<__nv_bfloat16 const*>(in[d]);
            launch_six_dense_add<__nv_bfloat16>(
                depth_, taps, static_cast<__nv_bfloat16 const*>(in[depth_]),
                static_cast<__nv_bfloat16 const*>(in[depth_ + 1]),
                static_cast<float const*>(in[depth_ + 2]),
                static_cast<__nv_bfloat16*>(out[0]), M, stream);
        } else {
            __half const* taps[7];
            for (int d = 0; d < depth_; ++d) taps[d] = static_cast<__half const*>(in[d]);
            launch_six_dense_add<__half>(
                depth_, taps, static_cast<__half const*>(in[depth_]),
                static_cast<__half const*>(in[depth_ + 1]),
                static_cast<float const*>(in[depth_ + 2]),
                static_cast<__half*>(out[0]), M, stream);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class SixDenseAddCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    SixDenseAddCreator() { f_[0] = {"depth", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnySixDenseAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t d = 6;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "depth")) d = v;
            }
        }
        return new (std::nothrow) SixDenseAddPlugin(d);
    }
};

// =========================================================================================
// PLUGIN 13: FR_AnyIetAttention (Dispatches fast-math IET kernels in any_fast_kernels.cu)
// =========================================================================================

class IetAttentionPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t mode_{0}, n_near_{2}, half_qk_{1}, emit_ids_{1};
    PluginField f_[4];
    PluginFieldCollection fc_{4, f_};
    void init_f() noexcept {
        f_[0] = {"mode",     &mode_,     PluginFieldType::kINT32, 1};
        f_[1] = {"n_near",   &n_near_,   PluginFieldType::kINT32, 1};
        f_[2] = {"half_qk",  &half_qk_,  PluginFieldType::kINT32, 1};
        f_[3] = {"emit_ids", &emit_ids_, PluginFieldType::kINT32, 1};
    }
    int32_t req_inputs() const noexcept { return (mode_ == 0) ? 4 : (mode_ == 1 ? 6 : 5); }
public:
    IetAttentionPlugin(int32_t md = 0, int32_t nn = 2, int32_t hq = 1, int32_t em = 1)
        : mode_(md), n_near_(nn), half_qk_(hq), emit_ids_(em) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) IetAttentionPlugin(mode_, n_near_, half_qk_, emit_ids_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyIetAttention"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getNbOutputs() const noexcept override {
        if (mode_ == 0) return 3;
        if (mode_ == 1) return emit_ids_ ? 2 : 1;
        return 1;
    }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || ni != req_inputs() || no != getNbOutputs()) return 1;
        out[0] = DataType::kHALF;
        if (mode_ == 0) { out[1] = DataType::kINT32; out[2] = DataType::kFLOAT; }
        else if (mode_ == 1 && emit_ids_) { out[1] = DataType::kINT32; }
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t,
                            DimsExprs* out, int32_t no, IExprBuilder& eb) noexcept override {
        if (!in || !out || ni != req_inputs() || no != getNbOutputs()) return 1;
        int const nf = 4 - n_near_;
        auto const* th_e = eb.operation(DimensionOperation::kCEIL_DIV, *in[0].d[1], *eb.constant(16));
        auto const* tw_e = eb.operation(DimensionOperation::kCEIL_DIV, *in[0].d[2], *eb.constant(16));
        auto const* nt_e = eb.operation(DimensionOperation::kPROD, *th_e, *tw_e);
        out[0].nbDims = 4;
        out[0].d[0] = eb.constant(nf); out[0].d[1] = nt_e;
        out[0].d[2] = eb.constant(256); out[0].d[3] = eb.constant(32);
        if (mode_ == 0 || (mode_ == 1 && emit_ids_)) {
            out[1].nbDims = 3;
            out[1].d[0] = eb.constant(nf); out[1].d[1] = nt_e; out[1].d[2] = eb.constant(4);
            if (mode_ == 0) {
                out[2].nbDims = 3;
                out[2].d[0] = eb.constant(nf); out[2].d[1] = nt_e; out[2].d[2] = eb.constant(4);
            }
        }
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != req_inputs() || no != getNbOutputs() || p < 0 || p >= ni + no) return false;
        if (io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p < ni) {
            if (p == 0 || p == 1) return io[p].desc.type == DataType::kHALF;
            if (p == 2 || p == 3) return io[p].desc.type == DataType::kFLOAT;
            if (p == 4) return io[p].desc.type == DataType::kINT32;
            if (p == 5) return io[p].desc.type == DataType::kFLOAT;
            return false;
        }
        int const op = p - ni;
        if (op == 0) return io[p].desc.type == DataType::kHALF;
        if (op == 1) return io[p].desc.type == DataType::kINT32;
        if (op == 2) return io[p].desc.type == DataType::kFLOAT;
        return false;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != req_inputs() || no != getNbOutputs()) return 1;
        if (mode_ < 0 || mode_ > 2 || n_near_ < 1 || n_near_ > 3 || (mode_ == 0 && !emit_ids_)) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[0] == 1 && in[0].desc.dims.d[3] == 448) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        if (mode_ == 2) return 0;
        int const maxH = static_cast<int>(in[0].max.d[1] > 0 ? in[0].max.d[1] : in[0].desc.dims.d[1]);
        int const maxW = static_cast<int>(in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2]);
        if (maxH <= 0 || maxW <= 0) return 0;
        size_t const max_nt = static_cast<size_t>((maxH + 15) / 16) * static_cast<size_t>((maxW + 15) / 16);
        size_t const nf = static_cast<size_t>(4 - n_near_);
        return align256(2u * nf * max_nt * 24u * sizeof(float));
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        return init_strict_smem_attrs() ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (mode_ != 2 && !workspace) return 1;
        int const H = static_cast<int>(inDesc[0].dims.d[1]);
        int const W = static_cast<int>(inDesc[0].dims.d[2]);
        launch_iet_attention(
            mode_, n_near_, half_qk_, emit_ids_,
            static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
            static_cast<float const*>(in[2]), static_cast<float const*>(in[3]),
            (mode_ >= 1) ? static_cast<int32_t const*>(in[4]) : nullptr,
            (mode_ == 1) ? static_cast<float const*>(in[5]) : nullptr,
            static_cast<__half*>(out[0]),
            (mode_ == 0 || (mode_ == 1 && emit_ids_)) ? static_cast<int32_t*>(out[1]) : nullptr,
            (mode_ == 0) ? static_cast<float*>(out[2]) : nullptr,
            workspace, H, W, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class IetAttentionCreator final : public IPluginCreatorV3One {
    PluginField f_[4];
    PluginFieldCollection fc_{4, f_};
public:
    IetAttentionCreator() {
        f_[0] = {"mode",     nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"n_near",   nullptr, PluginFieldType::kINT32, 1};
        f_[2] = {"half_qk",  nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"emit_ids", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "FR_AnyIetAttention"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t md = 0, nn = 2, hq = 1, em = 1;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "mode")) md = v;
                else if (!std::strcmp(fc->fields[i].name, "n_near")) nn = v;
                else if (!std::strcmp(fc->fields[i].name, "half_qk")) hq = v;
                else if (!std::strcmp(fc->fields[i].name, "emit_ids")) em = v;
            }
        }
        return new (std::nothrow) IetAttentionPlugin(md, nn, hq, em);
    }
};

// =========================================================================================
// PLUGIN 14: FR_AnyLumaGuard (Exact IEEE FP32 Arbitrary-Size LumaGuard for FlashRelayDenoise)
// =========================================================================================

namespace lg_any {

constexpr int LG_W = 32, LG_H = 8, LG_T = LG_W * LG_H;

struct LgPtrs {
    float *h, *band, *mean, *diff[4], *stats[5], *variance, *repeat[21], *gate, *grain, *grid[5], *clean;
};

static inline LgPtrs make_lg_ptrs(float* base, size_t S) noexcept {
    LgPtrs p{};
    p.h        = base + 0u * S;
    p.band     = base + 1u * S;
    p.mean     = base + 2u * S;
    for (int i = 0; i < 4;  ++i) p.diff[i]   = base + (3u  + i) * S;
    for (int i = 0; i < 5;  ++i) p.stats[i]  = base + (7u  + i) * S;
    p.variance = base + 12u * S;
    for (int i = 0; i < 21; ++i) p.repeat[i] = base + (13u + i) * S;
    p.gate     = base + 34u * S;
    p.grain    = base + 35u * S;
    for (int i = 0; i < 5;  ++i) p.grid[i]   = base + (36u + i) * S;
    p.clean    = base + 41u * S;
    return p;
}

__device__ __forceinline__ float lg_sq(float x) { return x * x; }

__device__ __forceinline__ int lg_mirror(int x, int n) {
    int const m = 2 * n - 2;
    int j = x % m;
    if (j < 0) j += m;
    return (n - 1) - abs(j - (n - 1));
}

__device__ __forceinline__ float lg_luma(float const* p, size_t plane, size_t idx) {
    return (p[idx] * .299f + p[idx + plane] * .587f + p[idx + 2u * plane] * .114f) * 255.f;
}

__device__ __forceinline__ float2 lg_cubic(float a, float b, float c, float d, float e) {
    return make_float2((-9.f * a + 67.f * b + 225.f * c - 27.f * d) * (1.f / 256.f),
                       (-27.f * b + 225.f * c + 67.f * d - 9.f * e) * (1.f / 256.f));
}

__global__ __launch_bounds__(256, 4)
void lg_prepare(float const* __restrict__ in, float const* __restrict__ raw, LgPtrs p, int H_lr, int W_lr) {
    __shared__ float tile[LG_H + 4][LG_W + 4];
    int const x = threadIdx.x, y = threadIdx.y, u = LG_W * blockIdx.x, v = LG_H * blockIdx.y;
    size_t const S = static_cast<size_t>(H_lr) * W_lr;
    for (int j = y * LG_W + x; j < (LG_H + 4) * (LG_W + 4); j += LG_T) {
        int const a = j % (LG_W + 4), b = j / (LG_W + 4);
        int const ky = min(H_lr - 1, max(0, v + b - 2));
        int const kx = min(W_lr - 1, max(0, u + a - 2));
        tile[b][a] = lg_luma(in, S, static_cast<size_t>(ky) * W_lr + kx);
    }
    __syncthreads();
    int const X = u + x, Y = v + y;
    if (X >= W_lr || Y >= H_lr) return;
    size_t const i = static_cast<size_t>(Y) * W_lr + X;
    int const xm = X ? (x + 1) : (x + 3), xp = (X == W_lr - 1) ? (x + 1) : (x + 3);
    int const ym = Y ? (y + 1) : (y + 3), yp = (Y == H_lr - 1) ? (y + 1) : (y + 3);
    float const a = tile[ym][xm],    b = tile[ym][x + 2],    c = tile[ym][xp];
    float const d = tile[y + 2][xm], e = tile[y + 2][x + 2], f = tile[y + 2][xp];
    float const g = tile[yp][xm],    k = tile[yp][x + 2],    l = tile[yp][xp];
    float const dx = ((c - a) + 2.f * (f - d) + (l - g)) * .125f;
    float const dy = ((g - a) + 2.f * (k - b) + (l - c)) * .125f;
    float const h  = e - ((a + 2.f * b + c) + 2.f * (d + 2.f * e + f) + (g + 2.f * k + l)) * .0625f;
    p.h[i] = h;
    p.band[i] = h * rsqrtf(1.f + h * h / 81.f);
    p.stats[0][i] = dx * dx;
    p.stats[1][i] = dy * dy;
    p.stats[2][i] = dx * dy;
    p.stats[3][i] = h * h;
    float2 r[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        float const* row = tile[y + j] + x;
        r[j] = lg_cubic(row[0], row[1], row[2], row[3], row[4]);
    }
    float2 const left  = lg_cubic(r[0].x, r[1].x, r[2].x, r[3].x, r[4].x);
    float2 const right = lg_cubic(r[0].y, r[1].y, r[2].y, r[3].y, r[4].y);
    int const W_hr = 2 * W_lr;
    size_t const j = static_cast<size_t>(2 * Y) * W_hr + (2 * X);
    size_t const S_hr = 4u * S;
    float const d0 = lg_luma(raw, S_hr, j)            - left.x;
    float const d1 = lg_luma(raw, S_hr, j + 1u)       - right.x;
    float const d2 = lg_luma(raw, S_hr, j + W_hr)     - left.y;
    float const d3 = lg_luma(raw, S_hr, j + W_hr + 1) - right.y;
    p.diff[0][i] = d0; p.diff[1][i] = d1; p.diff[2][i] = d2; p.diff[3][i] = d3;
    p.mean[i] = (d0 + d1 + d2 + d3) * .25f;
}

template <int R, int Step>
__device__ __forceinline__ float lg_blur1(float const* x) {
    float const a = x[-Step] + x[Step];
    if constexpr (R == 1) return .25f * (2.f * x[0] + a);
    float const b = x[-2 * Step] + x[2 * Step];
    if constexpr (R == 2) return (6.f * x[0] + 4.f * a + b) * (1.f / 16.f);
    float const c = x[-3 * Step] + x[3 * Step];
    if constexpr (R == 3) return (20.f * x[0] + 15.f * a + 6.f * b + c) * (1.f / 64.f);
    return (70.f * x[0] + 56.f * a + 28.f * b + 8.f * c + x[-4 * Step] + x[4 * Step]) * (1.f / 256.f);
}

template <int R, int Step = 1>
__device__ __forceinline__ float lg_blur2(float const* src, int H_d, int W_d) {
    constexpr int Pad = R * Step, P = LG_W + 2 * Pad, Rows = LG_H + 2 * Pad;
    __shared__ float a[Rows][P], b[Rows * LG_W];
    int const x = threadIdx.x, y = threadIdx.y;
    int const u = LG_W * blockIdx.x, v = LG_H * blockIdx.y;
    __syncthreads();
    for (int j = y * LG_W + x; j < Rows * P; j += LG_T) {
        int const xx = j % P, yy = j / P;
        a[yy][xx] = src[static_cast<size_t>(lg_mirror(v + yy - Pad, H_d)) * W_d + lg_mirror(u + xx - Pad, W_d)];
    }
    __syncthreads();
    #pragma unroll
    for (int j = y; j < Rows; j += LG_H) b[j * LG_W + x] = lg_blur1<R, Step>(a[j] + x + Pad);
    __syncthreads();
    return lg_blur1<R, LG_W * Step>(b + (y + Pad) * LG_W + x);
}

__global__ __launch_bounds__(256, 4)
void lg_carrier(LgPtrs p, int H_lr, int W_lr) {
    float const c4 = lg_sq(lg_blur2<3, 2>(p.h, H_lr, W_lr));
    float const vr = lg_blur2<2>(p.stats[3], H_lr, W_lr);
    int const X = LG_W * blockIdx.x + threadIdx.x, Y = LG_H * blockIdx.y + threadIdx.y;
    if (X < W_lr && Y < H_lr) {
        size_t const i = static_cast<size_t>(Y) * W_lr + X;
        p.stats[4][i] = c4;
        p.variance[i] = vr;
    }
}

__global__ __launch_bounds__(256, 2)
void lg_correlation(LgPtrs p, int H_lr, int W_lr) {
    constexpr int B = 2 * LG_H, R = 6, A = R + 3, K = 2 * R + 1;
    __shared__ float ink[B + 2 * A][LG_W + 2 * A], prod[B + 2 * R][LG_W + 2 * R], tmp[B + 2 * R][LG_W];
    int const x = threadIdx.x, y = threadIdx.y, u = LG_W * blockIdx.x, v = B * blockIdx.y;
    int const s = blockIdx.z, r = (s > 4) ? 3 : 2, dir = (s + 3) % 4;
    int dy = (dir == 1) ? 0 : r, dx = (dir == 0) ? 0 : ((dir == 3) ? -r : r);
    if (s > 8) {
        int const a = (s <= 12) ? 2 : 3, b = (s <= 16) ? 1 : 2;
        dy = (dir & 1) ? b : ((dir == 0) ? a : -a);
        dx = (dir & 1) ? ((dir == 1) ? a : -a) : b;
    }
    for (int j = y * LG_W + x; j < (B + 2 * A) * (LG_W + 2 * A); j += LG_T) {
        int const a = j % (LG_W + 2 * A), b = j / (LG_W + 2 * A);
        ink[b][a] = p.band[static_cast<size_t>(lg_mirror(v + b - A, H_lr)) * W_lr + lg_mirror(u + a - A, W_lr)];
    }
    __syncthreads();
    for (int j = y * LG_W + x; j < (B + 2 * R) * (LG_W + 2 * R); j += LG_T) {
        int const a = j % (LG_W + 2 * R), b = j / (LG_W + 2 * R);
        int const mx = lg_mirror(u + a - R, W_lr), my = lg_mirror(v + b - R, H_lr);
        int const cx = mx - u + A, cy = my - v + A;
        if (cx >= 3 && cx < LG_W + 2 * A - 3 && cy >= 3 && cy < B + 2 * A - 3) {
            float const t = ink[cy][cx];
            prod[b][a] = s ? (.5f * t * (ink[cy + dy][cx + dx] + ink[cy - dy][cx - dx])) : (t * t);
        } else {
            float const t = __ldg(p.band + static_cast<size_t>(my) * W_lr + mx);
            if (!s) {
                prod[b][a] = t * t;
            } else {
                float const p1 = __ldg(p.band + static_cast<size_t>(lg_mirror(my + dy, H_lr)) * W_lr + lg_mirror(mx + dx, W_lr));
                float const p2 = __ldg(p.band + static_cast<size_t>(lg_mirror(my - dy, H_lr)) * W_lr + lg_mirror(mx - dx, W_lr));
                prod[b][a] = .5f * t * (p1 + p2);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = y; j < B + 2 * R; j += LG_H) {
        float sum = 0.f;
        #pragma unroll
        for (int a = 0; a < K; ++a) sum += prod[j][x + a];
        tmp[j][x] = sum / static_cast<float>(K);
    }
    __syncthreads();
    #pragma unroll
    for (int j = y; j < B; j += LG_H) {
        float sum = 0.f;
        #pragma unroll
        for (int b = 0; b < K; ++b) sum += tmp[j + b][x];
        if (u + x < W_lr && v + j < H_lr) {
            p.repeat[s][static_cast<size_t>(v + j) * W_lr + u + x] = sum / static_cast<float>(K);
        }
    }
}

__device__ __forceinline__ float lg_density(float const* h, int H_lr, int W_lr) {
    __shared__ float a[LG_H + 6][LG_W + 6];
    int const x = threadIdx.x, y = threadIdx.y, u = LG_W * blockIdx.x, v = LG_H * blockIdx.y;
    __syncthreads();
    for (int j = y * LG_W + x; j < (LG_H + 6) * (LG_W + 6); j += LG_T) {
        int const xx = j % (LG_W + 6), yy = j / (LG_W + 6);
        a[yy][xx] = h[static_cast<size_t>(lg_mirror(v + yy - 3, H_lr)) * W_lr + lg_mirror(u + xx - 3, W_lr)];
    }
    __syncthreads();
    float ab = 0.f, ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        float s = 0.f, q = 0.f;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            float const f = a[y + j][x + k];
            s += fabsf(f); q += f * f;
        }
        ab += s / 7.f; ss += q / 7.f;
    }
    return __saturatef((lg_sq(ab / 7.f) / (ss / 7.f + .05f) - .28f) / .23f);
}

__global__ __launch_bounds__(256, 4)
void lg_guide(LgPtrs p, int H_lr, int W_lr) {
    float const xx = lg_blur2<2>(p.stats[0], H_lr, W_lr);
    float const yy = lg_blur2<2>(p.stats[1], H_lr, W_lr);
    float const xy = lg_blur2<2>(p.stats[2], H_lr, W_lr);
    float const power = lg_blur2<2>(p.stats[4], H_lr, W_lr);
    float const var_blur = lg_blur2<2>(p.variance, H_lr, W_lr);
    float const den = lg_density(p.h, H_lr, W_lr);
    float const dc = lg_blur2<1>(p.mean, H_lr, W_lr);

    int const X = LG_W * blockIdx.x + threadIdx.x, Y = LG_H * blockIdx.y + threadIdx.y;
    if (X >= W_lr || Y >= H_lr) return;
    size_t const i = static_cast<size_t>(Y) * W_lr + X;

    float const var = p.variance[i], edge = xx + yy;
    float const dir = (lg_sq(xx - yy) + 4.f * lg_sq(xy)) / lg_sq(edge + 2.25f);
    float const witness = power / (var_blur + .18f);
    float const ink = lg_sq(__saturatef((.98f - .96f * witness) / .83f));
    float sum = 0.f;
    #pragma unroll
    for (int k = 1; k <= 8; ++k) sum += lg_sq(p.repeat[k][i]);
    float const r0 = p.repeat[0][i];
    float const rho = (sum * .125f) / lg_sq(r0 + .55f);
    float const gate = rsqrtf((1.f + lg_sq((edge + .06f * var) / 290.f)) * (1.f + .8f * dir));
    p.gate[i] = gate * ink / (1.f + lg_sq(rho / .115f));
    float const ex = (fmaxf(edge - .5f * var, 0.f) + .13f * var) / (25.f + .12f * var);
    #pragma unroll
    for (int k = 9; k <= 20; ++k) sum += lg_sq(p.repeat[k][i]);
    float const t = (sum * .05f) / lg_sq(r0 + .23f) / .012f;
    p.grain[i] = den / ((1.f + lg_sq(ex)) * (1.f + 1.35f * dir)) / (1.f + t * t * t);

    float const f = (edge + .05f * var) / 145.f;
    float const w = lg_sq(1.f / ((1.f + f * sqrtf(f)) * (1.f + dir)));
    float signal[4], energy = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        signal[j] = p.diff[j][i] - dc;
        energy += lg_sq(signal[j]);
    }
    float const weight = w * rsqrtf(1.f + energy * (1.f / 256.f));
    p.grid[0][i] = weight;
    #pragma unroll
    for (int j = 0; j < 4; ++j) p.grid[j + 1][i] = weight * signal[j];
}

__device__ __forceinline__ float lg_up(float const* a, int x, int y, int H_lr, int W_lr) {
    int const x0 = min(W_lr - 1, x / 2), y0 = min(H_lr - 1, y / 2);
    int const x1 = min(W_lr - 1, max(0, x0 + 2 * (x & 1) - 1));
    int const y1 = min(H_lr - 1, max(0, y0 + 2 * (y & 1) - 1));
    return (3.f * (3.f * a[static_cast<size_t>(y0) * W_lr + x0] + a[static_cast<size_t>(y0) * W_lr + x1]) +
            (3.f * a[static_cast<size_t>(y1) * W_lr + x0] + a[static_cast<size_t>(y1) * W_lr + x1])) * .0625f;
}

__global__ __launch_bounds__(256, 4)
void lg_subtract_grid(float const* __restrict__ rgb, float const* __restrict__ strength, LgPtrs p, int H_lr, int W_lr) {
    float const g0 = lg_blur2<4, 2>(p.grid[0], H_lr, W_lr);
    float est[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) est[j] = lg_blur2<4, 2>(p.grid[j + 1], H_lr, W_lr);

    int const X = LG_W * blockIdx.x + threadIdx.x, Y = LG_H * blockIdx.y + threadIdx.y;
    if (X >= W_lr || Y >= H_lr) return;
    int const x = X * 2, y = Y * 2;
    int const W_hr = 2 * W_lr;
    size_t const S_hr = 4u * static_cast<size_t>(H_lr) * W_lr;
    float const factor = (1.f + .125f * tanhf(strength[0])) / fmaxf(.1f, g0);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int const u = x + (j & 1), v = y + (j >> 1);
        size_t const i = static_cast<size_t>(v) * W_hr + u;
        p.clean[i] = lg_luma(rgb, S_hr, i) - est[j] * factor * lg_up(p.gate, u, v, H_lr, W_lr);
    }
}

__global__ __launch_bounds__(256, 4)
void lg_finish(float const* __restrict__ rgb, float const* __restrict__ strength, LgPtrs p, float* __restrict__ out, int H_lr, int W_lr) {
    int const H_hr = 2 * H_lr, W_hr = 2 * W_lr;
    float const b = lg_blur2<4>(p.clean, H_hr, W_hr);
    int const x = LG_W * blockIdx.x + threadIdx.x, y = LG_H * blockIdx.y + threadIdx.y;
    if (x >= W_hr || y >= H_hr) return;
    size_t const i = static_cast<size_t>(y) * W_hr + x;
    size_t const S_hr = static_cast<size_t>(H_hr) * W_hr;
    float const grain = lg_up(p.grain, x, y, H_lr, W_lr) * (.84f + .16f * tanhf(strength[1]));
    float const a = p.clean[i];
    float const t = (a + grain * (b - a) - lg_luma(rgb, S_hr, i)) * (1.f / 255.f);
    float const r = rgb[i], g = rgb[i + S_hr], z = rgb[i + 2u * S_hr];
    float const mn = fminf(r, fminf(g, z)), mx = fmaxf(r, fmaxf(g, z));
    float const d = (mn > 0.f && mx < 1.f) ? fmaxf(-mn, fminf(t, 1.f - mx)) : 0.f;
    out[i] = r + d; out[i + S_hr] = g + d; out[i + 2u * S_hr] = z + d;
}

}  // namespace lg_any

class LumaGuardPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) LumaGuardPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyLumaGuard"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 3) return 1;
        out[0] = DataType::kFLOAT;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != 1) return 1;
        out[0] = in[1];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        return io && ni == 3 && no == 1 && p >= 0 && p < 4 &&
               io[p].desc.type == DataType::kFLOAT && io[p].desc.format == TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 3 || no != 1) return 1;
        return (in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[1] == 3 &&
                in[1].desc.dims.nbDims == 4 && in[1].desc.dims.d[1] == 3 &&
                in[2].desc.dims.nbDims == 1 && in[2].desc.dims.d[0] == 2) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        int64_t const maxH = in[0].max.d[2] > 0 ? in[0].max.d[2] : in[0].desc.dims.d[2];
        int64_t const maxW = in[0].max.d[3] > 0 ? in[0].max.d[3] : in[0].desc.dims.d[3];
        if (maxH <= 0 || maxW <= 0) return 0;
        return align256(45u * static_cast<size_t>(maxH) * static_cast<size_t>(maxW) * sizeof(float));
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void* workspace, cudaStream_t stream) noexcept override {
        if (!workspace) return 1;
        int const H_lr = static_cast<int>(inDesc[0].dims.d[2]);
        int const W_lr = static_cast<int>(inDesc[0].dims.d[3]);
        if (H_lr < 4 || W_lr < 4) return 1;
        size_t const S = static_cast<size_t>(H_lr) * W_lr;
        auto const p = lg_any::make_lg_ptrs(static_cast<float*>(workspace), S);
        auto const* image    = static_cast<float const*>(in[0]);
        auto const* rgb      = static_cast<float const*>(in[1]);
        auto const* strength = static_cast<float const*>(in[2]);
        auto* yo             = static_cast<float*>(out[0]);

        dim3 const block(lg_any::LG_W, lg_any::LG_H);
        dim3 const lr((W_lr + lg_any::LG_W - 1) / lg_any::LG_W, (H_lr + lg_any::LG_H - 1) / lg_any::LG_H);
        dim3 const corr_grid((W_lr + lg_any::LG_W - 1) / lg_any::LG_W, (H_lr + 2 * lg_any::LG_H - 1) / (2 * lg_any::LG_H), 21);
        dim3 const hr_grid((2 * W_lr + lg_any::LG_W - 1) / lg_any::LG_W, (2 * H_lr + lg_any::LG_H - 1) / lg_any::LG_H);

        lg_any::lg_prepare<<<lr, block, 0, stream>>>(image, rgb, p, H_lr, W_lr);
        lg_any::lg_carrier<<<lr, block, 0, stream>>>(p, H_lr, W_lr);
        lg_any::lg_correlation<<<corr_grid, block, 0, stream>>>(p, H_lr, W_lr);
        lg_any::lg_guide<<<lr, block, 0, stream>>>(p, H_lr, W_lr);
        lg_any::lg_subtract_grid<<<lr, block, 0, stream>>>(rgb, strength, p, H_lr, W_lr);
        lg_any::lg_finish<<<hr_grid, block, 0, stream>>>(rgb, strength, p, yo, H_lr, W_lr);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class LumaGuardCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return "FR_AnyLumaGuard"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) LumaGuardPlugin();
    }
};

// =========================================================================================
// PLUGIN 15: FR_AnyConv3x3Res (All-Resolution Fused NHWC 128->128 3x3 Conv + Res/GELU)
// =========================================================================================

class Conv3x3ResPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t mode_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"mode", &mode_, PluginFieldType::kINT32, 1}; }
public:
    explicit Conv3x3ResPlugin(int32_t m = 0) : mode_(m) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Conv3x3ResPlugin(mode_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyConv3x3Res"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 3) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 3 || no != 1 || p < 0 || p >= 4 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        auto const dt = io[p].desc.type;
        if (p == 0) return dt == DataType::kBF16 || dt == DataType::kHALF;
        if (p == 1 || p == 3) return dt == io[0].desc.type;
        return dt == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 3 || no != 1 || mode_ < 0 || mode_ > 2) return 1;
        if (in[0].desc.dims.nbDims != 4 || in[0].desc.dims.d[0] != 1 || in[0].desc.dims.d[3] != 128) return 1;
        if (in[1].desc.dims.nbDims != 3 || in[1].desc.dims.d[0] != 36 || in[1].desc.dims.d[1] != 128 || in[1].desc.dims.d[2] != 32) return 1;
        if (in[2].desc.dims.nbDims != 1 || in[2].desc.dims.d[0] != 128) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        return init_fast_smem_attrs() ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[1]);
        int const W = static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) {
            launch_conv3x3_res<__nv_bfloat16>(
                mode_, static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                static_cast<float const*>(in[2]), static_cast<__nv_bfloat16*>(out[0]), H, W, stream);
        } else {
            launch_conv3x3_res<__half>(
                mode_, static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                static_cast<float const*>(in[2]), static_cast<__half*>(out[0]), H, W, stream);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class Conv3x3ResCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    Conv3x3ResCreator() { f_[0] = {"mode", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnyConv3x3Res"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t m = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                int32_t v = 0;
                if (!read_i32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "mode")) m = v;
            }
        }
        return new (std::nothrow) Conv3x3ResPlugin(m);
    }
};

// =========================================================================================
// PLUGIN 16: FR_AnyMultiTapReadout (Fused G5 3-Tap Readout + Residual, 0 Workspace)
// =========================================================================================

class MultiTapReadoutPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    float c_u_{0.5f};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"c_u", &c_u_, PluginFieldType::kFLOAT32, 1}; }
public:
    explicit MultiTapReadoutPlugin(float cu = 0.5f) : c_u_(cu) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) MultiTapReadoutPlugin(c_u_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_AnyMultiTapReadout"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }

    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 7) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 7 || no != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 7 || no != 1 || p < 0 || p >= 8 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        if (p == 0) return io[0].desc.type == DataType::kBF16 || io[0].desc.type == DataType::kHALF;
        return io[p].desc.type == io[0].desc.type;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 7 || no != 1 || !std::isfinite(c_u_)) return 1;
        for (int i = 0; i < 6; ++i) {
            if (in[i].desc.dims.nbDims != 4 || in[i].desc.dims.d[0] != 1 || in[i].desc.dims.d[3] != 128) return 1;
        }
        if (in[6].desc.dims.nbDims != 3 || in[6].desc.dims.d[0] != 3 ||
            in[6].desc.dims.d[1] != 128 || in[6].desc.dims.d[2] != 128) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override {
        return init_fast_smem_attrs() ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[1]) * static_cast<int>(inDesc[0].dims.d[2]);
        if (inDesc[0].type == DataType::kBF16) {
            launch_multi_tap_readout<__nv_bfloat16>(
                static_cast<__nv_bfloat16 const*>(in[0]), static_cast<__nv_bfloat16 const*>(in[1]),
                static_cast<__nv_bfloat16 const*>(in[2]), static_cast<__nv_bfloat16 const*>(in[3]),
                static_cast<__nv_bfloat16 const*>(in[4]), static_cast<__nv_bfloat16 const*>(in[5]),
                static_cast<__nv_bfloat16 const*>(in[6]), static_cast<__nv_bfloat16*>(out[0]),
                M, c_u_, stream);
        } else {
            launch_multi_tap_readout<__half>(
                static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
                static_cast<__half const*>(in[2]), static_cast<__half const*>(in[3]),
                static_cast<__half const*>(in[4]), static_cast<__half const*>(in[5]),
                static_cast<__half const*>(in[6]), static_cast<__half*>(out[0]),
                M, c_u_, stream);
        }
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
};

class MultiTapReadoutCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
public:
    MultiTapReadoutCreator() { f_[0] = {"c_u", nullptr, PluginFieldType::kFLOAT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_AnyMultiTapReadout"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        float cu = 0.5f;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                float v = 0.5f;
                if (!read_f32_field(fc->fields[i], v)) return nullptr;
                if (!std::strcmp(fc->fields[i].name, "c_u")) cu = v;
            }
        }
        return new (std::nothrow) MultiTapReadoutPlugin(cu);
    }
};

}  // namespace fr_any_v3

extern "C" FR_ANY_EXPORT IPluginCreatorInterface* const* getCreators(int32_t& nbCreators) {
    static fr_any_v3::StdBlockCreator        c1;
    static fr_any_v3::LnQkvgCreator          c2;
    static fr_any_v3::IetPostFFNCreator      c3;
    static fr_any_v3::StandaloneFFNCreator   c4;
    static fr_any_v3::RegionalATDCreator     c5;
    static fr_any_v3::Haar32Creator          c6;
    static fr_any_v3::PlusFuse27Creator      c7;
    static fr_any_v3::OriginShiftCreator     c8;
    static fr_any_v3::PaNchwToNhwcCreator    c9;
    static fr_any_v3::EcaAddCreator          c10;
    static fr_any_v3::LayerNormCreator       c11;
    static fr_any_v3::SixDenseAddCreator     c12;
    static fr_any_v3::IetAttentionCreator    c13;
    static fr_any_v3::LumaGuardCreator       c14;
    static fr_any_v3::Conv3x3ResCreator      c15;
    static fr_any_v3::MultiTapReadoutCreator c16;
    static IPluginCreatorInterface* const list[] = {
        &c1, &c2, &c3, &c4, &c5, &c6, &c7, &c8, &c9, &c10, &c11, &c12, &c13, &c14, &c15, &c16
    };
    nbCreators = 16;
    return list;
}

extern "C" FR_ANY_EXPORT void setLoggerFinder(ILoggerFinder*) {}
