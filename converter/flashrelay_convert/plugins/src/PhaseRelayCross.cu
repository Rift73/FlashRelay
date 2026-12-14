#include "rd_plugin_common.h"
// Cycle-5 PhaseRelay SM120 CUDA TRT IPluginV3 Suite:
//   1. PhaseRelayStemPack01_TRT : feat(1,3,H,W) NCHW + raw_full(1,H,W,16) NHWC -> full(1,H,W,16) NHWC, pack01(2,H2,W2,76) NHWC
//   2. PhaseRelayPhaseGateCat_TRT : ab(1,H,W,96) + t_act(1,H,W,32) + ln_w/b + dw_w/b -> out(1,H,W,80) NHWC
//   3. PhaseRelayChartIn_TRT    : DY(1,H2,W2,128) + F(1,H,W,16) + E(32,16) -> Z0(1,H2,W2,128) [, Z1(1,H2,W2,128) if dual=1]
//   4. InterlaceTailIn_TRT      : body_up [+ side_up] + full -> cat01(1 or 2,H,W,48) NHWC
//   5. InterlaceTailOut_TRT     : raw_t01 + full + sp0 [+ sp1] -> t_act(1,H,W,32), in_conv_in(1,H,W,64) NHWC
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace pr_cross {
using namespace nvinfer1;

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
__device__ __forceinline__ float fast_sig(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// 1. PhaseRelayStemPack01: single pass GELU(raw_full) + pack (0,0) + pack (1,1) -> full + pack01[2,H2,W2,76]
__global__ void stem_pack01_kernel(
    __half const* __restrict__ feat,     // [1, 3, H, W] NCHW
    __half const* __restrict__ raw_full, // [1, H, W, 16] NHWC
    __half* __restrict__ full_out,       // [1, H, W, 16] NHWC
    __half* __restrict__ pack0,          // [1, H2, W2, 76] NHWC
    __half* __restrict__ pack1,          // [1, H2, W2, 76] NHWC
    int H, int W) {
    int const H2 = H >> 1, W2 = W >> 1;
    int const total = H2 * W2 * 76;
    int const idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int const pix = idx / 76;
    int const c = idx - pix * 76;
    int const iy = pix / W2;
    int const ix = pix - iy * W2;
    int const sc = c >> 2;
    int const u = (c >> 1) & 1;
    int const v = c & 1;

    // Origin (0,0)
    int const y0 = (iy << 1) + u;
    int const x0 = (ix << 1) + v;
    __half v0;
    if (sc < 3) {
        v0 = __ldg(feat + (sc * H + y0) * W + x0);
    } else {
        int const foff = (y0 * W + x0) * 16 + (sc - 3);
        v0 = __float2half_rn(exact_gelu(__half2float(__ldg(raw_full + foff))));
        full_out[foff] = v0; // exact 1-to-1 bijection over H*W*16!
    }
    pack0[idx] = v0;

    // Origin (1,1) with 1-px bottom/right reflect
    int y1 = (iy << 1) + 1 + u;
    int x1 = (ix << 1) + 1 + v;
    if (y1 >= H) y1 = H - 2;
    if (x1 >= W) x1 = W - 2;
    __half v1;
    if (sc < 3) {
        v1 = __ldg(feat + (sc * H + y1) * W + x1);
    } else {
        v1 = __float2half_rn(exact_gelu(__half2float(__ldg(raw_full + (y1 * W + x1) * 16 + (sc - 3)))));
    }
    pack1[idx] = v1;
}

// 2. PhaseRelayPhaseGateCat: exact ZenithPhaseGate + t_act(32) concat -> out(1,H,W,80) NHWC!
__global__ __launch_bounds__(256, 4)
void phase_gate_cat80_kernel(
    __half const* __restrict__ ab,
    __half const* __restrict__ t_act,
    float const* __restrict__ ln_w,
    float const* __restrict__ ln_b,
    float const* __restrict__ dw_w,
    float const* __restrict__ dw_b,
    __half* __restrict__ out,
    int height, int width) {
    constexpr int TILE_H = 8, TILE_W = 8, HALO_W = 10, HALO_N = 100, NUM_WARPS = 8;
    __shared__ __half2 smem[HALO_N][24];
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const y0 = blockIdx.y * TILE_H, x0 = blockIdx.x * TILE_W;
    bool const active = (lane < 24);
    float2 const lw = active ? reinterpret_cast<float2 const*>(ln_w)[lane] : make_float2(0.f, 0.f);
    float2 const lb = active ? reinterpret_cast<float2 const*>(ln_b)[lane] : make_float2(0.f, 0.f);

    for (int idx = warp; idx < HALO_N; idx += NUM_WARPS) {
        int const hy = idx / HALO_W, hx = idx - hy * HALO_W;
        int const yy = y0 + hy - 1, xx = x0 + hx - 1;
        if (yy >= 0 && yy < height && xx >= 0 && xx < width) {
            float2 u = active ? __half22float2(reinterpret_cast<__half2 const*>(ab + ((yy * width + xx) * 96 + 48))[lane]) : make_float2(0.f, 0.f);
            float s = u.x + u.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            float const mean = s * (1.0f / 48.0f);
            float const d0 = active ? (u.x - mean) : 0.f;
            float const d1 = active ? (u.y - mean) : 0.f;
            float sq = d0 * d0 + d1 * d1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            float const inv = rsqrtf(sq * (1.0f / 48.0f) + 1e-5f);
            if (active) smem[idx][lane] = __floats2half2_rn(fmaf(d0 * inv, lw.x, lb.x), fmaf(d1 * inv, lw.y, lb.y));
        } else if (active) {
            smem[idx][lane] = __floats2half2_rn(0.f, 0.f);
        }
    }
    __syncthreads();
    if (!active) return;

    float2 const fb = reinterpret_cast<float2 const*>(dw_b)[lane];
    float2 fw[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) fw[k] = reinterpret_cast<float2 const*>(dw_w + k * 48)[lane];

    for (int pidx = warp; pidx < 32; pidx += NUM_WARPS) {
        int const oy = pidx >> 2, ox = (pidx & 3) << 1;
        int const gy = y0 + oy, gx = x0 + ox;
        if (gy >= height || gx >= width) continue;
        float2 sum0 = fb, sum1 = fb;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            int const srow = (oy + ky) * HALO_W + ox;
            float2 p[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) p[j] = __half22float2(smem[srow + j][lane]);
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                float2 const f = fw[ky * 3 + kx];
                sum0.x = fmaf(p[kx].x, f.x, sum0.x);   sum0.y = fmaf(p[kx].y, f.y, sum0.y);
                sum1.x = fmaf(p[kx+1].x, f.x, sum1.x); sum1.y = fmaf(p[kx+1].y, f.y, sum1.y);
            }
        }
        {
            int const p = gy * width + gx;
            if (lane < 16) reinterpret_cast<__half2*>(out + p * 80)[lane] = reinterpret_cast<__half2 const*>(t_act + p * 32)[lane];
            float2 const au = __half22float2(reinterpret_cast<__half2 const*>(ab + p * 96)[lane]);
            reinterpret_cast<__half2*>(out + p * 80 + 32)[lane] = __floats2half2_rn(
                exact_gelu(au.x) * fast_sig(sum0.x), exact_gelu(au.y) * fast_sig(sum0.y));
        }
        if (gx + 1 < width) {
            int const p = gy * width + gx + 1;
            if (lane < 16) reinterpret_cast<__half2*>(out + p * 80)[lane] = reinterpret_cast<__half2 const*>(t_act + p * 32)[lane];
            float2 const au = __half22float2(reinterpret_cast<__half2 const*>(ab + p * 96)[lane]);
            reinterpret_cast<__half2*>(out + p * 80 + 32)[lane] = __floats2half2_rn(
                exact_gelu(au.x) * fast_sig(sum1.x), exact_gelu(au.y) * fast_sig(sum1.y));
        }
    }
}

// 3. PhaseRelayChartIn (2x4 = 8 tokens/block -> 8x fewer E loads & barriers, 1.6x fewer F loads!)
__global__ void chart_in_kernel(
    __half const* __restrict__ DY,
    __half const* __restrict__ F,
    __half const* __restrict__ E,
    __half* __restrict__ Z0,
    __half* __restrict__ Z1,
    int H2, int W2, int dual) {
    // 2x4 tokens = 4x8 LR pixels (+1 halo when dual -> 5x9 = 45 LR pixels!)
    __shared__ float smE[32][16];
    __shared__ float smF[5][9][16];
    int const ch = threadIdx.x;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int const ei = ch + t * 128;
        smE[ei >> 4][ei & 15] = __half2float(E[ei]);
    }
    int const ty0 = blockIdx.y * 2;
    int const tx0 = blockIdx.x * 4;
    int const H = H2 << 1, W = W2 << 1;
    int const fh = dual ? 5 : 4, fw = dual ? 9 : 8;
    int const total_f = fh * fw * 16;
    for (int i = ch; i < total_f; i += 128) {
        int const p = i >> 4, fc = i & 15;
        int const dy = p / fw, dx = p - dy * fw;
        int yy = (ty0 << 1) + dy;
        int xx = (tx0 << 1) + dx;
        if (yy >= H) yy = H - 2;
        if (xx >= W) xx = W - 2;
        smF[dy][dx][fc] = __half2float(__ldg(F + (yy * W + xx) * 16 + fc));
    }
    __syncthreads();

    int const k = ch >> 2, u = (ch >> 1) & 1, v = ch & 1;
    // Load thread's 16 weights of E[k] into registers ONCE across all 8 tokens!
    float rE[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) rE[m] = smE[k][m];

    #pragma unroll
    for (int by = 0; by < 2; ++by) {
        int const iy = ty0 + by;
        if (iy >= H2) continue;
        #pragma unroll
        for (int bx = 0; bx < 4; ++bx) {
            int const ix = tx0 + bx;
            if (ix >= W2) continue;
            int const pix = iy * W2 + ix;
            int const fy0 = (by << 1) + u, fx0 = (bx << 1) + v;
            float acc0 = 0.f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) acc0 = fmaf(smF[fy0][fx0][m], rE[m], acc0);
            float const ef0 = __half2float(__float2half_rn(acc0));
            float const dy0 = __half2float(__ldg(DY + pix * 128 + ch));
            Z0[pix * 128 + ch] = __float2half_rn(dy0 + ef0);
            if (dual) {
                float acc1 = 0.f;
                #pragma unroll
                for (int m = 0; m < 16; ++m) acc1 = fmaf(smF[fy0 + 1][fx0 + 1][m], rE[m], acc1);
                float const ef1 = __half2float(__float2half_rn(acc1));
                int const sy = iy + ((u == 1 && iy + 1 < H2) ? 1 : 0);
                int const sx = ix + ((v == 1 && ix + 1 < W2) ? 1 : 0);
                int const sch = (k << 2) + ((1 - u) << 1) + (1 - v);
                float const dy1 = __half2float(__ldg(DY + (sy * W2 + sx) * 128 + sch));
                Z1[pix * 128 + ch] = __float2half_rn(dy1 + ef1);
            }
        }
    }
}

// 4 & 5. Proven Cycle-4 InterlaceTailIn & InterlaceTailOut
__global__ void tail_in_nhwc_kernel(
    __half const* __restrict__ body_up, __half const* __restrict__ side_up, __half const* __restrict__ full,
    __half* __restrict__ out, int H, int W, int dual) {
    int const p_local = threadIdx.x / 48, c = threadIdx.x - p_local * 48;
    int const pix = blockIdx.x * 4 + p_local, hw = H * W;
    if (pix >= hw) return;
    int const y = pix / W, x = pix - y * W, W2 = W >> 1;
    __half v0, v1;
    if (c < 32) {
        v0 = __ldg(body_up + ((y >> 1) * W2 + (x >> 1)) * 128 + (c << 2) + ((y & 1) << 1) + (x & 1));
        if (dual) {
            v1 = (y == 0 || x == 0) ? v0 : __ldg(side_up + (((y - 1) >> 1) * W2 + ((x - 1) >> 1)) * 128 + (c << 2) + (((y - 1) & 1) << 1) + ((x - 1) & 1));
        }
    } else {
        v0 = v1 = __ldg(full + pix * 16 + (c - 32));
    }
    out[pix * 48 + c] = v0;
    if (dual) out[(hw + pix) * 48 + c] = v1;
}

__global__ void tail_out_nhwc_kernel(
    __half const* __restrict__ raw_t, __half const* __restrict__ full, __half const* __restrict__ sp0, __half const* __restrict__ sp1,
    __half* __restrict__ t_act, __half* __restrict__ in_conv_in, int H, int W, int dual) {
    int const p_local = threadIdx.x >> 6, c = threadIdx.x & 63;
    int const pix = blockIdx.x * 4 + p_local, hw = H * W;
    if (pix >= hw) return;
    __half val;
    if (c < 32) {
        float const g0 = exact_gelu(__half2float(__ldg(raw_t + pix * 32 + c)));
        val = dual ? __float2half_rn(0.5f * (g0 + exact_gelu(__half2float(__ldg(raw_t + (hw + pix) * 32 + c))))) : __float2half_rn(g0);
        t_act[pix * 32 + c] = val;
    } else if (c < 48) {
        val = __ldg(full + pix * 16 + (c - 32));
    } else {
        int const k = c - 48, y = pix / W, x = pix - y * W, W2 = W >> 1;
        __half const p0 = __ldg(sp0 + ((y >> 1) * W2 + (x >> 1)) * 64 + (k << 2) + ((y & 1) << 1) + (x & 1));
        if (!dual || y == 0 || x == 0) val = p0;
        else {
            __half const p1 = __ldg(sp1 + (((y - 1) >> 1) * W2 + ((x - 1) >> 1)) * 64 + (k << 2) + (((y - 1) & 1) << 1) + ((x - 1) & 1));
            val = __float2half_rn(0.5f * (__half2float(p0) + __half2float(p1)));
        }
    }
    in_conv_in[pix * 64 + c] = val;
}

// ----------------- IPluginV3 Wrappers -----------------
#define CAP_IFACE \
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override { \
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this); \
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this); \
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this); \
        return nullptr; }

class StemPack01Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) StemPack01Plugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "PhaseRelayStemPack01_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 3; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 3 || ni != 2) return 1; out[0] = out[1] = out[2] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 2 || no != 3 || ns != 0) return 1;
        out[0] = in[1];
        out[1].nbDims = 4; out[1].d[0] = in[0].d[0];
        out[1].d[1] = b.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[2], *b.constant(2));
        out[1].d[2] = b.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[3], *b.constant(2));
        out[1].d[3] = b.constant(76);
        out[2] = out[1]; return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        return io && ni == 2 && no == 3 && p >= 0 && p < 5 && io[p].desc.format == TensorFormat::kLINEAR && io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 2 && no == 3 && in[0].desc.dims.d[1] == 3 && in[1].desc.dims.d[3] == 16) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int H = in[0].dims.d[2], W = in[0].dims.d[3], total = (H >> 1) * (W >> 1) * 76;
        stem_pack01_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
            static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), static_cast<__half*>(outputs[2]), H, W);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class PhaseGateCatPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0, nullptr};
public:
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) PhaseGateCatPlugin(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "PhaseRelayPhaseGateCat_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 6) return 1; out[0] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 6 || no != 1 || ns != 0) return 1;
        out[0] = in[0]; out[0].d[3] = b.constant(80); return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 6 || no != 1 || p < 0 || p >= 7 || io[p].desc.format != TensorFormat::kLINEAR) return false;
        return (p == 0 || p == 1 || p == 6) ? (io[p].desc.type == DataType::kHALF) : (io[p].desc.type == DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 6 && no == 1 && in[0].desc.dims.d[3] == 96 && in[1].desc.dims.d[3] == 32) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int H = in[0].dims.d[1], W = in[0].dims.d[2];
        dim3 grid((W + 7) / 8, (H + 7) / 8);
        phase_gate_cat80_kernel<<<grid, 256, 0, stream>>>(
            static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
            static_cast<float const*>(inputs[2]), static_cast<float const*>(inputs[3]),
            static_cast<float const*>(inputs[4]), static_cast<float const*>(inputs[5]),
            static_cast<__half*>(outputs[0]), H, W);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class ChartInPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int dual_, hwc8_; PluginField f_[2]; PluginFieldCollection fc_;
    void init_fields() {
        f_[0] = {"dual", &dual_, PluginFieldType::kINT32, 1};
        f_[1] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
        fc_ = {2, f_};
    }
public:
    explicit ChartInPlugin(int dual = 1, int hwc8 = 0) : dual_(dual), hwc8_(hwc8) { init_fields(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) ChartInPlugin(dual_, hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "PhaseRelayChartIn_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return dual_ ? 2 : 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || ni != 3 || no != (dual_ ? 2 : 1)) return 1;
        out[0] = DataType::kHALF; if (dual_) out[1] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 3 || no != (dual_ ? 2 : 1) || ns != 0) return 1;
        out[0] = in[0]; if (dual_) out[1] = in[0]; return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        int eo = dual_ ? 2 : 1;
        if (!io || ni != 3 || no != eo || p < 0 || p >= 3 + eo) return false;
        bool const is_act = (p != 2);
        if (is_act ? !rd_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        return io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        int const cd = hwc8_ ? 1 : 3;
        return (ni == 3 && no == (dual_ ? 2 : 1) && in[0].desc.dims.d[cd] == 128 && in[1].desc.dims.d[cd] == 16) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int H2 = in[0].dims.d[hwc8_ ? 2 : 1], W2 = in[0].dims.d[hwc8_ ? 3 : 2];
        dim3 cgrid((W2 + 3) / 4, (H2 + 1) / 2);
        chart_in_kernel<<<cgrid, 128, 0, stream>>>(
            static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]), static_cast<__half const*>(inputs[2]),
            static_cast<__half*>(outputs[0]), dual_ ? static_cast<__half*>(outputs[1]) : nullptr, H2, W2, dual_);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class TailInPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int dual_; PluginField f_[1]; PluginFieldCollection fc_;
    void init_fields() { f_[0] = {"dual", &dual_, PluginFieldType::kINT32, 1}; fc_ = {1, f_}; }
public:
    explicit TailInPlugin(int dual = 1) : dual_(dual) { init_fields(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) TailInPlugin(dual_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "InterlaceTailIn_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != (dual_ ? 3 : 2)) return 1; out[0] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        int fi = dual_ ? 2 : 1;
        if (!in || !out || ni != (dual_ ? 3 : 2) || no != 1 || ns != 0) return 1;
        out[0] = in[fi]; out[0].d[0] = b.constant(dual_ ? 2 : 1); out[0].d[3] = b.constant(48); return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        int en = dual_ ? 3 : 2;
        return io && ni == en && no == 1 && p >= 0 && p < en + 1 && io[p].desc.format == TensorFormat::kLINEAR && io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        int fi = dual_ ? 2 : 1;
        return (ni == (dual_ ? 3 : 2) && no == 1 && in[0].desc.dims.d[3] == 128 && in[fi].desc.dims.d[3] == 16) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int fi = dual_ ? 2 : 1, H = in[fi].dims.d[1], W = in[fi].dims.d[2];
        tail_in_nhwc_kernel<<<(H * W + 3) / 4, 192, 0, stream>>>(
            static_cast<__half const*>(inputs[0]), dual_ ? static_cast<__half const*>(inputs[1]) : nullptr,
            static_cast<__half const*>(inputs[fi]), static_cast<__half*>(outputs[0]), H, W, dual_);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class TailOutPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int dual_; PluginField f_[1]; PluginFieldCollection fc_;
    void init_fields() { f_[0] = {"dual", &dual_, PluginFieldType::kINT32, 1}; fc_ = {1, f_}; }
public:
    explicit TailOutPlugin(int dual = 1) : dual_(dual) { init_fields(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) TailOutPlugin(dual_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "InterlaceTailOut_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 2 || ni != (dual_ ? 4 : 3)) return 1; out[0] = out[1] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != (dual_ ? 4 : 3) || no != 2 || ns != 0) return 1;
        out[0] = in[1]; out[0].d[3] = b.constant(32); out[1] = in[1]; out[1].d[3] = b.constant(64); return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        int en = dual_ ? 4 : 3;
        return io && ni == en && no == 2 && p >= 0 && p < en + 2 && io[p].desc.format == TensorFormat::kLINEAR && io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == (dual_ ? 4 : 3) && no == 2 && in[0].desc.dims.d[3] == 32 && in[1].desc.dims.d[3] == 16 && in[2].desc.dims.d[3] == 64) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int H = in[1].dims.d[1], W = in[1].dims.d[2];
        tail_out_nhwc_kernel<<<(H * W + 3) / 4, 256, 0, stream>>>(
            static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
            static_cast<__half const*>(inputs[2]), dual_ ? static_cast<__half const*>(inputs[3]) : nullptr,
            static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), H, W, dual_);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

template<typename T>
class SimpleCreator final : public IPluginCreatorV3One {
    char const* name_; PluginFieldCollection fc_{0, nullptr};
public:
    explicit SimpleCreator(char const* name) : name_(name) {}
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override { return new (std::nothrow) T(); }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return name_; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
template<typename T>
class DualCreator final : public IPluginCreatorV3One {
    char const* name_; PluginField f_[1]; PluginFieldCollection fc_;
public:
    explicit DualCreator(char const* name) : name_(name) { f_[0] = {"dual", nullptr, PluginFieldType::kINT32, 1}; fc_ = {1, f_}; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int d = 1;
        if (fc) for (int i = 0; i < fc->nbFields; ++i)
            if (fc->fields[i].data && fc->fields[i].length == 1 && !std::strcmp(fc->fields[i].name, "dual"))
                d = *static_cast<int const*>(fc->fields[i].data);
        return new (std::nothrow) T(d);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return name_; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
} // namespace pr_cross

nvinfer1::IPluginCreatorInterface* const* rd_get_creators_prcross(int32_t& count) noexcept {
    static pr_cross::SimpleCreator<pr_cross::StemPack01Plugin>   c1("PhaseRelayStemPack01_TRT");
    static pr_cross::SimpleCreator<pr_cross::PhaseGateCatPlugin> c2("PhaseRelayPhaseGateCat_TRT");
    class ChartInCreator final : public nvinfer1::IPluginCreatorV3One {
        nvinfer1::PluginField f_[2]; nvinfer1::PluginFieldCollection fc_;
    public:
        ChartInCreator() {
            f_[0] = {"dual", nullptr, nvinfer1::PluginFieldType::kINT32, 1};
            f_[1] = {"hwc8", nullptr, nvinfer1::PluginFieldType::kINT32, 1};
            fc_ = {2, f_};
        }
        nvinfer1::IPluginV3* createPlugin(char const*, nvinfer1::PluginFieldCollection const* fc, nvinfer1::TensorRTPhase) noexcept override {
            int d = 1, h = 0;
            if (fc) for (int i = 0; i < fc->nbFields; ++i) {
                if (!fc->fields[i].data || fc->fields[i].length != 1) continue;
                if (!std::strcmp(fc->fields[i].name, "dual")) d = *static_cast<int const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int const*>(fc->fields[i].data);
            }
            return new (std::nothrow) pr_cross::ChartInPlugin(d, h);
        }
        nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
        char const* getPluginName() const noexcept override { return "PhaseRelayChartIn_TRT"; }
        char const* getPluginVersion() const noexcept override { return "1"; }
        char const* getPluginNamespace() const noexcept override { return ""; }
    };
    static ChartInCreator c3;
    static pr_cross::DualCreator<pr_cross::TailInPlugin>         c4("InterlaceTailIn_TRT");
    static pr_cross::DualCreator<pr_cross::TailOutPlugin>        c5("InterlaceTailOut_TRT");
    static nvinfer1::IPluginCreatorInterface* const list[] = {&c1, &c2, &c3, &c4, &c5};
    count = 5;
    return list;
}

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return rd_get_creators_prcross(nb);
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
