#include "rd_plugin_common.h"
// Cycle-9 Multi-Arch (SM75..SM120) PhaseGateCat16x16 TRT IPluginV3
// Bitwise-identical to PhaseRelayPhaseGateCat_TRT, upgraded to 16x16 tile (16 warps, 31,104 B SMEM, 0 spill).
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <new>

namespace relaydual_pg {
using namespace nvinfer1;

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
__device__ __forceinline__ float fast_sig(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__global__ __launch_bounds__(512, 2)
void phase_gate_cat80_16x16_kernel(
    __half const* __restrict__ ab,
    __half const* __restrict__ t_act,
    float const* __restrict__ ln_w,
    float const* __restrict__ ln_b,
    float const* __restrict__ dw_w,
    float const* __restrict__ dw_b,
    __half* __restrict__ out,
    int height, int width) {
    constexpr int TILE_H = 16, TILE_W = 16, HALO_W = 18, HALO_N = 324, NUM_WARPS = 16;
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

    // 16x16 = 256 pixels = 128 horizontal pairs, 16 warps -> 8 pairs per warp
    for (int pidx = warp; pidx < 128; pidx += NUM_WARPS) {
        int const oy = pidx >> 3, ox = (pidx & 7) << 1;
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

class PhaseGateCat16Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t hwc8_{0}; PluginField f_[1]; PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1}; }
public:
    explicit PhaseGateCat16Plugin(int32_t h = 0) : hwc8_(h) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) PhaseGateCat16Plugin(hwc8_); }
    char const* getPluginName() const noexcept override { return "RelayDualPhaseGateCat_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override { return 0; }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override {
        bool const is_act = (pos == 0 || pos == 1 || pos == 6);
        auto const req = (hwc8_ && is_act) ? TensorFormat::kHWC8 : TensorFormat::kLINEAR;
        if (io[pos].desc.format != req) return false;
        if (is_act) return io[pos].desc.type == DataType::kHALF;
        return io[pos].desc.type == DataType::kFLOAT;
    }
    int32_t getOutputDataTypes(DataType* dt, int32_t, DataType const*, int32_t) const noexcept override { dt[0] = DataType::kHALF; return 0; }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t, IExprBuilder& eb) noexcept override {
        out[0] = in[0]; out[0].d[hwc8_ ? 1 : 3] = eb.constant(80); return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]);
        int const W = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        dim3 grid((W + 15) / 16, (H + 15) / 16, 1);
        phase_gate_cat80_16x16_kernel<<<grid, 512, 0, stream>>>(
            static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
            static_cast<float const*>(in[2]), static_cast<float const*>(in[3]),
            static_cast<float const*>(in[4]), static_cast<float const*>(in[5]),
            static_cast<__half*>(out[0]), H, W);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class Creator final : public IPluginCreatorV3One {
    PluginField f_[1]; PluginFieldCollection fc_{1, f_};
public:
    Creator() { f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1}; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i)
            if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) PhaseGateCat16Plugin(h);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "RelayDualPhaseGateCat_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
} // namespace relaydual_pg

nvinfer1::IPluginCreatorInterface* const* rd_get_creators_phasegate(int32_t& count) noexcept {
    static relaydual_pg::Creator c1;
    static nvinfer1::IPluginCreatorInterface* const list[] = {&c1};
    count = 1;
    return list;
}

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return rd_get_creators_phasegate(nb);
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
