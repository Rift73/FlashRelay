#include "fr_plugin_common.h"
// Multi-Arch (SM75..SM120) Pure-CUDA Feature-Chart Bridge Plugin (FR_ChartBridge)
//   DY(1,H/2,W/2,128) + F(1,H,W,16) + E(32,16) -> Z0(1,H/2,W/2,128) [, Z1 if dual=1]
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace fr_chart_bridge {
using namespace nvinfer1;

// Feature-chart bridge kernel (2x4 = 8 tokens/block -> 8x fewer E loads & barriers, 1.6x fewer F loads)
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


// ----------------- IPluginV3 Wrappers -----------------
#define CAP_IFACE \
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override { \
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this); \
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this); \
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this); \
        return nullptr; }


class ChartBridgePlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int dual_, hwc8_; PluginField f_[2]; PluginFieldCollection fc_;
    void init_fields() {
        f_[0] = {"dual", &dual_, PluginFieldType::kINT32, 1};
        f_[1] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
        fc_ = {2, f_};
    }
public:
    explicit ChartBridgePlugin(int dual = 1, int hwc8 = 0) : dual_(dual), hwc8_(hwc8) { init_fields(); }
    CAP_IFACE
    IPluginV3* clone() noexcept override { return new (std::nothrow) ChartBridgePlugin(dual_, hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_ChartBridge"; }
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
        if (is_act ? !fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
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


} // namespace fr_chart_bridge

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_chart_bridge(int32_t& count) noexcept {
    class ChartBridgeCreator final : public nvinfer1::IPluginCreatorV3One {
        nvinfer1::PluginField f_[2]; nvinfer1::PluginFieldCollection fc_;
    public:
        ChartBridgeCreator() {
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
            return new (std::nothrow) fr_chart_bridge::ChartBridgePlugin(d, h);
        }
        nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
        char const* getPluginName() const noexcept override { return "FR_ChartBridge"; }
        char const* getPluginVersion() const noexcept override { return "1"; }
        char const* getPluginNamespace() const noexcept override { return ""; }
    };
    static ChartBridgeCreator c1;
    static nvinfer1::IPluginCreatorInterface* const list[] = {&c1};
    count = 1;
    return list;
}

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return fr_get_creators_chart_bridge(nb);
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
