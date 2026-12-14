#include "rd_plugin_common.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <cstring>
#include <new>

// Fused FP32 bicubic x2 skip + NHWC16 FP16 residual epilogue -> FP32 NCHW output.
// Supports arbitrary (H, W) (including non-multiples of 16 via bounds guards after barriers).
__device__ __forceinline__ float2 rd_output_round(float x, float y) {
    return make_float2(x, y);
}

extern "C" __global__ __launch_bounds__(256, 4) void c16_bicubic_cast_output(
    float const* __restrict__ x_lr,
    __half const* __restrict__ res1_nhwc16,
    float* __restrict__ y_hr,
    int H,
    int W) {
    constexpr int TW = 16, TH = 16;
    constexpr float W0 = -9.0f / 256.0f, W1 = 67.0f / 256.0f, W2 = 225.0f / 256.0f, W3 = -27.0f / 256.0f;
    __shared__ float sm_in[20][20];
    __shared__ float sm_h[20][32];
    int const c = blockIdx.z, by = blockIdx.y * TH, bx = blockIdx.x * TW, tid = threadIdx.x;
    float const* xc = x_lr + static_cast<size_t>(c) * H * W;
    for (int i = tid; i < 400; i += 256) {
        int const ly = i / 20, lx = i - ly * 20;
        int gy = by + ly - 2;
        if (gy < 0) gy = 0; else if (gy >= H) gy = H - 1;
        int gx = bx + lx - 2;
        if (gx < 0) gx = 0; else if (gx >= W) gx = W - 1;
        sm_in[ly][lx] = __ldg(xc + static_cast<size_t>(gy) * W + gx);
    }
    __syncthreads();
    for (int i = tid; i < 320; i += 256) {
        int const ly = i >> 4, lx = i & 15;
        float const v0 = sm_in[ly][lx + 0], v1 = sm_in[ly][lx + 1], v2 = sm_in[ly][lx + 2],
                    v3 = sm_in[ly][lx + 3], v4 = sm_in[ly][lx + 4];
        sm_h[ly][lx * 2 + 0] = W0 * v0 + W1 * v1 + W2 * v2 + W3 * v3;
        sm_h[ly][lx * 2 + 1] = W3 * v1 + W2 * v2 + W1 * v3 + W0 * v4;
    }
    __syncthreads();
    int const ty = tid >> 4, tx = tid & 15, gy = by + ty, gx = bx + tx;
    if (gy >= H || gx >= W) return;
    size_t const p_lr = static_cast<size_t>(gy) * W + gx;
    uint2 const q1 = __ldg(reinterpret_cast<uint2 const*>(res1_nhwc16 + p_lr * 16 + c * 4));
    float2 const a1 = __half22float2(*reinterpret_cast<__half2 const*>(&q1.x));
    float2 const b1 = __half22float2(*reinterpret_cast<__half2 const*>(&q1.y));
    float const r00 = a1.x, r01 = a1.y, r10 = b1.x, r11 = b1.y;
    int const hx0 = tx * 2, hx1 = tx * 2 + 1;
    float const e0 = sm_h[ty + 0][hx0], e1 = sm_h[ty + 1][hx0], e2 = sm_h[ty + 2][hx0], e3 = sm_h[ty + 3][hx0], e4 = sm_h[ty + 4][hx0];
    float const o0 = sm_h[ty + 0][hx1], o1 = sm_h[ty + 1][hx1], o2 = sm_h[ty + 2][hx1], o3 = sm_h[ty + 3][hx1], o4 = sm_h[ty + 4][hx1];
    size_t const WHR = static_cast<size_t>(W) << 1;
    float* yc = y_hr + static_cast<size_t>(c) * (static_cast<size_t>(H) << 1) * WHR;
    *reinterpret_cast<float2*>(yc + (static_cast<size_t>(gy) * 2 + 0) * WHR + static_cast<size_t>(gx) * 2) =
        rd_output_round((W0 * e0 + W1 * e1 + W2 * e2 + W3 * e3) + r00, (W0 * o0 + W1 * o1 + W2 * o2 + W3 * o3) + r01);
    *reinterpret_cast<float2*>(yc + (static_cast<size_t>(gy) * 2 + 1) * WHR + static_cast<size_t>(gx) * 2) =
        rd_output_round((W3 * e1 + W2 * e2 + W1 * e3 + W0 * e4) + r10, (W3 * o1 + W2 * o2 + W1 * o3 + W0 * o4) + r11);
}

namespace c16_tc_plugin {
using namespace nvinfer1;

class C16BicubicCastOutputPlugin final : public IPluginV3,
                                         public IPluginV3OneCore,
                                         public IPluginV3OneBuild,
                                         public IPluginV3OneRuntime {
    int32_t hwc8_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1}; }

public:
    explicit C16BicubicCastOutputPlugin(int32_t hwc8 = 0) : hwc8_(hwc8) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) C16BicubicCastOutputPlugin(hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "C16BicubicCastOutput_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 1 || ni != 2) return 1;
        out[0] = DataType::kFLOAT;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 2 || no != 1 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0].nbDims = 4;
        out[0].d[0] = in[0].d[0];
        out[0].d[1] = in[0].d[1];
        out[0].d[2] = b.operation(DimensionOperation::kPROD, *in[0].d[2], *b.constant(2));
        out[0].d[3] = b.operation(DimensionOperation::kPROD, *in[0].d[3], *b.constant(2));
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 2 || no != 1 || p < 0 || p > 2) return false;
        if (p == 1) return io[p].desc.format == (hwc8_ ? TensorFormat::kHWC8 : TensorFormat::kLINEAR) && io[p].desc.type == DataType::kHALF;
        return io[p].desc.format == TensorFormat::kLINEAR && io[p].desc.type == DataType::kFLOAT;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        if (!in || ni != 2 || no != 1) return 1;
        if (in[0].desc.dims.nbDims != 4 || in[1].desc.dims.nbDims != 4) return 1;
        if (in[0].desc.dims.d[0] != 1 || in[0].desc.dims.d[1] != 3 || in[1].desc.dims.d[hwc8_ ? 1 : 3] != 16) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[2]), W = static_cast<int>(inDesc[0].dims.d[3]);
        c16_bicubic_cast_output<<<dim3((W + 15) / 16, (H + 15) / 16, 3), 256, 0, stream>>>(
            static_cast<float const*>(in[0]), static_cast<__half const*>(in[1]), static_cast<float*>(out[0]), H, W);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class C16BicubicCastOutputCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};

public:
    C16BicubicCastOutputCreator() { f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "C16BicubicCastOutput_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i)
            if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) C16BicubicCastOutputPlugin(h);
    }
};
static C16BicubicCastOutputCreator g_tc_creator;

nvinfer1::IPluginCreatorInterface* get_creator() noexcept { return &g_tc_creator; }
}  // namespace c16_tc_plugin

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    static nvinfer1::IPluginCreatorInterface* const cs[] = {c16_tc_plugin::get_creator()};
    nb = 1;
    return cs;
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
