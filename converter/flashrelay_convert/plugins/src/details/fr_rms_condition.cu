#include "fr_plugin_common.h"
// FlashRelay v2 Bounded RMS Conditioning Plugin (SM75..SM120 Zero-Spill)
//   Math: R(x) = x * rsqrt(1 + mean_c(x^2)) in FP32 along channel dim C=128
//   Supports FP16 (16 threads/token, uint4 128-bit coalesced) and FP32 fallback.
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <new>

namespace fr_rms_condition {
using namespace nvinfer1;

__device__ __forceinline__ __half2 h2bits(unsigned v) {
    return __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(v)),
        __ushort_as_half(static_cast<unsigned short>(v >> 16)));
}

__device__ __forceinline__ uint4 ld_u4_cs(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<uint4 const*>(ptr));
#endif
}

__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__global__ __launch_bounds__(256, 4)
void rms_condition_fp16_kernel(__half const* __restrict__ X, __half* __restrict__ Y, int M) {
    int const tid = threadIdx.x;
    int const r = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
    if (r >= M) return;
    int const lane16 = tid & 15;
    uint4 const q = ld_u4_cs(reinterpret_cast<uint4 const*>(X + static_cast<size_t>(r) * 128) + lane16);
    float2 const v0 = __half22float2(h2bits(q.x));
    float2 const v1 = __half22float2(h2bits(q.y));
    float2 const v2 = __half22float2(h2bits(q.z));
    float2 const v3 = __half22float2(h2bits(q.w));
    float sq = fmaf(v0.x, v0.x, v0.y * v0.y) + fmaf(v1.x, v1.x, v1.y * v1.y)
             + fmaf(v2.x, v2.x, v2.y * v2.y) + fmaf(v3.x, v3.x, v3.y * v3.y);
    unsigned const hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(hw_mask, sq, off, 16);
    float const inv = rsqrtf(1.0f + sq * (1.0f / 128.0f));
    __half2 const h0 = __floats2half2_rn(v0.x * inv, v0.y * inv);
    __half2 const h1 = __floats2half2_rn(v1.x * inv, v1.y * inv);
    __half2 const h2 = __floats2half2_rn(v2.x * inv, v2.y * inv);
    __half2 const h3 = __floats2half2_rn(v3.x * inv, v3.y * inv);
    uint4 const out = make_uint4(
        *reinterpret_cast<unsigned const*>(&h0),
        *reinterpret_cast<unsigned const*>(&h1),
        *reinterpret_cast<unsigned const*>(&h2),
        *reinterpret_cast<unsigned const*>(&h3));
    st_u4_cs(reinterpret_cast<uint4*>(Y + static_cast<size_t>(r) * 128) + lane16, out);
}

__global__ __launch_bounds__(256, 4)
void rms_condition_fp32_kernel(float const* __restrict__ X, float* __restrict__ Y, int M) {
    int const tid = threadIdx.x;
    int const r = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
    if (r >= M) return;
    int const lane16 = tid & 15;
    float4 const* xp = reinterpret_cast<float4 const*>(X + static_cast<size_t>(r) * 128);
    float4 const a = __ldg(xp + lane16 * 2 + 0);
    float4 const b = __ldg(xp + lane16 * 2 + 1);
    float sq = (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w)
             + (b.x * b.x + b.y * b.y) + (b.z * b.z + b.w * b.w);
    unsigned const hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(hw_mask, sq, off, 16);
    float const inv = rsqrtf(1.0f + sq * (1.0f / 128.0f));
    float4* yp = reinterpret_cast<float4*>(Y + static_cast<size_t>(r) * 128);
    yp[lane16 * 2 + 0] = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
    yp[lane16 * 2 + 1] = make_float4(b.x * inv, b.y * inv, b.z * inv, b.w * inv);
}

class RMSConditionPlugin final : public IPluginV3,
                               public IPluginV3OneCore,
                               public IPluginV3OneBuild,
                               public IPluginV3OneRuntime {
    int32_t hwc8_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1}; }

public:
    explicit RMSConditionPlugin(int32_t h = 0) : hwc8_(h) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) RMSConditionPlugin(hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_RMSCondition"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != 1) return 1;
        out[0] = in[0];
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 1 || no != 1 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 1 || no != 1 || p < 0 || p > 1) return false;
        if (io[p].desc.type != DataType::kHALF && io[p].desc.type != DataType::kFLOAT) return false;
        if (p == 1 && io[1].desc.type != io[0].desc.type) return false;
        if (io[p].desc.type == DataType::kFLOAT) {
            return (hwc8_ == 0) && (io[p].desc.format == TensorFormat::kLINEAR);
        }
        return fr_match_nhwc_fmt(p, io, 0, hwc8_ != 0);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        int const cd = hwc8_ ? 1 : 3;
        return (in && ni == 1 && no == 1 && in[0].desc.dims.nbDims == 4 && in[0].desc.dims.d[cd] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* inputs,
                    void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int const hd = hwc8_ ? 2 : 1, wd = hwc8_ ? 3 : 2;
        int const M = static_cast<int>(inDesc[0].dims.d[0] * inDesc[0].dims.d[hd] * inDesc[0].dims.d[wd]);
        int const grid = (M + 15) / 16;
        if (inDesc[0].type == DataType::kHALF) {
            rms_condition_fp16_kernel<<<grid, 256, 0, stream>>>(
                static_cast<__half const*>(inputs[0]), static_cast<__half*>(outputs[0]), M);
        } else if (inDesc[0].type == DataType::kFLOAT) {
            rms_condition_fp32_kernel<<<grid, 256, 0, stream>>>(
                static_cast<float const*>(inputs[0]), static_cast<float*>(outputs[0]), M);
        } else {
            return 1;
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class RMSConditionCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};

public:
    RMSConditionCreator() { f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_RMSCondition"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0;
        if (fc) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
            }
        }
        return new (std::nothrow) RMSConditionPlugin(h);
    }
};

static RMSConditionCreator g_creator;

int launch_rms_cond_fp16(__half const* X, __half* Y, int M, cudaStream_t stream) noexcept {
    int const grid = (M + 15) / 16;
    rms_condition_fp16_kernel<<<grid, 256, 0, stream>>>(X, Y, M);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
}  // namespace fr_rms_condition

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_rms_condition(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const cs[] = {&fr_rms_condition::g_creator};
    nb = 1;
    return cs;
}

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return fr_get_creators_rms_condition(nb);
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
