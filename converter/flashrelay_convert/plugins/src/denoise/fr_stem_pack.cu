#include "fr_plugin_common.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

// Dual-origin (0,0) + (1,1) NHWC80 stem pack with exact GELU + 4 zero-padded channels.
// Unified all-resolution kernel supporting any even (H, W) >= 4.
namespace fr_stem_pack_kern {

__global__ __launch_bounds__(256, 2) void stem80_any(
    const __half* __restrict__ rgb,
    const __half* __restrict__ raw,
    __half* __restrict__ full,
    __half* __restrict__ p0,
    __half* __restrict__ p1,
    int H,
    int W) {
    __shared__ __align__(16) __half a[17][17][16];
    int const oy = blockIdx.y * 16, ox = blockIdx.x * 16, tid = threadIdx.x;
    int const Ht = H >> 1, Wt = W >> 1;
    size_t const HW = static_cast<size_t>(H) * W;
    for (int i = tid; i < 17 * 17 * 2; i += 256) {
        int const y = (i >> 1) / 17, x = (i >> 1) % 17, c = (i & 1) * 8;
        int const gy_raw = oy + y, gx_raw = ox + x;
        int gy = gy_raw;
        int gx = gx_raw;
        if (gy == H) gy = (H > 1) ? (H - 2) : 0;
        else if (gy > H) gy = H - 1;
        if (gx == W) gx = (W > 1) ? (W - 2) : 0;
        else if (gx > W) gx = W - 1;
        size_t const loc = (static_cast<size_t>(gy) * W + gx) * 16 + c;
        uint4 u = __ldg(reinterpret_cast<const uint4*>(raw + loc));
        __half* e = reinterpret_cast<__half*>(&u);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float v = __half2float(e[k]);
            e[k] = __float2half_rn(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
        }
        *reinterpret_cast<uint4*>(&a[y][x][c]) = u;
        if (x < 16 && y < 16 && gy_raw < H && gx_raw < W) {
            *reinterpret_cast<uint4*>(full + loc) = u;
        }
    }
    __syncthreads();
    for (int i = tid; i < 64 * 10; i += 256) {
        int const m = i / 10, cv = (i % 10) * 8, py = m / 8, px = m % 8;
        int const out_y = static_cast<int>(blockIdx.y) * 8 + py;
        int const out_x = static_cast<int>(blockIdx.x) * 8 + px;
        if (out_y >= Ht || out_x >= Wt) continue;
        uint4 u0 = {}, u1 = {};
        __half* r0 = reinterpret_cast<__half*>(&u0);
        __half* r1 = reinterpret_cast<__half*>(&u1);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int const c = cv + k;
            if (unsigned(c) < 76u) {
                int const sc = c >> 2, y = py * 2 + ((c >> 1) & 1), x = px * 2 + (c & 1);
                if (sc < 3) {
                    int const gy = oy + y, gx = ox + x;
                    int const gy1 = (gy + 1 == H) ? ((H > 1) ? (H - 2) : 0) : (gy + 1);
                    int const gx1 = (gx + 1 == W) ? ((W > 1) ? (W - 2) : 0) : (gx + 1);
                    r0[k] = __ldg(rgb + static_cast<size_t>(sc) * HW + static_cast<size_t>(gy) * W + gx);
                    r1[k] = __ldg(rgb + static_cast<size_t>(sc) * HW + static_cast<size_t>(gy1) * W + gx1);
                } else {
                    r0[k] = a[y][x][sc - 3];
                    r1[k] = a[y + 1][x + 1][sc - 3];
                }
            }
        }
        size_t const o = (static_cast<size_t>(out_y) * Wt + out_x) * 80 + cv;
        *reinterpret_cast<uint4*>(p0 + o) = u0;
        *reinterpret_cast<uint4*>(p1 + o) = u1;
    }
}

}  // namespace fr_stem_pack_kern

namespace fr_stem_pack {
using namespace nvinfer1;

class StemPackPlugin final : public IPluginV3,
                              public IPluginV3OneCore,
                              public IPluginV3OneBuild,
                              public IPluginV3OneRuntime {
    int32_t hwc8_{0};
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};
    void init_f() noexcept { f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1}; }

public:
    explicit StemPackPlugin(int32_t hwc8 = 0) : hwc8_(hwc8) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) StemPackPlugin(hwc8_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "FR_StemPack"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 3; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 3 || ni != 2) return 1;
        out[0] = out[1] = out[2] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder& b) noexcept override {
        if (!in || !out || ni != 2 || no != 3 || ns != 0 || in[0].nbDims != 4) return 1;
        out[0] = in[1];
        out[1].nbDims = 4;
        out[1].d[0] = in[0].d[0];
        if (hwc8_) {
            out[1].d[1] = b.constant(80);
            out[1].d[2] = b.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[2], *b.constant(2));
            out[1].d[3] = b.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[3], *b.constant(2));
        } else {
            out[1].d[1] = b.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[2], *b.constant(2));
            out[1].d[2] = b.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[3], *b.constant(2));
            out[1].d[3] = b.constant(80);
        }
        out[2] = out[1];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 2 || no != 3 || p < 0 || p >= ni + no) return false;
        if (io[p].desc.type != DataType::kHALF) return false;
        if (p == 0) return io[p].desc.format == TensorFormat::kLINEAR;
        return fr_match_nhwc_fmt(p, io, 1, hwc8_ != 0);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (ni == 2 && no == 3 && in[0].desc.dims.d[1] == 3) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[2]);
        int const W = static_cast<int>(inDesc[0].dims.d[3]);
        if ((H & 1) != 0 || (W & 1) != 0 || H < 2 || W < 2) return 1;
        int const Ht = H >> 1, Wt = W >> 1;
        fr_stem_pack_kern::stem80_any<<<dim3((Wt + 7) / 8, (Ht + 7) / 8, 1), 256, 0, stream>>>(
            static_cast<__half const*>(in[0]), static_cast<__half const*>(in[1]),
            static_cast<__half*>(out[0]), static_cast<__half*>(out[1]), static_cast<__half*>(out[2]), H, W);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class StemPackCreator final : public IPluginCreatorV3One {
    PluginField f_[1];
    PluginFieldCollection fc_{1, f_};

public:
    StemPackCreator() { f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1}; }
    char const* getPluginName() const noexcept override { return "FR_StemPack"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i)
            if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
        return new (std::nothrow) StemPackPlugin(h);
    }
};
static StemPackCreator g_stem80_creator;

nvinfer1::IPluginCreatorInterface* get_creator() noexcept { return &g_stem80_creator; }
}  // namespace fr_stem_pack

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    static nvinfer1::IPluginCreatorInterface* const cs[] = {fr_stem_pack::get_creator()};
    nb = 1;
    return cs;
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
