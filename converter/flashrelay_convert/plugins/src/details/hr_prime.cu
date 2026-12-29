// 2x Six, batch-one 576 TRT: materialize the private tower tap once in
// the same order as the earlier phase reader. No intermediate full-frame transposes.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <new>

namespace six_tprime {
using namespace nvinfer1;
__global__ void recover(uint4 const* __restrict__ act, uint4 const* __restrict__ delta,
                        uint4* __restrict__ out) {
    // Four lanes per 32-channel pixel; phase-major delta has 16 vectors per PU2 cell.
    int const i = blockIdx.x * 256 + threadIdx.x;
    int const r = i / (576*4), c = (i / 4) % 576;
    int const j = ((r / 2) * 288 + c / 2) * 16 + (r & 1) * 8 + (c & 1) * 4 + (i & 3);
    uint4 a = act[i], b = delta[j], y;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 x = __half22float2(reinterpret_cast<half2*>(&a)[k]);
        const float2 d = __half22float2(reinterpret_cast<half2*>(&b)[k]);
        reinterpret_cast<half2*>(&y)[k] = __floats2half2_rn(
            fmaf(0.125f, d.x, x.x), fmaf(0.125f, d.y, x.y));
    }
    out[i] = y;
}
constexpr char kName[] = "Six_Prime32";
constexpr int kInputs = 2;
struct Shape {
    DataType type;
    int d[4];
    int rank = 4;
    bool match(PluginTensorDesc const& x) const noexcept {
        if (x.type != type || x.format != TensorFormat::kLINEAR ||
            x.dims.nbDims != rank) return false;
        for (int k=0;k<rank;++k) if (x.dims.d[k] != d[k]) return false;
        return true;
    }
};
constexpr Shape slots[kInputs+1] = {
    {DataType::kHALF, {1,576,576,32}},
    {DataType::kHALF, {1,288,288,128}},
    {DataType::kHALF, {1,576,576,32}}
};

class Op final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild,
                 public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0,nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Op(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t getOutputDataTypes(DataType* out,int32_t no,DataType const* in,int32_t ni) const noexcept override {
        if(!in|| !out || no!=getNbOutputs() || ni!=kInputs) return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
                            DimsExprs* out,int32_t no,IExprBuilder& b) noexcept override {
        if(!in || !out || ni!=kInputs || no!=getNbOutputs() || ns!=0) return 1;
        out[0].nbDims = 4;
        for (int k=0;k<4;++k) out[0].d[k] = b.constant(slots[kInputs].d[k]);
        return 0;
    }
    bool supportsFormatCombination(int32_t p,DynamicPluginTensorDesc const* io,
                                   int32_t ni,int32_t no) noexcept override {
        return io && ni==kInputs && no==getNbOutputs() && p>=0 && p<ni+no
            && io[p].desc.type==slots[p].type && io[p].desc.format==TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in,int32_t ni,
                            DynamicPluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=kInputs || no!=getNbOutputs()) return 1;
        for(int p=0; p<ni; ++p) if(!slots[p].match(in[p].desc)) return 1;
        return slots[kInputs].match(out[0].desc) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int32_t,
                            DynamicPluginTensorDesc const*,int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,
                          PluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=kInputs || no!=getNbOutputs()) return 1;
        for(int p=0;p<ni;++p) if(!slots[p].match(in[p])) return 1;
        return slots[kInputs].match(out[0]) ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* d,PluginTensorDesc const* od,void const* const* in,
                    void* const* out,void*,cudaStream_t s) noexcept override {
        if(!out || !in || onShapeChange(d,kInputs,od,getNbOutputs())) return 1;
        for(int p=0;p<kInputs;p++) if(!in[p]) return 1;
        if (!out[0]) return 1;
        recover<<<576*576*4/256,256,0,s>>>(
            static_cast<uint4 const*>(in[0]), static_cast<uint4 const*>(in[1]), static_cast<uint4*>(out[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {return &fc_;}
};

class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0,nullptr};
public:
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*,PluginFieldCollection const* f,TensorRTPhase) noexcept override {
        if(f && f->nbFields) return nullptr;
        return new (std::nothrow) Op();
    }
};
} // namespace six_tprime

nvinfer1::IPluginCreatorInterface* const* six_group_hr_prime(int32_t& n) noexcept {
    static six_tprime::Creator creator;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&creator};
    n=1;
    return creators;
}
