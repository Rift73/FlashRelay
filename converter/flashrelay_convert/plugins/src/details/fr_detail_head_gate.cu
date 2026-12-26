#include "fr_plugin_common.h"
// Spindle detail gate only. Tail activations bypass the gate and enter wfinal directly.
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <new>

namespace fr_detail_head_gate {
using namespace nvinfer1;

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
__device__ __forceinline__ float fast_sig(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__global__ __launch_bounds__(384, 3)
void phase_gate48_16x16_kernel(
    __half const* __restrict__ ab,
    float const* __restrict__ ln_w,
    float const* __restrict__ ln_b,
    float const* __restrict__ dw_w,
    float const* __restrict__ dw_b,
    __half* __restrict__ out,
    int height, int width) {
    constexpr int TILE_H = 16, TILE_W = 16, HALO_W = 18, HALO_N = 324, NUM_WARPS = 12;
    __shared__ __half2 smem[HALO_N][24];
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const y0 = blockIdx.y * TILE_H, x0 = blockIdx.x * TILE_W;
    bool const active = (lane < 24);
    int const t=threadIdx.x;
    auto pos=[&](int r,int& yy,int& xx) FR_LAMBDA_INLINE {
        yy=y0+r/18-1; xx=x0+r%18-1;
        return (unsigned)yy<(unsigned)height && (unsigned)xx<(unsigned)width;
    };
    #pragma unroll
    for(int i=t;i<324*6;i+=384){
        int yy,xx,r=i/6,c=i%6;
        bool ok=pos(r,yy,xx);
        unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&smem[r][c*4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(ab+(ok?(yy*width+xx)*96:0)+48+c*8),"r"(ok?16:0):"memory");
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;":::"memory");
    __syncthreads();
    int const q=lane&7;
    auto tree=[](float a,float b,float c) FR_LAMBDA_INLINE {
        float v=(a+c)+b;
        v+=__shfl_xor_sync(~0u,v,4);
        v+=__shfl_xor_sync(~0u,v,2);
        v+=__shfl_xor_sync(~0u,v,1);
        return v;
    };
    float2 lw[3],lb[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        lw[j]=reinterpret_cast<float2 const*>(ln_w)[q+j*8];
        lb[j]=reinterpret_cast<float2 const*>(ln_b)[q+j*8];
    }
    #pragma unroll 1
    for(int g=warp;g<81;g+=NUM_WARPS){
        int yy,xx,r=g*4+(lane>>3); bool ok=pos(r,yy,xx);
        __half2* s=&smem[r][q];
        float2 u[3]; float e[3];
        #pragma unroll
        for(int j=0;j<3;j++){
            u[j]=__half22float2(s[8*j]); e[j]=u[j].x+u[j].y;
        }
        float m=tree(e[0],e[1],e[2]);
        #pragma unroll
        for(int j=0;j<3;j++){
            u[j].x=fmaf(m,-1.f/48.f,u[j].x);
            u[j].y=fmaf(m,-1.f/48.f,u[j].y);
            e[j]=fmaf(u[j].x,u[j].x,u[j].y*u[j].y);
        }
        float inv=rsqrtf(fmaf(tree(e[0],e[1],e[2]),1.f/48.f,1e-5f));
        if(ok){
            #pragma unroll
            for(int j=0;j<3;j++)s[8*j]=__floats2half2_rn(
                fmaf(u[j].x*inv,lw[j].x,lb[j].x),fmaf(u[j].y*inv,lw[j].y,lb[j].y));
        }
    }
    __syncthreads();
    // Three warps collectively cover four adjacent pixels. One 8-lane slice
    // handles a contiguous 32-byte transaction; the two early slices copy T.
    int const seg=warp%3;
    int const ch=seg*8+q;
    int const x=(warp/3%4)*4+(lane>>3);
    float2 const fb=reinterpret_cast<float2 const*>(dw_b)[ch];
    float2 fw[9];
    #pragma unroll
    for(int k=0;k<9;k++)fw[k]=reinterpret_cast<float2 const*>(dw_w+k*48)[ch];
    #pragma unroll 1
    for(int y=warp/12*2; y<16; y+=2*(NUM_WARPS/12)){
        int px=(y0+y)*width+x0+x;
        if(x0+x>=width||y0+y>=height)continue;
        bool more=y0+y+1<height;
        float2 a=__half22float2(reinterpret_cast<__half2 const*>(ab+px*96)[ch]);
        float2 b=__half22float2(reinterpret_cast<__half2 const*>(ab+(px+(more?width:0))*96)[ch]);

        float2 v[4][3],p=fb,r=fb;
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int k=0;k<3;k++)v[i][k]=__half22float2(smem[(y+i)*18+x+k][ch]);
        }
        #pragma unroll
        for(int i=0;i<3;i++){
            #pragma unroll
            for(int k=0;k<3;k++){
                float2 f=fw[i*3+k];
                p.x=fmaf(v[i][k].x,f.x,p.x);p.y=fmaf(v[i][k].y,f.y,p.y);
                r.x=fmaf(v[i+1][k].x,f.x,r.x);r.y=fmaf(v[i+1][k].y,f.y,r.y);
            }
        }
        reinterpret_cast<__half2*>(out+px*48)[ch]=__floats2half2_rn(
            exact_gelu(a.x)*fast_sig(p.x),exact_gelu(a.y)*fast_sig(p.y));
        if(more)reinterpret_cast<__half2*>(out+(px+width)*48)[ch]=__floats2half2_rn(
            exact_gelu(b.x)*fast_sig(r.x),exact_gelu(b.y)*fast_sig(r.y));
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
    char const* getPluginName() const noexcept override { return "FR315_Gate48"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override { return 0; }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override {
        bool const is_act = (pos == 0 || pos == 5);
        if (is_act ? !fr_match_nhwc_fmt(pos, io, 0, hwc8_ != 0) : (io[pos].desc.format != TensorFormat::kLINEAR)) return false;
        if (is_act) return io[pos].desc.type == DataType::kHALF;
        return io[pos].desc.type == DataType::kFLOAT;
    }
    int32_t getOutputDataTypes(DataType* dt, int32_t, DataType const*, int32_t) const noexcept override { dt[0] = DataType::kHALF; return 0; }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t, IExprBuilder& eb) noexcept override {
        out[0] = in[0]; out[0].d[hwc8_ ? 1 : 3] = eb.constant(48); return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]);
        int const W = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        dim3 grid((W + 15) / 16, (H + 15) / 16, 1);
        phase_gate48_16x16_kernel<<<grid, 384, 0, stream>>>(
            static_cast<__half const*>(in[0]),
            static_cast<float const*>(in[1]), static_cast<float const*>(in[2]),
            static_cast<float const*>(in[3]), static_cast<float const*>(in[4]),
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
    char const* getPluginName() const noexcept override { return "FR315_Gate48"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
} // namespace fr_detail_head_gate

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_detail_head_gate(int32_t& count) noexcept {
    static fr_detail_head_gate::Creator c1;
    static nvinfer1::IPluginCreatorInterface* const list[] = {&c1};
    count = 1;
    return list;
}

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return fr_get_creators_detail_head_gate(nb);
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
