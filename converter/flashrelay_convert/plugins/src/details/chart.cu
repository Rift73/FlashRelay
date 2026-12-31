#include "w8_tiles.cuh"
// SM120 / ready121. Combine truck<8,3,true,0,false> with chart_gemm.
// X is also the convolution skip. BOTH rounded residual and chart output
// leave the CTA. The residual need not come back through global memory.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>

namespace chart123 {
using h=__half;
__device__ __forceinline__ void mma_m16n8k16_f16(
    unsigned& d0, unsigned& d1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned c0, unsigned c1) {

    fr_w8::mma_m16n8k16_f16(d0, d1, a0, a1, a2, a3, b0, b1, c0, c1);
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void cp_async_16_cg(void* smem_ptr, void const* gmem_ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    fr_w8::copy16(sm, gmem_ptr);
}
__device__ __forceinline__ void cp_async_commit() {
    fr_w8::commit();
}
template<int N>
__device__ __forceinline__ void cp_async_wait() {
    fr_w8::wait<N>();
}

// Three views over one 48 KiB allocation. The live convolution bias overlaps
// only D slot 3. Do not issue that copy before the K0 barrier.
struct __align__(16) Conv {
    struct { h patch[2][180][32]; h weights[3][128][32]; } main;
    uint4 bias[16];
};
struct __align__(16) Projection {
    h a[2][128][64];        // split on K instead of rows for early retirement
    h ring[4][128][16];    // D[k, output channel, input channel within K16]
};
struct __align__(16) Chart {
    h f[16][32][16];       // replaces a[0] after all K0..3 reads
    h tiles[128][128];     // replaces a[1] and ring after K7
};
static_assert(sizeof(Conv)==47872 && sizeof(Projection)==49152 && sizeof(Chart)==49152);
static_assert(offsetof(Conv,bias)>=offsetof(Projection,ring)+3*128*16*sizeof(h));
static_assert(offsetof(Chart,tiles)==sizeof(Projection::a)/2);
static_assert(offsetof(Projection,ring)==32768);

__global__ __launch_bounds__(256,fr_w8::PanelBlocks)
void conv_chart123(const h* __restrict__ x, const h* __restrict__ w,
                   const h* __restrict__ b, const h* __restrict__ full,
                   const h* __restrict__ d_proj, const h* __restrict__ e,
                   h* __restrict__ residual, h* __restrict__ out){
    extern __shared__ __align__(16) char pool[];
    auto& sm = *reinterpret_cast<Conv*>(pool);
    constexpr int H=8, ST=3;
    // conv_rms_unpack<false>, without an unused side bias. Same halo
    // zero fill, four channel groups, nine taps and two K16 steps per tap.
    constexpr int WM=H/4, A=(H+2)*18;
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    int x0=blockIdx.x*16, y0=blockIdx.y*H;
    int wm=warp/2,wn=warp%2;
    auto input=[&](int g){
        #pragma unroll
        for(int j=0;j<(A+63)/64;j++){
            int r=t/4+j*64, c=t&3;
            if (r<A){
                int ix=x0+r%18-1,iy=y0+r/18-1;
                bool in=(unsigned)ix<288 && (unsigned)iy<288;
                int p=in?iy*288+ix:0;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(sm.main.patch[g&1][r]+(c^((r>>1)&3))*8));
                fr_w8::copy16(dst, x+p*128+g*32+c*8, in?16:0);
            }
        }
    };
    auto wt=[&](int g, int tap){
        #pragma unroll
        for(int j=0;j<2;j++){
            int r=t/4+j*64,c=t&3;
            cp_async_16_cg(&sm.main.weights[tap%ST][r][(c^((r>>1)&3))*8],w+((g*9+tap)*128+r)*32+c*8);
        }
    };
    if(t<16)cp_async_16_cg(sm.bias+t,b+t*8);
    input(0);
    #pragma unroll
    for(int i=0;i<ST-1;i++){ wt(0,i);cp_async_commit(); }
    unsigned z[WM][8][2]={};
    #pragma unroll 1
    for(int g=0;g<4;g++){
        #pragma unroll
        for(int s=0;s<9;s++){
            cp_async_wait<ST-2>();
            __syncthreads();
            constexpr int lead=ST-1;
            if(s+lead<9)wt(g,s+lead);
            else if(g<3)wt(g+1,s+lead-9);
            if(s==4 && g<3)input(g+1);
            cp_async_commit();
            #pragma unroll
            for(int k=0;k<2;k++){
                unsigned a[WM][4];
                #pragma unroll
                for(int m=0;m<WM;m++){
                    int r=(wm*WM+m+s/3)*18+(lane&15)+s%3;
                    int c=(k*2+(lane>>4))^((r>>1)&3);
                    ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],&sm.main.patch[g&1][r][c*8]);
                }

                #pragma unroll
                for(int n=0;n<4;n++){
                    unsigned v[4];
                    int r=wn*64+n*16+(lane&7)+((lane>>4)*8);
                    int c=(k*2+((lane>>3)&1))^((r>>1)&3);
                    ldmatrix_x4(v[0],v[1],v[2],v[3], &sm.main.weights[s%ST][r][8*c]);
                    #pragma unroll
                    for(int m=0;m<WM;m++){
                        #pragma unroll
                        for(int i=0;i<2;i++){
                            auto &d=z[m][n*2+i];
                            mma_m16n8k16_f16(d[0],d[1],a[m][0],a[m][1],a[m][2],a[m][3],v[i*2],v[i*2+1],d[0],d[1]);
                        }
                    }
                }
            }
        }
    }
    cp_async_wait<0>(); __syncthreads();

    auto& mid = *reinterpret_cast<Projection*>(pool);
    auto& chart = *reinterpret_cast<Chart*>(pool);
    // D0..D2 are independent of both the retiring bias and the residual.
    auto load=[&](int k){
        int r=t>>1,c=t&1;
        cp_async_16_cg(&mid.ring[k%4][r][(c^((r>>2)&1))*8],d_proj+(k*128+r)*16+c*8);
        cp_async_commit();
    };
    auto load_full=[&]{
        #pragma unroll
        for(int i=0;i<4;i++){
            int u=t+i*256,q=u>>1,b8=(u&1)*8;
            cp_async_16_cg(&chart.f[q/32][q%32][b8],full+((2*y0+q/32)*576+2*x0+q%32)*16+b8);
        }
        cp_async_commit();
    };
    load(0); load(1); load(2);

    // Compute the four per-lane addresses directly before SM90: shuffling
    // the four bases into each lane spills on Ampere and Ada in this kernel.
    // Each warp owns one 64-channel plane. stmatrix uses the same N8
    // fragments as truck, with wn as plane instead of the high column bit.
    #pragma unroll
    for(int m=0;m<2;m++)
        #pragma unroll
        for(int n=0;n<4;n++){
#if __CUDA_ARCH__ >= 900
            int r=(wm*2+m)*16+(lane&15),c=(n*2+(lane>>4))^(r&7);
            unsigned p=(unsigned)__cvta_generic_to_shared(&mid.a[wn][r][c*8]);
            fr_w8::store4(p, z[m][n*2][0], z[m][n*2][1], z[m][n*2+1][0], z[m][n*2+1][1]);
#else
            #pragma unroll
            for(int j=0;j<4;j++){
                int r=(wm*2+m)*16+(j%2)*8+lane/4,c=(n*2+j/2)^(r&7);
                reinterpret_cast<unsigned*>(mid.a[wn][r]+c*8)[lane%4]=z[m][n*2+j/2][j%2];
            }
#endif
        }
    __syncthreads();
    // D consumes exactly the same packed word that MultiTap receives.
    #pragma unroll
    for(int j=0;j<8;j++){
        int r=t/16+j*16,c=t%16,p=((y0+j)*288+x0+t/16)*16+c;
        uint4& cell=*reinterpret_cast<uint4*>(&mid.a[c>>3][r][((c&7)^(r&7))*8]);
        uint4 result=cell;
        uint4 add=__ldg(reinterpret_cast<const uint4*>(x)+p);
        uint4 bias=sm.bias[c];
        #pragma unroll
        for(int k=0;k<4;k++){
            auto &v=reinterpret_cast<half2*>(&result)[k];
            v=__hadd2(__hadd2(v,reinterpret_cast<half2*>(&add)[k]),reinterpret_cast<half2*>(&bias)[k]);
        }
        cell=result;
        reinterpret_cast<uint4*>(residual)[p]=result;
    }

    // Eight ordered FP16-accumulate steps, matching chart_gemm. The first
    // barrier publishes every updated residual cell before any ldmatrix.
    #pragma unroll
    for(int m=0;m<2;m++)
      #pragma unroll
      for(int n=0;n<8;n++) z[m][n][0]=z[m][n][1]=0u;
    #pragma unroll
    for(int k=0;k<8;k++){
        // K0..4: D[k], D[k+1], D[k+2]. After K4 issues D7 and F,
        // K5..7 retire D5, D6, D7 respectively, leaving F outstanding.
        if(k<5) cp_async_wait<2>();
        else if(k==5) cp_async_wait<3>();
        else if(k==6) cp_async_wait<2>();
        else cp_async_wait<1>();
        __syncthreads();
        if(k<5) load(k+3);
        if(k==4) load_full(); // all reads of low A finished at K3
        unsigned a[2][4];
        #pragma unroll
        for(int m=0;m<2;m++){
            int r=(wm*2+m)*16+(lane&15);
            ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],
                &mid.a[k>>2][r][((2*(k&3)+(lane>>4))^(r&7))*8]);
        }
        #pragma unroll
        for(int n=0;n<4;n++){ unsigned v[4];
          int r=wn*64+n*16+(lane&7)+(lane>>4)*8;
          ldmatrix_x4(v[0],v[1],v[2],v[3],
                      &mid.ring[k%4][r][(((lane>>3)&1)^((r>>2)&1))*8]);
          #pragma unroll
          for(int m=0;m<2;m++)
            #pragma unroll
            for(int i=0;i<2;i++){ auto& d=z[m][n*2+i];
              mma_m16n8k16_f16(d[0],d[1],a[m][0],a[m][1],a[m][2],a[m][3],
                               v[2*i],v[2*i+1],d[0],d[1]); }
        }
    }

    // Retire high A and the D ring. Spill only above the in-flight F.
    __syncthreads();
    #pragma unroll
    for(int m=0;m<2;m++)
      #pragma unroll
      for(int n=0;n<4;n++){
#if __CUDA_ARCH__ >= 900
        int r=(wm*2+m)*16+(lane&15),c=(wn*8+n*2+(lane>>4))^(r&7);
        unsigned p=(unsigned)__cvta_generic_to_shared(&chart.tiles[r][c*8]);
        fr_w8::store4(p, z[m][n*2][0], z[m][n*2][1], z[m][n*2+1][0], z[m][n*2+1][1]);
#else
        #pragma unroll
        for(int j=0;j<4;j++){
            int r=(wm*2+m)*16+(j%2)*8+lane/4,c=(wn*8+n*2+j/2)^(r&7);
            reinterpret_cast<unsigned*>(chart.tiles[r]+c*8)[lane%4]=z[m][n*2+j/2][j%2];
        }
#endif
      }
    cp_async_wait<0>(); __syncthreads();
    // Preserve both 16-element FP32 fmaf chains, the half rounding of
    // each injected term, and the separate final addition and rounding.
    int c=t&15,tx=t>>4;
    float E[2][16];
    #pragma unroll
    for(int k=0;k<4;k++){
        uint4 w4=__ldg(reinterpret_cast<const uint4*>(e)+4*c+k);
        #pragma unroll
        for(int m=0;m<8;m++)E[k/2][(k%2)*8+m]=__half2float(reinterpret_cast<h*>(&w4)[m]);
    }
    #pragma unroll 1
    for(int j=0;j<8;j++){
        int r=j*16+tx;
        uint4 q=*reinterpret_cast<uint4*>(&chart.tiles[r][(c^(r&7))*8]);
        h* v=reinterpret_cast<h*>(&q);
        #pragma unroll
        for(int p=0;p<4;p++){
            const h* F=chart.f[2*j+(p>>1)][2*tx+(p&1)];
            float s0=0,s1=0;
            #pragma unroll
            for(int m=0;m<16;m++){
                float g=__half2float(F[m]);
                s0=fmaf(g,E[0][m],s0);
                s1=fmaf(g,E[1][m],s1);
            }
            v[p]=__float2half_rn(__half2float(v[p])+__half2float(__float2half_rn(s0)));
            v[4+p]=__float2half_rn(__half2float(v[4+p])+__half2float(__float2half_rn(s1)));
        }
        reinterpret_cast<uint4*>(out)[((y0+j)*288+x0+tx)*16+c]=q;
    }
}

using namespace nvinfer1;
constexpr char kName[] = "Six_ConvChart123";
struct Slot {
    int rank, dims[4];
    bool match(PluginTensorDesc const& v) const noexcept {
        if (v.type != DataType::kHALF || v.format != TensorFormat::kLINEAR ||
            v.dims.nbDims != rank) return false;
        for (int j = 0; j < rank; ++j) if (v.dims.d[j] != dims[j]) return false;
        return true;
    }
};
constexpr Slot image{4, {1,288,288,128}};
constexpr Slot inputs[] = {image, {3,{36,128,32}}, {1,{128}},
                           {4,{1,576,576,16}}, {3,{8,128,16}}, {2,{32,16}}};

class Op final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild,
                 public IPluginV3OneRuntime {
    PluginFieldCollection fields_{0,nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Op; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!in || !out || ni != 6 || no != 2) return 1;
        out[0] = out[1] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 6 || no != 2 || ns) return 1;
        out[0] = in[0];
        out[1] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io,
                                   int32_t ni, int32_t no) noexcept override {
        return io && ni == 6 && no == 2 && p >= 0 && p < 8 &&
               io[p].desc.type == DataType::kHALF && io[p].desc.format == TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || !out || ni != 6 || no != 2) return 1;
        for (int i = 0; i < ni; ++i) if (!inputs[i].match(in[i].desc)) return 1;
        for (int i = 0; i < no; ++i) if (!image.match(out[i].desc)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
                          PluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || !out || ni != 6 || no != 2) return 1;
        for (int i = 0; i < ni; ++i) if (!inputs[i].match(in[i])) return 1;
        for (int i = 0; i < no; ++i) if (!image.match(out[i])) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* d, PluginTensorDesc const* od, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        if (!in || !out || !out[0] || !out[1] || out[0] == out[1] || onShapeChange(d,6,od,2)) return 1;
        for (int i = 0; i < 6; ++i) if (!in[i] || in[i] == out[0] || in[i] == out[1]) return 1;
        auto arg = [&](int i) { return static_cast<h const*>(in[i]); };
        conv_chart123<<<dim3(18,36),256,sizeof(Chart),stream>>>(
            arg(0), arg(1), arg(2), arg(3), arg(4), arg(5),
            static_cast<h*>(out[0]), static_cast<h*>(out[1]));
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fields_; }
};

class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fields_{0,nullptr};
public:
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* f, TensorRTPhase) noexcept override {
        if (f && f->nbFields) return nullptr;
        return new (std::nothrow) Op;
    }
};
} // namespace chart123

nvinfer1::IPluginCreatorInterface* const* six_group_chart(int32_t& n) noexcept {
    static chart123::Creator creator;
    static nvinfer1::IPluginCreatorInterface* const list[] = {&creator};
    n = 1;
    return list;
}
