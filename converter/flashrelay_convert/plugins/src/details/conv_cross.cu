// Fuse rounded residual of G0 side convolution directly into G2 crossing.
#include "fr_plugin_common.h"
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <new>

namespace truck139 {
using namespace nvinfer1;
using h = __half;

__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
    *reinterpret_cast<uint2*>(ptr) = v;
}
__device__ __forceinline__ uint2 ld_u2_cs(void const* ptr) {
    return __ldg(reinterpret_cast<uint2 const*>(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void mma_m16n8k16_f16(
    unsigned& d0, unsigned& d1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned c0, unsigned c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
__device__ __forceinline__ int jc_swz(int r, int c) { return c ^ ((r & 3) << 1) ^ ((r & 4) << 3); }

#include "cross_tail.cuh"
__device__ __forceinline__ void cp_async_16_cg(void* smem_ptr, void const* gmem_ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
__device__ __forceinline__ uint2 gelu4(uint2 u) {
    __half2 const blo = *reinterpret_cast<__half2 const*>(&u.x);
    __half2 const bhi = *reinterpret_cast<__half2 const*>(&u.y);
    float2 const bu = __half22float2(blo), bv = __half22float2(bhi);
    float g0 = exact_gelu(bu.x), g1 = exact_gelu(bu.y);
    float g2 = exact_gelu(bv.x), g3 = exact_gelu(bv.y);
    __half2 const glo = __floats2half2_rn(g0, g1);
    __half2 const ghi = __floats2half2_rn(g2, g3);
    return make_uint2(*reinterpret_cast<unsigned const*>(&glo), *reinterpret_cast<unsigned const*>(&ghi));
}

constexpr int H = 8, ST = 3, WM = H / 4, A = (H + 2) * 18;
// Aligned input patches staged once per group of 32 input channels.
// Weights: G,KY,KX,N,C32. Reference XMMA accumulation and D+B order.
struct __align__(16) Tile128 {
    static constexpr int M=H*16;
    union { struct { h patch[2][A][32]; h weights[ST][128][32]; } main;
            h tiles[M][128]; h smJ[128][128]; struct {h smY[153][128]; h smW[4][32][32];} comp; };
    uint4 bias[16];
};
static_assert(A == 180 && sizeof(Tile128) == 47872);

// Each lane owns a disjoint 8-byte range of the already-swizzled patch.
// Pointwise GELU commutes with that permutation. No address-taken register
// array or variable indexing of a uint4: five full passes and five warps.
__device__ __forceinline__ void activate(Tile128& sm, int g) {
    uint2* cells = reinterpret_cast<uint2*>(&sm.main.patch[g&1][0][0]);
    #pragma unroll 1
    for (int i = threadIdx.x; i < A * 8; i += 256)
        cells[i] = gelu4(cells[i]);
}

__global__ __launch_bounds__(256,2)
void conv_cross139(const h* __restrict__ x, const h* __restrict__ w,
                const h* __restrict__ b,
    const h* __restrict__ X,const h* __restrict__ G, const h* __restrict__ OFF,
    const h* __restrict__ W2T_PH, const h* __restrict__ B2_PH,h* __restrict__ B_OUT) {
    __shared__ Tile128 sm;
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
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(x+p*128+g*32+c*8),"r"(in?16:0) : "memory");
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
            // Initial patch was committed with wt(0,0). No warp may read it
            // until every warp has finished the in-place transform.
            if (g == 0 && s == 0) { activate(sm, 0); __syncthreads(); }
            // Next patch was committed at tap 4. wait_group 1 + CTA barrier
            // at tap 6 retires it. Tap 7's barrier publishes the transform;
            // all current-group reads below use the opposite slot.
            if (s == 6 && g < 3) activate(sm, g + 1);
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
    #pragma unroll
    for(int m=0;m<WM;m++){
        #pragma unroll
        for(int n=0;n<4;n++){
            int r=(wm*WM+m)*16+(lane&15);
            int c=(wn*8+n*2+(lane>>4))^(r&7);
            unsigned smp=static_cast<unsigned>(__cvta_generic_to_shared(&sm.tiles[r][c*8]));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::
                    "r"(smp),"r"(z[m][n*2][0]),"r"(z[m][n*2][1]),"r"(z[m][n*2+1][0]),"r"(z[m][n*2+1][1]):"memory");
        }
    }
    __syncthreads();

    uint4 side[8];
    // The skip is global B (not the activated patch); round after each add.
    #pragma unroll
    for(int j=0;j<H;j++){
        int r=t/16+j*16,c=t%16;
        int p=((y0+j)*288+x0+t/16)*16+c;
        uint4 add=__ldg(reinterpret_cast<const uint4*>(x)+p);
        uint4 bias=sm.bias[c];
        uint4 result=*reinterpret_cast<uint4*>(&sm.tiles[r][(c^(r&7))*8]);
        #pragma unroll
        for(int k=0;k<4;k++){
            auto &v=reinterpret_cast<half2*>(&result)[k];
            v=__hadd2(__hadd2(v,reinterpret_cast<half2*>(&add)[k]),reinterpret_cast<half2*>(&bias)[k]);
        }
        side[j]=result;
    }
    __syncthreads();
    cross_tail(sm,side,X,G,OFF,W2T_PH,B2_PH,B_OUT);
}
struct Shape117 {
    int rank, d[4];
    bool matches(PluginTensorDesc const& v) const noexcept {
        if (v.type != DataType::kHALF || v.format != TensorFormat::kLINEAR ||
            v.dims.nbDims != rank) return false;
        for (int i = 0; i < rank; ++i) if (v.dims.d[i] != d[i]) return false;
        return true;
    }
};
constexpr Shape117 image{4,{1,288,288,128}}, vec{1,{128}};
constexpr Shape117 cross_in[] = {image, {3,{36,128,32}}, vec, image, vec, vec, {3,{4,32,128}}, {2,{4,32}}};

struct Contract {
    static constexpr int count = 8;
    static constexpr char const* name = "Six_ConvCrossB";
    static bool input(int i, PluginTensorDesc const& d) noexcept {
        return cross_in[i].matches(d);
    }
};

// One scratch plugin, fixed graph and no aliasing.
class Op final : public IPluginV3, public IPluginV3OneCore,
                 public IPluginV3OneBuild, public IPluginV3OneRuntime {
    using C = Contract;
    PluginFieldCollection fields_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Op; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return C::name; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != C::count) return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != C::count || no != 1 || ns != 0) return 1;
        out[0] = in[3];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io,
                                   int32_t ni, int32_t no) noexcept override {
        return io && ni == C::count && no == 1 && p >= 0 && p <= ni &&
               io[p].desc.type == DataType::kHALF && io[p].desc.format == TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || !out || ni != C::count || no != 1 || !image.matches(out[0].desc)) return 1;
        for (int i = 0; i < ni; ++i) if (!C::input(i, in[i].desc)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
                          PluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || !out || ni != C::count || no != 1 || !image.matches(out[0])) return 1;
        for (int i = 0; i < ni; ++i) if (!C::input(i, in[i])) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* d, PluginTensorDesc const* od,
                    void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        if (!in || !out || !out[0] || onShapeChange(d, C::count, od, 1)) return 1;
        for (int i = 0; i < C::count; ++i) if (!in[i] || in[i] == out[0]) return 1;
        auto arg = [&](int i) { return static_cast<h const*>(in[i]); };
        h* y = static_cast<h*>(out[0]);
        {
            conv_cross139<<<dim3(18,36),256,0,stream>>>(arg(0),arg(1),arg(2),arg(3),arg(4),arg(5),arg(6),arg(7),y);
            return cudaGetLastError()==cudaSuccess?0:1;
        }
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fields_; }
};

class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fields_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return Contract::name; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* f, TensorRTPhase) noexcept override {
        if (f && f->nbFields) return nullptr;
        return new (std::nothrow) Op;
    }
};
} // namespace truck139

nvinfer1::IPluginCreatorInterface* const* six_group_conv_cross(int32_t& n) noexcept {
    static truck139::Creator cross;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&cross};
    n = 1;
    return creators;
}
