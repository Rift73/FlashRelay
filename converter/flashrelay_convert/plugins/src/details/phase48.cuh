#pragma once
// Included only by this directory's registry_spindle.cu. Like mix/fr_spindle.cu,
// that unit is compiled without --use_fast_math and with hidden visibility.
// The existing FR315_Gate48 creator and its fast-math kernel come from the
// locked fr_detail_head_gate unit. No new shared memory or plugin workspace.
// After repack_late's final6 pass, replace the single-use Cat80 -> RGB pair:
//   FR_DetailHeadGate(ab,T,lnW,lnB,dwW,dwB) -> FR315_Gate48(ab,lnW,lnB,dwW,dwB)
//   Six_Final16(cat80,W,b)                  -> Six_Final16Split(gate48,T,W,b)
// Leave both output names, W, b, PA12 and bicubic unchanged. No hwc8 attribute.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <new>

namespace six_phase48 {
using namespace nvinfer1;

// Keep the same half transforms and MMA as the RGB final16 in mix/fr_spindle.cu.
__device__ __forceinline__ void mma_m16n8k16_f16(
    unsigned& d0, unsigned& d1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned c0, unsigned c1) {

    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}

// d[y][x]: one channel pair. f = 4*i(height) + j(width)
__device__ __forceinline__ void wfwd(const half2 (&d)[4][4], half2 (&V)[16]) {
  half2 t[4][4];
  for (int c=0;c<4;c++) {
    t[0][c]=__hsub2(d[0][c],d[2][c]);  t[1][c]=__hadd2(d[1][c],d[2][c]);
    t[2][c]=__hsub2(d[2][c],d[1][c]);  t[3][c]=__hsub2(d[1][c],d[3][c]);
  }
  for (int i=0;i<4;i++) {
    V[4*i+0]=__hsub2(t[i][0],t[i][2]); V[4*i+1]=__hadd2(t[i][1],t[i][2]);
    V[4*i+2]=__hsub2(t[i][2],t[i][1]); V[4*i+3]=__hsub2(t[i][1],t[i][3]);
  }
}

// p[f]: one output pair, including the four padding channels in the last panel.
__device__ __forceinline__ void winv(const half2 (&p)[16], half2 (&y)[2][2], half2 zero) {
  half2 s[2][4];
  for (int j=0;j<4;j++) {
    s[0][j]=__hadd2(__hadd2(p[j],p[4+j]),p[8+j]);
    s[1][j]=__hsub2(__hsub2(p[4+j],p[8+j]),p[12+j]);
  }
  for (int r=0;r<2;r++) {
    y[r][0]=__hadd2(__hadd2(__hadd2(s[r][0],s[r][1]),s[r][2]),zero);
    y[r][1]=__hadd2(__hsub2(__hsub2(s[r][1],s[r][2]),s[r][3]),zero);
  }
}

__device__ __forceinline__ unsigned word(half2 v){
    return __half_as_ushort(v.x)|(unsigned(__half_as_ushort(v.y))<<16);
}
__device__ __forceinline__ half2 unpack(unsigned v){
    return __halves2half2(__ushort_as_half(v&65535),__ushort_as_half(v>>16));
}

__global__ __launch_bounds__(128,2) void final16_split(
 const half2* __restrict__ gate,const half2* __restrict__ act,const half2* __restrict__ bias,
 const half2* __restrict__ w, half2* __restrict__ o) {
    int t=threadIdx.x,l=t&31, row=l>>2,q=l&3;
    int tile=(blockIdx.x*4+(t>>5))*8+row;
    int y0=(tile/288)*4,x0=(tile%288)*2;
    unsigned C[2][2][16]={};
    #pragma unroll 1
    for(int st=0;st<5;st++){
        int k=(4-st)*8;
        // Uniform over the CTA. k is still the ORIGINAL half2 offset for W.
        // Descending K16: gate[32:48,16:32,0:16], then act[16:32,0:16].
        int const pitch = k < 16 ? 16 : 24;
        half2 const* const panel = (k < 16 ? act + k : gate + (k - 16)) + q;
        half2 a[4][16];
        #pragma unroll
        for(int p=0;p<4;p++){
            half2 d[4][4];
            #pragma unroll
            for(int i=0;i<4;i++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    int y=y0+i+2*(p&1)-1,xx=x0+j-1;
                    d[i][j]=((unsigned)y<576&&(unsigned)xx<576)? panel[(y*576+xx)*pitch+(p>>1)*4] : __float2half2_rn(0);
                }
            }
            wfwd(d,a[p]);
        }
        #pragma unroll
        for(int n=0;n<2;n++)
        #pragma unroll
        for(int f=0;f<16;f++){
            int idx=(16*f+8*n+row)*40+k+q;
            mma_m16n8k16_f16(C[n][0][f],C[n][1][f],word(a[0][f]),word(a[1][f]),word(a[2][f]),word(a[3][f]),
                                word(w[idx]),word(w[idx+4]),C[n][0][f],C[n][1][f]);
        }
    }
    #pragma unroll
    for(int n=0;n<2;n++)
    #pragma unroll
    for(int r=0;r<2;r++){
        half2 p[16],y[2][2];
        #pragma unroll
        for(int f=0;f<16;f++)p[f]=unpack(C[n][r][f]);
        winv(p,y,bias[n*4+q]);
        #pragma unroll
        for(int i=0;i<2;i++){
            #pragma unroll
            for(int j=0;j<2;j++)o[((y0+2*r+i)*576+x0+j)*8+n*4+q]=y[i][j];
        }
    }
}

// Static TRT contract. G and T are separate tensors: no concat, reformat, or workspace.
constexpr char kName[] = "Six_Final16Split";
constexpr int kInputs = 4;
struct Shape {
    int d[4];
    int rank = 4;
    bool match(PluginTensorDesc const& x) const noexcept {
        if (x.type != DataType::kHALF || x.format != TensorFormat::kLINEAR ||
            x.dims.nbDims != rank) return false;
        for (int k=0;k<rank;++k) if (x.dims.d[k] != d[k]) return false;
        return true;
    }
};
constexpr Shape slots[kInputs+1] = {
    {{1,576,576,48}}, {{1,576,576,32}}, {{4,4,16,80}}, {{16,0,0,0},1}, {{1,576,576,16}}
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
            && io[p].desc.type==DataType::kHALF && io[p].desc.format==TensorFormat::kLINEAR;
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
        // Graph order: gate, T, weights, bias. The kernel keeps final16's bias-before-W ABI.
        final16_split<<<1296,128,0,s>>>(static_cast<half2 const*>(in[0]),
            static_cast<half2 const*>(in[1]), static_cast<half2 const*>(in[3]),
            static_cast<half2 const*>(in[2]), static_cast<half2*>(out[0]));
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
} // namespace six_phase48
