#define SIX_GATE52
// Standalone TensorRT 11.4 plugin for the five static FlashRelay v1 OCAB exits.
// See drft_export.Graph.add_projection/overlap: the existing FP16 initializers
// are already in the required order. Do not apply the MMA permutation twice.
// Inputs: attention, Add W, Add b, skip, LN gamma, LN beta, SwiGLU W, SwiGLU b.
// Outputs: rounded Light_Add128 y, then DRFT_SwiGLU h (before DWConv).
// Compile as liblight_drft.so was compiled: no --use_fast_math.
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <new>

namespace six_addsw {
using namespace nvinfer1;
constexpr int Tokens = 288 * 288;
constexpr char Name[] = "Six_Add128LNSwiGLU";

// One uint4 is eight consecutive FP16 channels. The four 32-column panels of
// A share a row stride, so a warp can also read A as two rows of 16 vectors.
struct Shared {
    uint4 a[128][16];
    uint4 b[2][128][4];
};
static_assert(sizeof(Shared) == 49152 && Tokens % 128 == 0);

__device__ __forceinline__ int ac(int row, int vec) {
    // Eight rows at fixed vec, or two rows of four vectors, span all banks.
    return vec ^ (((row & 1) << 2) | ((row >> 1) & 3));
}
__device__ __forceinline__ int bc(int row, int vec) {
    return vec ^ ((row >> 1) & 3);
}

using u32 = unsigned;
struct Frag { float x,y,z,w; };
__device__ __forceinline__ uint4 load4(const uint4* src) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
       : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"((u32)__cvta_generic_to_shared(src)) : "memory");
    return a;
}
__device__ __forceinline__ void mma(uint4 a,u32 b0,u32 b1,Frag& v){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},"
                 "{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ float2 f2(u32 i){return __half22float2(*reinterpret_cast<half2*>(&i));}
__device__ __forceinline__ u32 h2(float a,float b){
    half2 h=__floats2half2_rn(a,b);
    return *reinterpret_cast<u32*>(&h);
}

__device__ __forceinline__ void copy16(uint4* dst, uint4 const* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}

// Each group supplies a 128x32 panel of B. Only Add needs to fetch A.
// panel counts 32-column slices in the packed [4 or 16,128,32] tensor.
template<bool Add>
__device__ __forceinline__ void issue(Shared& s, int panel, uint4 const* w, uint4 const* x = nullptr) {
    int t = threadIdx.x, c = t & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = (t >> 2) + 64*i;
        if constexpr (Add)
            copy16(&s.a[r][ac(r, panel*4+c)], x + r*16 + panel*4+c);
        copy16(&s.b[panel & 1][r][bc(r,c)], w + panel*512 + r*4+c);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int Groups = 0>
__device__ __forceinline__ void advance() {
    asm volatile("cp.async.wait_group %0;" :: "n"(Groups) : "memory");
    // Publish the new panel and retire the old one before slot reuse.
    __syncthreads();
}

// Identical m16n8k16.f32.f16.f16.f32 chain and B register pairing to
// drft::dense::projection<1,Add/Gated>. Every warp owns 16 entire rows.
template<int K>
__device__ __forceinline__ void step(Shared const& s, Frag (&acc)[16]) {
    int lane = threadIdx.x & 31;
    int r = lane & 15, ar = (threadIdx.x >> 5)*16 + r;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int c = 2*h + (lane >> 4);
        uint4 a = load4(&s.a[ar][ac(ar, K*4+c)]);
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            uint4 b = load4(&s.b[K & 1][16*n+r][bc(r,c)]);
            mma(a,b.x,b.z,acc[n*2]);
            mma(a,b.y,b.w,acc[n*2+1]);
        }
    }
}

// This is Add, not dense::Normalize: acc + (bias + residual) in FP32,
// with exactly one half conversion. Both consumers see the same half bits.
__device__ __forceinline__ void write_add(Shared& s, Frag const (&acc)[16],
        uint4 const* skip, uint4 const* bias, uint4* y) {
    int lane = threadIdx.x & 31;
    int row = (threadIdx.x >> 5)*16 + lane/4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = 4*j + lane%4;
        uint4 b = bias[col], s0 = skip[row*16+col], s1 = skip[(row+8)*16+col];
        uint4 y0, y1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            Frag z = acc[j*4+k];
            float2 f = f2(reinterpret_cast<u32 const*>(&b)[k]);
            float2 p = f2(reinterpret_cast<u32 const*>(&s0)[k]);
            float2 r = f2(reinterpret_cast<u32 const*>(&s1)[k]);
            z.x += (f.x+p.x); z.y += (f.y+p.y);
            z.z += (f.x+r.x); z.w += (f.y+r.y);
            reinterpret_cast<u32*>(&y0)[k] = h2(z.x,z.y);
            reinterpret_cast<u32*>(&y1)[k] = h2(z.z,z.w);
        }
        y[row*16+col] = y0;
        y[(row+8)*16+col] = y1;
        s.a[row][ac(row,col)] = y0;
        s.a[row+8][ac(row+8,col)] = y1;
    }
}

__device__ __forceinline__ float reduce16(float val) {
    #pragma unroll
    for (int d = 8; d; d >>= 1)
        val = __fadd_rn(val, __shfl_xor_sync(0xffffffffu,val,d,16));
#if defined(SIX_NORM55)
    // Each lane of the 16-wide XOR reduction holds the same finite sum.
    return val;
#else
    return __shfl_sync(0xffffffffu,val,0,16);
#endif
}

// Mirrors the observed wide6 SM120 LayerNormalization kernel (8a56c982...):
// sequential 8-element lane sums, 16-lane XOR tree, centered FFMA variance,
// *separate* sqrt.rn and rcp.rn. Convert to half BEFORE the half2 affine.
// Rounding is tactic-specific; compare with the chosen TensorRT engine.
__device__ __forceinline__ void normalize(Shared& s, uint4 const* gamma, uint4 const* beta) {
    int t = threadIdx.x, vec = t & 15;
    uint4 g = gamma[vec], b = beta[vec];
    // Each half warp owns one row and each lane overwrites only its own vector.
#if defined(SIX_NORM55)
    #pragma unroll 4
#else
    #pragma unroll 2
#endif
    for (int pair = 0; pair < 8; ++pair) {
        int row = (t >> 5)*16 + 2*pair + ((t >> 4) & 1);
        int off = ac(row,vec);
        uint4 v = s.a[row][off];
        float2 d[4];
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            d[k] = f2(reinterpret_cast<u32 const*>(&v)[k]);
            sum = __fadd_rn(sum,d[k].x);
            sum = __fadd_rn(sum,d[k].y);
        }
        float mean = __fmul_rn(reduce16(sum),1.f/128.f);
        float sq = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            d[k].x = __fsub_rn(d[k].x,mean);
            d[k].y = __fsub_rn(d[k].y,mean);
            sq = __fmaf_rn(d[k].x,d[k].x,sq);
            sq = __fmaf_rn(d[k].y,d[k].y,sq);
        }
        float var = __fmul_rn(reduce16(sq),1.f/128.f);
        float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(var,1.e-5f)));
        uint4 z;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            half2 u = __floats2half2_rn(__fmul_rn(d[k].x,inv),__fmul_rn(d[k].y,inv));
            reinterpret_cast<half2*>(&z)[k] = __hfma2(u,
                reinterpret_cast<half2 const*>(&g)[k], reinterpret_cast<half2 const*>(&b)[k]);
        }
        s.a[row][off] = z;
    }
}

#ifdef SIX_GATE52
#include "batch.cuh"
#else
__device__ __forceinline__ void write_sw(int tile, Frag const (&acc)[16],
        uint4 const* bias, uint4* output) {
    int lane = threadIdx.x & 31;
    int row = (threadIdx.x >> 5)*16 + lane/4;
    // One 128-wide projection tile = 64 gates followed by their 64 values.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int col = j*4 + lane%4;
        uint4 bg = bias[tile*16+col], bv = bias[tile*16+col+8];
        uint4 y0,y1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            auto const& g = acc[j*4+k];
            auto const& v = acc[j*4+8+k];
            auto a = f2(reinterpret_cast<u32 const*>(&bg)[k]);
            auto b = f2(reinterpret_cast<u32 const*>(&bv)[k]);
            auto sw = [](float x,float z) { return x*z/(1.f+__expf(-x)); };
            reinterpret_cast<u32*>(&y0)[k] = h2(sw(g.x+a.x,v.x+b.x),sw(g.y+a.y,v.y+b.y));
            reinterpret_cast<u32*>(&y1)[k] = h2(sw(g.z+a.x,v.z+b.x),sw(g.w+a.y,v.w+b.y));
        }
        int dest = row*32 + tile*8 + col;
        output[dest] = y0;
        output[dest+8*32] = y1;
    }
}

#endif
// B is a two-slot ring. After panel 0 of a tile, each advance waits for
// the one pending panel and protects the slot just read by all eight warps.
// The next tile's first panel overlaps K=3, its second overlaps the epilogue.
__global__ __launch_bounds__(256,2)
void add_ln_sw(uint4 const* x, uint4 const* wa, uint4 const* ba, uint4 const* skip,
               uint4 const* gamma, uint4 const* beta, uint4 const* ws, uint4 const* bs,
               uint4* y, uint4* out) {
    __shared__ Shared s;
    int start = blockIdx.x * 128;
    x += start*16;
    {
        issue<true>(s,0,wa,x);
        issue<true>(s,1,wa,x);
        Frag acc[16] = {};
        advance<1>();
        step<0>(s,acc);
        advance();
        issue<true>(s,2,wa,x);
        step<1>(s,acc);
        advance();
        issue<true>(s,3,wa,x);
        step<2>(s,acc);
        advance();
        issue<false>(s,0,ws);
        step<3>(s,acc);
        advance();
        issue<false>(s,1,ws);

        write_add(s,acc,skip+start*16,ba,y+start*16);
    }
    // Add, LayerNorm and all SwiGLU A reads use the same warp's 16 rows.
    __syncwarp();
    normalize(s,gamma,beta);
    __syncwarp();

    #pragma unroll 1
    for (int tile = 0; tile < 4; ++tile) {
        Frag acc[16] = {};
        int base = tile*4;
        step<0>(s,acc);
        advance();
        issue<false>(s,base+2,ws);
        step<1>(s,acc);
        advance();
        issue<false>(s,base+3,ws);
        step<2>(s,acc);
        advance();
        if (tile != 3) issue<false>(s,base+4,ws);
        step<3>(s,acc);
        if (tile != 3) {
            advance();
            issue<false>(s,base+5,ws);
        }
        write_sw(tile,acc,bs,out+start*32);
    }
}

constexpr int Inputs = 8, Outputs = 2;
bool shape(int i, Dims const& d) {
    if (i == 0 || i == 3 || i == Inputs || i == Inputs+1)
        return d.nbDims == 4 && d.d[0] == 1 && d.d[1] == 288 && d.d[2] == 288
            && d.d[3] == (i == Inputs+1 ? 256 : 128);
    if (i == 1 || i == 6)
        return d.nbDims == 3 && d.d[0] == (i == 1 ? 4 : 16) && d.d[1] == 128 && d.d[2] == 32;
    return d.nbDims == 1 && d.d[0] == (i == 7 ? 512 : 128);
}

class Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fields{0,nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if(t==PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if(t==PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if(t==PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new(std::nothrow) Plugin; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override {return Name;}
    char const* getPluginVersion() const noexcept override {return "1";}
    char const* getPluginNamespace() const noexcept override {return "";}
    int32_t getNbOutputs() const noexcept override { return Outputs; }
    int32_t getOutputDataTypes(DataType* o,int no,DataType const* in,int ni) const noexcept override {
        if (!o || !in || no != Outputs || ni != Inputs) return 1;
        o[0] = o[1] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int ni,DimsExprs const*,int ns,
                            DimsExprs* out,int no,IExprBuilder& builder) noexcept override {
        if (!in || !out || ni != Inputs || no != Outputs || ns || in[0].nbDims != 4) return 1;
        out[0] = out[1] = in[0];
        out[1].d[3] = builder.constant(256);
        return out[1].d[3] ? 0 : 1;
    }
    bool supportsFormatCombination(int p,DynamicPluginTensorDesc const* io,int ni,int no) noexcept override {
        if (!io || ni != Inputs || no != Outputs || p < 0 || p >= ni+no) return false;
        return io[p].desc.type == DataType::kHALF && io[p].desc.format == TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in,int ni,
                            DynamicPluginTensorDesc const* out,int no) noexcept override {
        if (!in || !out || ni != Inputs || no != Outputs) return 1;
        for (int i=0; i<ni; ++i) if (!shape(i,in[i].desc.dims)) return 1;
        for (int i=0; i<no; ++i) if (!shape(ni+i,out[i].desc.dims)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int,DynamicPluginTensorDesc const*,int) const noexcept override {
        return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const* in,int ni,PluginTensorDesc const* out,int no) noexcept override {
        if (!in || !out || ni != Inputs || no != Outputs) return 1;
        for (int i=0; i<ni; ++i) if (!shape(i,in[i].dims)) return 1;
        for (int i=0; i<no; ++i) if (!shape(ni+i,out[i].dims)) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const*,PluginTensorDesc const*,void const* const* p,
                    void* const* y,void*,cudaStream_t stream) noexcept override {
        auto v = [p](int i) { return static_cast<uint4 const*>(p[i]); };
        add_ln_sw<<<Tokens/128,256,0,stream>>>(v(0),v(1),v(2),v(3),v(4),v(5),v(6),v(7),
            static_cast<uint4*>(y[0]),static_cast<uint4*>(y[1]));
        return cudaPeekAtLastError() != cudaSuccess;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {return &fields;}
};
class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fields{0,nullptr};
public:
    char const* getPluginName() const noexcept override {return Name;}
    char const* getPluginVersion() const noexcept override {return "1";}
    char const* getPluginNamespace() const noexcept override {return "";}
    PluginFieldCollection const* getFieldNames() noexcept override {return &fields;}
    IPluginV3* createPlugin(char const*,PluginFieldCollection const*,TensorRTPhase) noexcept override {
        return new(std::nothrow) Plugin;
    }
};
} // namespace six_addsw

nvinfer1::IPluginCreatorInterface* const* six_group_add_swiglu(int32_t& n) noexcept {
    static six_addsw::Creator creator;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&creator};
    n = 1;
    return creators;
}
