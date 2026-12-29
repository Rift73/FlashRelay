// Standalone TRT 11.4 / SM120 experiment. See dw_pair() for the DW rounding contract.
// Six_DWJoint{6,7} v1: D skip tensors, pre-DW NHWC SwiGLU, rounded Add128 y,
// original packed Joint W/b, then FP16 [8,10,32] DW filters (taps 0..8, bias 9).
// D is a compile-time constant throughout. No dummy skip or padded K panel.
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <new>

namespace six_dwjoint {
using namespace nvinfer1;
constexpr int H = 288, W = 288, TileH = 16, TileW = 8;
constexpr int DwK = 8;               // 256 DW channels in K32 panels
constexpr int Panel = 128*4;         // units: 16-byte vectors (8 halves)
constexpr int Pitch = (TileW+2)*4;
static_assert(H % TileH == 0 && W % TileW == 0 && TileH*TileW == 128);

template<int D> struct Layout {
    static_assert(D == 6 || D == 7);
    static constexpr int SkipK = 4*D;
    static constexpr int Panels = SkipK + DwK;
    static constexpr int Inputs = D + 5;
    static constexpr char const* Name = D == 6 ? "Six_DWJoint6" : "Six_DWJoint7";
};

template<int D> struct Taps { uint4 const* x[D]; };
struct Stage { uint4 a[Panel], b[Panel]; };
struct DwStage {
    uint4 b[Panel];
    uint4 halo[(TileH+2)*Pitch];
    uint4 filter[10*4];
};
struct Tail { uint4 a[Panel]; DwStage buf[2]; };
union Shared { Stage skip[3]; Tail dw; };
static_assert(sizeof(Tail) == 48896 && sizeof(Shared) == 49152);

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

__device__ __forceinline__ void fetch(uint4* dst, uint4 const* src, int bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template<int Keep>
__device__ __forceinline__ void wait_groups() {
    asm volatile("cp.async.wait_group %0;" :: "n"(Keep) : "memory");
}

// Identical to dense::projection<D+2, Joint> inside each K32 panel.
__device__ __forceinline__ int slot(int r, int v) {
    return r*4 + (v ^ ((r >> 1) & 3));
}
__device__ __forceinline__ void consume(uint4 const* a, uint4 const* b, Frag (&acc)[16]) {
    int t = threadIdx.x, lane = t & 31, r = lane & 15;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int v = 2*h + lane/16;
        uint4 x = load4(a + slot((t >> 5)*16 + r, v));
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            uint4 w = load4(b + slot(16*n + r, v));
            mma(x,w.x,w.z,acc[n*2]);
            mma(x,w.y,w.w,acc[n*2+1]);
        }
    }
}

__device__ __forceinline__ void stage_skip(Stage& dst, int base, int k,
        uint4 const* tap, uint4 const* w) {
    int t = threadIdx.x, c = t & 3;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int r = t/4 + j*64;
        int pix = base + (r/TileW)*W + r%TileW;
        fetch(dst.a + slot(r,c), tap + pix*16 + (k&3)*4+c);
        fetch(dst.b + slot(r,c), w + k*Panel + r*4+c);
    }
    commit();
}

template<int D>
__device__ __forceinline__ void stage_dw(DwStage& dst, int p,
        uint4 const* sw, uint4 const* w, uint4 const* packed) {
    constexpr int SkipK = Layout<D>::SkipK;
    int t = threadIdx.x, c = t & 3;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int r = t/4 + j*64;
        fetch(dst.b + slot(r,c), w + (SkipK+p)*Panel + r*4+c);
    }
    // Each halo pixel is read once per CTA and panel, not once per tap.
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int u = t + 256*i;
        if (u < (TileH+2)*Pitch) {
            int y = int(blockIdx.y)*TileH + u/Pitch - 1;
            int x = int(blockIdx.x)*TileW + (u/4)%(TileW+2) - 1;
            bool valid = unsigned(y) < H && unsigned(x) < W;
            int pix = valid ? y*W+x : 0; // even a zero-fill uses a valid source pointer
            fetch(dst.halo + u, sw + pix*32 + p*4+c, valid ? 16 : 0);
        }
    }
    if (t < 40) fetch(dst.filter + t, packed + p*40+t);
    commit();
}

// The only depthwise arithmetic policy. h is the top-left stencil vector;
// f points at the matching 8 coefficients of tap 0 (bias at tap 9).
// Change order here, not in the packer: data and weights must move together.
// Match dwj11: nine row-major half2 FMAs from +0, then a separate half2 bias add.
struct Pair { uint4 top, bottom; };
__device__ __forceinline__ Pair dw_pair(uint4 const* h, uint4 const* f) {
    constexpr int order[9] = {0,1,2, 3,4,5, 6,7,8};
    Pair result{};
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int tap = order[i], pos = (tap/3)*Pitch + (tap%3)*4;
        uint4 a = h[pos], b = h[pos+Pitch], w = f[tap*4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            half2& u = reinterpret_cast<half2*>(&result.top)[j];
            half2& v = reinterpret_cast<half2*>(&result.bottom)[j];
            half2 k = reinterpret_cast<half2 const*>(&w)[j];
            u = __hfma2(reinterpret_cast<half2 const*>(&a)[j], k, u);
            v = __hfma2(reinterpret_cast<half2 const*>(&b)[j], k, v);
        }
    }
    uint4 bias = f[9*4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        half2& u = reinterpret_cast<half2*>(&result.top)[j];
        half2& v = reinterpret_cast<half2*>(&result.bottom)[j];
        half2 z = reinterpret_cast<half2 const*>(&bias)[j];
        u = __hadd2(u,z);
        v = __hadd2(v,z);
    }
    return result;
}

__device__ __forceinline__ void store_joint(Frag const (&acc)[16], int pixel,
        uint4 const* residual, uint4 const* bias, uint4* out) {
    int c = threadIdx.x & 3;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = j*4+c;
        int i = pixel*16 + col;
        uint4 b = bias[col], s0 = residual[i], s1 = residual[i+W*16];
        uint4 o0,o1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            Frag z = acc[j*4+k];
            float2 f = f2(reinterpret_cast<u32 const*>(&b)[k]);
            float2 p = f2(reinterpret_cast<u32 const*>(&s0)[k]);
            float2 r = f2(reinterpret_cast<u32 const*>(&s1)[k]);
            // Joint adds (bias + rounded Add128 residual) to the FP32 product.
            z.x += (f.x+p.x); z.y += (f.y+p.y);
            z.z += (f.x+r.x); z.w += (f.y+r.y);
            reinterpret_cast<u32*>(&o0)[k] = h2(z.x,z.y);
            reinterpret_cast<u32*>(&o1)[k] = h2(z.z,z.w);
        }
        out[i] = o0;
        out[i+W*16] = o1;
    }
}

// Each warp owns 2 rows x 8 columns. Only the mapping from local row
// to image pixel changes; neither the per-pixel K traversal nor N changes.
template<int D, bool Probe>
__global__ __launch_bounds__(256,2)
void dw_joint(const __grid_constant__ Taps<D> taps, uint4 const* sw, uint4 const* residual,
               uint4 const* w, uint4 const* bias, uint4 const* packed, uint4* out, uint4* debug_dw) {
    constexpr int SkipK = Layout<D>::SkipK;
    __shared__ Shared sm;
    int base = blockIdx.y*TileH*W + blockIdx.x*TileW;
    stage_skip(sm.skip[0], base, 0, taps.x[0], w);
    stage_skip(sm.skip[1], base, 1, taps.x[0], w);
    Frag acc[16] = {};
    // k+2 is issued only through 4*D-1; the last two iterations drain the ring.
    #pragma unroll 1
    for (int k = 0; k < SkipK; ++k) {
        if (k+2 < SkipK) {
            stage_skip(sm.skip[(k+2)%3], base, k+2, taps.x[(k+2)/4], w);
            wait_groups<2>();
        } else if (k+1 < SkipK) {
            wait_groups<1>();
        } else {
            wait_groups<0>();
        }
        __syncthreads();
        Stage const& s = sm.skip[k%3];
        consume(s.a,s.b,acc);
        __syncthreads();
    }

    // The ring is drained and retired by all warps. Reuse it for the tail.
    int warp = threadIdx.x/32, x = (threadIdx.x%32)/4, c = threadIdx.x%4;
    int pixel = base + (2*warp)*W + x;
    int local = warp*16 + x;
    int halo = (2*warp)*Pitch + x*4 + c;
    Tail& tail = sm.dw;
    stage_dw<D>(tail.buf[0],0,sw,w,packed);
    stage_dw<D>(tail.buf[1],1,sw,w,packed);
    wait_groups<1>();
    __syncthreads();
    #pragma unroll 1
    for (int p = 0; p < DwK; ++p) {
        DwStage& s = tail.buf[p&1];
        Pair z = dw_pair(s.halo + halo,s.filter + c);
        tail.a[slot(local,c)] = z.top;
        tail.a[slot(local+8,c)] = z.bottom;
        if constexpr (Probe) {
            int i = pixel*32 + p*4 + c;
            debug_dw[i] = z.top;
            debug_dw[i+W*32] = z.bottom;
        }
        // Only this warp consumes its 16 rows. B and the halo are CTA-wide.
        __syncwarp();
        consume(tail.a,s.b,acc);
        if (p+1 < DwK) {
            wait_groups<0>();
            __syncthreads();
            if (p+2 < DwK) stage_dw<D>(s,p+2,sw,w,packed);
        }
    }
    store_joint(acc,pixel,residual,bias,out);
}

template<int D>
bool shape(int i, Dims const& d) {
    if (i < 0 || i > Layout<D>::Inputs) return false;
    if (i == D+2) return d.nbDims == 3 && d.d[0] == Layout<D>::Panels
        && d.d[1] == 128 && d.d[2] == 32;
    if (i == D+3) return d.nbDims == 1 && d.d[0] == 128;
    if (i == D+4) return d.nbDims == 3 && d.d[0] == DwK && d.d[1] == 10 && d.d[2] == 32;
    // D is the pre-DW activation; the skips, residual and single output have C=128.
    return d.nbDims == 4 && d.d[0] == 1 && d.d[1] == H && d.d[2] == W
        && d.d[3] == (i == D ? 256 : 128);
}

template<int D, bool Probe>
cudaError_t launch(void const* const* p, void* out, void* debug_dw, cudaStream_t stream) {
    auto v = [p](int i) { return static_cast<uint4 const*>(p[i]); };
    Taps<D> taps;
    for (int i = 0; i < D; ++i) taps.x[i] = v(i);
    dw_joint<D,Probe><<<dim3(W/TileW,H/TileH),256,0,stream>>>(
        taps,v(D),v(D+1),v(D+2),v(D+3),v(D+4),
        static_cast<uint4*>(out),static_cast<uint4*>(debug_dw));
    return cudaPeekAtLastError();
}

template<int D>
class Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    static constexpr int Inputs = Layout<D>::Inputs, Outputs = 1;
    PluginFieldCollection fields{0,nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if(t==PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if(t==PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if(t==PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new(std::nothrow) Plugin<D>; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override {return Layout<D>::Name;}
    char const* getPluginVersion() const noexcept override {return "1";}
    char const* getPluginNamespace() const noexcept override {return "";}
    int32_t getNbOutputs() const noexcept override { return Outputs; }
    int32_t getOutputDataTypes(DataType* o,int no,DataType const* in,int ni) const noexcept override {
        if (!o || !in || no != Outputs || ni != Inputs) return 1;
        o[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int ni,DimsExprs const*,int ns,
                            DimsExprs* out,int no,IExprBuilder&) noexcept override {
        if (!in || !out || ni != Inputs || no != Outputs || ns || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        return 0;
    }
    bool supportsFormatCombination(int p,DynamicPluginTensorDesc const* io,int ni,int no) noexcept override {
        if (!io || ni != Inputs || no != Outputs || p < 0 || p >= ni+no) return false;
        return io[p].desc.type == DataType::kHALF && io[p].desc.format == TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in,int ni,
                            DynamicPluginTensorDesc const* out,int no) noexcept override {
        if (!in || !out || ni != Inputs || no != Outputs) return 1;
        for (int i=0; i<ni; ++i) if (!shape<D>(i,in[i].desc.dims)) return 1;
        for (int i=0; i<no; ++i) if (!shape<D>(ni+i,out[i].desc.dims)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int,DynamicPluginTensorDesc const*,int) const noexcept override {
        return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const* in,int ni,PluginTensorDesc const* out,int no) noexcept override {
        if (!in || !out || ni != Inputs || no != Outputs) return 1;
        for (int i=0; i<ni; ++i) if (!shape<D>(i,in[i].dims)) return 1;
        for (int i=0; i<no; ++i) if (!shape<D>(ni+i,out[i].dims)) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const*,PluginTensorDesc const*,void const* const* p,
                    void* const* y,void*,cudaStream_t stream) noexcept override {
        return launch<D,false>(p,y[0],nullptr,stream) != cudaSuccess;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {return &fields;}
};

template<int D>
class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fields{0,nullptr};
public:
    char const* getPluginName() const noexcept override {return Layout<D>::Name;}
    char const* getPluginVersion() const noexcept override {return "1";}
    char const* getPluginNamespace() const noexcept override {return "";}
    PluginFieldCollection const* getFieldNames() noexcept override {return &fields;}
    IPluginV3* createPlugin(char const*,PluginFieldCollection const*,TensorRTPhase) noexcept override {
        return new(std::nothrow) Plugin<D>;
    }
};

#ifdef SIX_DWJ_PROBE
// Host array of D+5 device pointers in plugin order. A non-null debug_dw
// captures the rounded DW tensor [1,288,288,256]; null runs the TRT kernel.
template<int D>
int probe(void const* const* p, void* out, void* debug_dw, cudaStream_t stream) {
    if (!p || !out) return int(cudaErrorInvalidValue);
    for (int i = 0; i < Layout<D>::Inputs; ++i)
        if (!p[i]) return int(cudaErrorInvalidValue);
    return int(debug_dw ? launch<D,true>(p,out,debug_dw,stream)
                        : launch<D,false>(p,out,nullptr,stream));
}
#endif
} // namespace six_dwjoint

nvinfer1::IPluginCreatorInterface* const* six_group_dense(int32_t& n) noexcept {
    static six_dwjoint::Creator<6> j6;
    static six_dwjoint::Creator<7> j7;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&j6,&j7};
    n = 2;
    return creators;
}
