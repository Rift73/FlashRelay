// Static SM120 Six+ epilogue. One CTA owns 16 x 8 LR cells (32 x 16 HR).
// Uses the #139 bicubic rounding tree and V3 registration conventions from
// fr_v1_six_20261228/astra_far/epilogue12. No runtime dependency on that DSO.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <new>

namespace plus_fuse {
using namespace nvinfer1;
constexpr int N = 576, TW = 16, TH = 8, Threads = TW * TH;
constexpr int Pitch = TW + 2, Cells = Pitch * (TH + 2);
constexpr int Rows = 48, Padded = Rows * (Threads / 32);
static_assert(N % TW == 0 && N % TH == 0 && Cells <= Padded && Threads == 128);

using u32 = unsigned;
struct Frag { float x,y,z,w; };
__device__ __forceinline__ void mma(uint4 a,u32 b0,u32 b1,Frag& v){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},"
                 "{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
// Converter fr_bicubic_output.cu (2173048a23e5), as compiled in fast17.so.
// Neither a plain four-tap dot nor a single FMA chain has this rounding tree.
// Keep the FTZ mode local to the skip and the terminal FP32 addition.
__device__ __forceinline__ float mul_ftz(float a, float b) {
    float z;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(a), "f"(b));
    return z;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float z;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(a), "f"(b));
    return z;
}
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
    float z;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(z) : "f"(a), "f"(b), "f"(c));
    return z;
}

// Both the horizontal and vertical passes use the same pair of phase filters.
__device__ __forceinline__ float2 phases(float v0, float v1, float v2, float v3, float v4) {
    constexpr float W0=-9.f/256.f, W1=67.f/256.f, W2=225.f/256.f, W3=-27.f/256.f;
    float const first = mul_ftz(v0, -W0);
    float const center = mul_ftz(v2, W2);
    float even = fma_ftz(v1, W1, -first);
    float odd  = fma_ftz(v1, W3, center);
    even = add_ftz(even, center);
    odd  = fma_ftz(v3, W1, odd);
    return make_float2(fma_ftz(v3, W3, even), fma_ftz(v4, W0, odd));
}

// For each source, emit the sixteen reachable output sites per color.
// Two coordinates per axis belong to the local LR cell; one to each
// adjacent cell. The halo makes every destination CTA self-contained.
struct Partial {
    float value[3][4][Padded][4];  // color, neighbor mask, source, phase
};
struct Cubic {
    float lr[3][TH+4][TW+4];
    float2 horiz[3][TH+4][TW];
};
union Scratch {
    Partial partial;
    Cubic cubic;
};
static_assert(sizeof(Scratch) == 36864);

// Each lane owns all four PS phases of one feature channel as two words.
// The same K permutation is used in the offline B pack (see plus_fuse.py).
// Each warp handles three 16-row A tiles and reuses each B fragment 3x.
template<int Groups, int First>
__device__ __forceinline__ void accumulate(
    Frag (&acc)[3][6], uint2 const* __restrict__ src, int const (&pixel)[6],
    uint2 const* __restrict__ weights) {
    int const lane = threadIdx.x & 31;
    int const ch = lane & 3;
    #pragma unroll
    for (int k = 0; k < Groups; ++k) {
        uint2 a[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            a[i] = src[pixel[i] * (4 * Groups) + k * 4 + ch];
            if constexpr (First == 0) {
                // Mask the fourth RGB channel BEFORE MMA, even if it contains NaN.
                if (ch == 3) a[i] = make_uint2(0, 0);
            }
        }
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            uint2 b = weights[((First + k) * 6 + j) * 32 + lane];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                uint2 lo = a[2*i], hi = a[2*i+1];
                mma(make_uint4(lo.x, hi.x, lo.y, hi.y), b.x, b.y, acc[i][j]);
            }
        }
    }
}

__device__ __forceinline__ void project(Partial& sm, int bx, int by,
        uint2 const* rgb, uint2 const* t, uint2 const* proj,
        uint2 const* up, uint2 const* weights) {
    int const lane = threadIdx.x & 31;
    int const row = (threadIdx.x >> 5) * Rows + (lane >> 2);
    int const phase = lane & 3;
    int pixel[6];
    bool valid[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int const r = row + 8*i;
        int const x = bx + r % Pitch - 1, y = by + r / Pitch - 1;
        valid[i] = r < Cells && unsigned(x) < N && unsigned(y) < N;
        // Clamp the load address only; invalid contributions are explicitly zeroed.
        pixel[i] = valid[i] ? y * N + x : 0;
    }
    Frag acc[3][6]{};
    accumulate<1, 0>(acc, rgb, pixel, weights);
    accumulate<2, 1>(acc, t, pixel, weights);
    accumulate<4, 3>(acc, proj, pixel, weights);
    accumulate<8, 7>(acc, up, pixel, weights);

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            Frag f = acc[i][j];
            int const s = row + 16*i, mask = 2 * (j & 1);
            auto& dst = sm.value[j >> 1];
            dst[mask  ][s  ][phase] = valid[2*i  ] ? f.x : 0.f;
            dst[mask+1][s  ][phase] = valid[2*i  ] ? f.y : 0.f;
            dst[mask  ][s+8][phase] = valid[2*i+1] ? f.z : 0.f;
            dst[mask+1][s+8][phase] = valid[2*i+1] ? f.w : 0.f;
        }
    }
}

__global__ __launch_bounds__(Threads, 2)
void plus_fuse59(float const* __restrict__ input, uint2 const* __restrict__ rgb,
        uint2 const* __restrict__ t, uint2 const* __restrict__ proj,
        uint2 const* __restrict__ up, uint2 const* __restrict__ weights,
        float* __restrict__ output) {
    __shared__ Scratch buf;
    __shared__ half corr[3][Threads][4];
    int const tid = threadIdx.x;
    int const bx = blockIdx.x * TW, by = blockIdx.y * TH;
    project(buf.partial, bx, by, rgb, t, proj, up, weights);
    __syncthreads();

    // A four-lane group gathers one pixel. No neighboring CTA is read.
    // Only the COMPLETE FP32 correction is rounded to the FP16 Conv boundary.
    int const ph = tid & 3;
    int const dx = (ph & 1) ? 1 : -1;
    int const dy = (ph & 2) ? Pitch : -Pitch;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int const p = (tid >> 2) + i * (Threads / 4);
        int const r = (1 + p / TW) * Pitch + 1 + p % TW;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            auto& v = buf.partial.value[c];
            float top = v[0][r][ph] + v[1][r+dx][ph];
            float bot = v[2][r+dy][ph] + v[3][r+dy+dx][ph];
            corr[c][p][ph] = __float2half_rn(top + bot);
        }
    }
    __syncthreads();  // Reuse the MMA scratch only after all gathers have finished.
    Cubic& sm = buf.cubic;
    #pragma unroll
    for (int i = tid; i < (TH+4)*(TW+4); i += Threads) {
        int const ly = i / (TW+4), lx = i % (TW+4);
        int const gy = min(N-1, max(0, by + ly - 2));
        int const gx = min(N-1, max(0, bx + lx - 2));
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            sm.lr[c][ly][lx] = input[c*N*N + gy*N + gx];
    }
    __syncthreads();
    #pragma unroll
    for (int i = tid; i < (TH+4)*TW; i += Threads) {
        int const ly = i / TW, lx = i % TW;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float const* v = &sm.lr[c][ly][lx];
            sm.horiz[c][ly][lx] = phases(v[0], v[1], v[2], v[3], v[4]);
        }
    }
    __syncthreads();

    constexpr int HR = 2 * N;
    int const tx = tid % TW, ty = tid / TW, gx = bx + tx, gy = by + ty;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        uint2 residual = rgb[(gy*N+gx)*4+c];
        float2 r0 = __half22float2(*reinterpret_cast<half2 const*>(&residual.x));
        float2 r1 = __half22float2(*reinterpret_cast<half2 const*>(&residual.y));
        auto& d = corr[c][tid];
        float2 v0 = sm.horiz[c][ty  ][tx], v1 = sm.horiz[c][ty+1][tx];
        float2 v2 = sm.horiz[c][ty+2][tx], v3 = sm.horiz[c][ty+3][tx];
        float2 v4 = sm.horiz[c][ty+4][tx];
        float2 l = phases(v0.x, v1.x, v2.x, v3.x, v4.x);
        float2 r = phases(v0.y, v1.y, v2.y, v3.y, v4.y);
        float* dst = output + c*HR*HR + (2*gy)*HR + 2*gx;
        *reinterpret_cast<float2*>(dst) = make_float2(
            __fadd_rn(__fadd_rn(r0.x, __half2float(d[0])), l.x),
            __fadd_rn(__fadd_rn(r0.y, __half2float(d[1])), r.x));
        *reinterpret_cast<float2*>(dst+HR) = make_float2(
            __fadd_rn(__fadd_rn(r1.x, __half2float(d[2])), l.y),
            __fadd_rn(__fadd_rn(r1.y, __half2float(d[3])), r.y));
    }
}

constexpr char kName[] = "Six_PlusFuse59";
constexpr int kInputs = 6;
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
    {DataType::kFLOAT,{1,3,N,N}},
    {DataType::kHALF, {1,N,N,16}},
    {DataType::kHALF, {1,N,N,32}},
    {DataType::kHALF, {1,N,N,64}},
    {DataType::kHALF, {1,N,N,128}},
    {DataType::kHALF, {15,6,32,4}},
    {DataType::kFLOAT,{1,3,2*N,2*N}}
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
        out[0] = DataType::kFLOAT;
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
        plus_fuse59<<<dim3(N/TW,N/TH),Threads,0,s>>>(
            static_cast<float const*>(in[0]), static_cast<uint2 const*>(in[1]),
            static_cast<uint2 const*>(in[2]), static_cast<uint2 const*>(in[3]),
            static_cast<uint2 const*>(in[4]), static_cast<uint2 const*>(in[5]),
            static_cast<float*>(out[0]));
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
} // namespace plus_fuse

nvinfer1::IPluginCreatorInterface* const* six_group_hr_writer(int32_t& n) noexcept {
    static plus_fuse::Creator creator;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&creator};
    n=1;
    return creators;
}
