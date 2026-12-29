// Standalone SM120 PA128 for plus.up.6. Reuse the paired 64x128 MMA from the earlier
// Six tail for two consecutive 64-cell panels in logical order, not two PU2 origins.
// Shared helper math is from ../fr_v1_six_20261228/astra_far/pa128/pa128.cuh.
// New gates use plain sigmoid and no factor of two.
#include <NvInfer.h>
#include <new>
#include "pa128.cuh"
namespace six_gate128 {
using namespace nvinfer1;
using fr_pa128_detail::stage;
using fr_pa128_detail::matrix;
using fr_pa128_detail::swizzle;
using fr_pa128_detail::mma;
using fr_pa128_detail::unpack;
__device__ __forceinline__ float gate(float x, float dot, float bias) {
    float z = __half2float(__float2half_rn(__fadd_rn(dot,bias)));
    float d = __fadd_rn(1.f, expf(z < -18.f ? 18.f : -z));
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    float g = __fmaf_rn(r, __fmaf_rn(-d, r, 1.f), r);
    return x * __half2float(__float2half_rn(g));
}

template<bool Bottom>
__device__ __forceinline__ unsigned gate_pair(unsigned x, unsigned b, float4 d) {
    float2 const v = unpack(x), bias = unpack(b);
    float const lo = gate(v.x, Bottom ? d.z : d.x, bias.x);
    float const hi = gate(v.y, Bottom ? d.w : d.y, bias.y);
    __half2_raw const y = __floats2half2_rn(lo, hi);
    return static_cast<unsigned>(y.x) | (static_cast<unsigned>(y.y) << 16);
}

template<bool Bottom>
__device__ __forceinline__ uint4 gate_vector(uint4 v, uint4 bias, float4 const (&d)[4]) {
    return make_uint4(gate_pair<Bottom>(v.x, bias.x, d[0]),
                      gate_pair<Bottom>(v.y, bias.y, d[1]),
                      gate_pair<Bottom>(v.z, bias.z, d[2]),
                      gate_pair<Bottom>(v.w, bias.w, d[3]));
}


// One CTA owns 128 pixels (two contiguous 64-cell panels). Each warp computes
// a 32x32 tile, reusing both operands across two 16-row/column panels.
static __global__ __launch_bounds__(256, 2)
void gate128(half const* __restrict__ body, half const* __restrict__ side,
              half const* __restrict__ W, half const* __restrict__ b,
              half* __restrict__ out0, half* __restrict__ out1) {
    __shared__ uint4 sx[64][16];
    __shared__ uint4 sw[128][16];
    int const tile = blockIdx.x * 128;
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const m = (warp >> 2) * 32, n = (warp & 3) * 32;
    int const row = m + (lane >> 2), vec = (n >> 3) + (lane & 3);

    stage<64>(sx, body + tile * 128);
    stage<128>(sw, W);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    uint4 const bias = reinterpret_cast<uint4 const*>(b)[vec];

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        float4 acc[2][4] = {};
        int const r = lane & 15;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int const col = swizzle(r, k * 2 + (lane >> 4));
            uint4 const a0 = matrix(&sx[m + r][col]);
            uint4 const a1 = matrix(&sx[m + r + 16][col]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 const w = matrix(&sw[n + j * 16 + r][col]);
                mma(a0, w.x, w.z, acc[0][j * 2]);
                mma(a1, w.x, w.z, acc[1][j * 2]);
                mma(a0, w.y, w.w, acc[0][j * 2 + 1]);
                mma(a1, w.y, w.w, acc[1][j * 2 + 1]);
            }
        }

        // Save the four multiplicands before reusing sx. No warp may start
        // the side copy until all body ldmatrix and gate reads have finished.
        int const c = swizzle(row, vec);
        uint4 const x0 = sx[row][c],      x1 = sx[row + 8][c];
        uint4 const x2 = sx[row + 16][c], x3 = sx[row + 24][c];
        if (pass == 0) {
            __syncthreads();
            stage<64>(sx, side + tile * 128);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        // Weight rows p[8*j + 2*t + u] = 8*t + 2*j + u within each
        // 32-channel group, so lane t stores all four pairs in one vector.
        auto* dst = reinterpret_cast<uint4*>(pass == 0 ? out0 : out1)
                  + (tile + row) * 16 + vec;
        dst[ 0 * 16] = gate_vector<false>(x0, bias, acc[0]);
        dst[ 8 * 16] = gate_vector<true >(x1, bias, acc[0]);
        dst[16 * 16] = gate_vector<false>(x2, bias, acc[1]);
        dst[24 * 16] = gate_vector<true >(x3, bias, acc[1]);
    }
}


constexpr char kName[] = "Six_PlainPA128";
constexpr int kInputs = 3;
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
    {DataType::kHALF, {1,576,576,128}},
    {DataType::kHALF, {128,128,0,0}, 2},
    {DataType::kHALF, {128,0,0,0}, 1},
    {DataType::kHALF, {1,576,576,128}}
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
        auto const* x=static_cast<half const*>(in[0]);auto* y=static_cast<half*>(out[0]);
        gate128<<<576*576/128,256,0,s>>>(x,x+64*128,static_cast<half const*>(in[1]),static_cast<half const*>(in[2]),y,y+64*128);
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
} // namespace six_gate128

nvinfer1::IPluginCreatorInterface* const* six_group_pixel_attention(int32_t& n) noexcept {
    static six_gate128::Creator creator;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&creator};
    n=1;
    return creators;
}
