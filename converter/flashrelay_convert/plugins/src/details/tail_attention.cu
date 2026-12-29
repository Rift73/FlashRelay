// Six_TailPA43: static B1 SM120 producer fusion for the dualpa36 tail.
// One CTA computes 8x16 packed pixels and gates both independent origins.
// Inputs (all FP16, LINEAR, in order):
//   X [1,288,288,128], tail W [36,128,32], tail b [128],
//   projected side [1,288,288,128], PA W [128,128], PA b [128].
// Outputs: gated body, gated side, both [1,288,288,128]. No shift here.
// Use the original truck + pax packs. Compile without --use_fast_math.
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <new>

namespace six_tailpa43 {
using namespace nvinfer1;
using u32 = unsigned;
constexpr int N = 288;
constexpr int Threads = 256;

struct ConvTile {
    uint4 patch[2][180][4];
    uint4 weights[3][128][4];
    u32 bias[64];
};
struct PaTile {
    uint4 sx[64][16];
    uint4 sw[128][16];
};
union alignas(16) Shared {
    ConvTile conv;
    PaTile pa;
};
static_assert(sizeof(ConvTile) == 47872 && sizeof(Shared) == 49152);

__device__ __forceinline__ void copy16(void* dst, void const* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<u32>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}
__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template<int Keep>
__device__ __forceinline__ void wait_groups() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Keep) : "memory");
}
__device__ __forceinline__ uint4 matrix(void const* ptr) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(static_cast<u32>(__cvta_generic_to_shared(ptr))) : "memory");
    return v;
}

// Conv: FP16 accumulation, then a separate FP16 bias add, not a bias seed.
__device__ __forceinline__ void conv_mma(uint4 a, u32 b0, u32 b1, u32 (&d)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// PA: same operand permutation, FP32 MMA, expf/reciprocal and FP16 rounding
// as astra_far/pa128/pa128.cuh. No early narrowing of logits or sigmoid.
__device__ __forceinline__ int swizzle(int row, int vec) {
    // The eight rows of an ldmatrix octet touch distinct 16-byte bank
    // groups. Adjacent rows also select opposite halves for 4-vector reads.
    return vec ^ (((row & 1) << 2) | ((row >> 1) & 3));
}

__device__ __forceinline__ void mma(uint4 a, unsigned b0, unsigned b1, float4& d) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float2 unpack(unsigned u) {
    __half2_raw const h{static_cast<unsigned short>(u), static_cast<unsigned short>(u >> 16)};
    return __half22float2(__half2(h));
}

__device__ __forceinline__ float gate(float x, float dot, float bias) {
    float const z = __fadd_rn(dot, bias);
    float const sig = __frcp_rn(__fadd_rn(1.0f, expf(-z)));
    return (2.0f * x) * sig;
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

// Specialization of mix/fr_spindle.cu truck<8,3,true,2,false>. Same input
// zero-fill, patch ping-pong and 3-slot weight ring. One warp owns 32x64.
using ConvHalf = u32[8][2];
__device__ __forceinline__ void tail_conv(ConvTile& sm, ConvHalf (&z)[2],
        half const* x, half const* w, half const* b, int x0, int y0) {
    int const t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int const wm = warp >> 1, wn = warp & 1;
    auto input = [&](int g) {
        #pragma unroll
        for (int j=0; j<3; ++j) {
            int const r = t/4 + j*64, c = t&3;
            if (r >= 180) continue;
            int const ix = x0 + r%18 - 1, iy = y0 + r/18 - 1;
            bool const valid = (unsigned)ix < N && (unsigned)iy < N;
            int const p = valid ? iy*N + ix : 0;
            auto* dst = &sm.patch[g&1][r][c ^ ((r>>1)&3)];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(static_cast<u32>(__cvta_generic_to_shared(dst))),
                            "l"(x + p*128 + g*32 + c*8), "r"(valid ? 16 : 0) : "memory");
        }
    };
    auto weight = [&](int g, int tap) {
        #pragma unroll
        for (int j=0; j<2; ++j) {
            int const r = t/4 + j*64, c = t&3;
            copy16(&sm.weights[tap%3][r][c ^ ((r>>1)&3)],
                   w + ((g*9+tap)*128+r)*32 + c*8);
        }
    };
    if (t < 16) copy16(sm.bias+4*t, b+8*t);
    input(0);
    weight(0,0); commit();
    weight(0,1); commit();
    #pragma unroll 1
    for (int g=0; g<4; ++g) {
        #pragma unroll
        for (int s=0; s<9; ++s) {
            wait_groups<1>();
            __syncthreads();
            if (s+2 < 9) weight(g,s+2);
            else if (g < 3) weight(g+1,s+2-9);
            if (s == 4 && g < 3) input(g+1);
            commit();

            #pragma unroll
            for (int k=0; k<2; ++k) {
                uint4 a[2];
                #pragma unroll
                for (int m=0; m<2; ++m) {
                    int const r = (wm*2+m+s/3)*18 + (lane&15) + s%3;
                    int const c = (k*2+(lane>>4)) ^ ((r>>1)&3);
                    a[m] = matrix(&sm.patch[g&1][r][c]);
                }
                #pragma unroll
                for (int n=0; n<4; ++n) {
                    int const r = wn*64 + n*16 + (lane&7) + (lane>>4)*8;
                    int const c = (k*2+((lane>>3)&1)) ^ ((r>>1)&3);
                    uint4 const v = matrix(&sm.weights[s%3][r][c]);
                    #pragma unroll
                    for (int m=0; m<2; ++m) {
                        conv_mma(a[m], v.x, v.y, z[m][2*n]);
                        conv_mma(a[m], v.z, v.w, z[m][2*n+1]);
                    }
                }
            }
        }
    }
    wait_groups<0>();
    // Bias was committed with patch 0 and visible since the first wait/barrier.
    // n is now an N8 index; both spatial rows of a fragment use the same pair.
    #pragma unroll
    for (int n=0; n<8; ++n) {
        u32 const bb = sm.bias[wn*32+n*4+(lane&3)];
        #pragma unroll
        for (int m=0; m<2; ++m) {
            #pragma unroll
            for (int j=0; j<2; ++j)
                asm("add.rn.f16x2 %0, %0, %1;" : "+r"(z[m][n][j]) : "r"(bb));
        }
    }
}


// Compact each convolution parity into a 64-row PA tile. Matrix 0/1 in a
// store cover the low/high 8 pixels of the first N8, 2/3 the next N8.
__device__ __forceinline__ void store_body(PaTile& sm, ConvHalf const& z) {
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const row = (warp >> 1)*16 + (lane & 15);
    #pragma unroll
    for (int n=0; n<4; ++n) {
        int const vec = (warp & 1)*8 + n*2 + (lane >> 4);
        u32 const addr = static_cast<u32>(__cvta_generic_to_shared(&sm.sx[row][swizzle(row,vec)]));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(addr), "r"(z[2*n][0]), "r"(z[2*n][1]),
                        "r"(z[2*n+1][0]), "r"(z[2*n+1][1]) : "memory");
    }
}

__device__ __forceinline__ void stage_weights(PaTile& sm, half const* w) {
    int const t = threadIdx.x, r = t >> 4, c = swizzle(r,t & 15);
    #pragma unroll
    for (int i=0; i<8; ++i)
        copy16(&sm.sw[r+i*16][c], w + (t+i*256)*8);
    commit();
}
__device__ __forceinline__ void stage_side(PaTile& sm, half const* side, int base, int parity) {
    int const t = threadIdx.x, r = t >> 4, v = t & 15, c = swizzle(r,v);
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int const pixel = base + (2*i+parity)*N + r;
        copy16(&sm.sx[r+i*16][c], side + pixel*128 + v*8);
    }
    commit();
}

struct GateFrag {
    float4 acc[2][4];
    uint4 x[4];
};

__device__ __forceinline__ void project(PaTile const& sm, GateFrag& f) {
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const m = (warp >> 2)*32, n = (warp & 3)*32;
    int const row = m + (lane >> 2), vec = (n >> 3) + (lane & 3);
    int const r = lane & 15;
    #pragma unroll
    for (int k=0; k<8; ++k) {
        int const col = swizzle(r, k*2 + (lane >> 4));
        uint4 const a0 = matrix(&sm.sx[m + r][col]);
        uint4 const a1 = matrix(&sm.sx[m + r + 16][col]);
        #pragma unroll
        for (int j=0; j<2; ++j) {
            uint4 const w = matrix(&sm.sw[n + j*16 + r][col]);
            mma(a0, w.x, w.z, f.acc[0][j*2]);
            mma(a1, w.x, w.z, f.acc[1][j*2]);
            mma(a0, w.y, w.w, f.acc[0][j*2+1]);
            mma(a1, w.y, w.w, f.acc[1][j*2+1]);
        }
    }
    // Capture all four gate multiplicands before sx changes ownership.
    int const c = swizzle(row,vec);
    f.x[0] = sm.sx[row][c];
    f.x[1] = sm.sx[row+8][c];
    f.x[2] = sm.sx[row+16][c];
    f.x[3] = sm.sx[row+24][c];
}

__device__ __forceinline__ void write_pa(GateFrag const& f, uint4 bias,
        half* output, int base, int parity) {
    int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int const vec = (warp & 3)*4 + (lane & 3);
    int const pixel = base + ((warp >> 2)*4+parity)*N + (lane >> 2);
    auto* dst = reinterpret_cast<uint4*>(output) + pixel*16 + vec;
    // Advancing 16 compact pixels skips one real row of the opposite parity.
    dst[0]          = gate_vector<false>(f.x[0], bias, f.acc[0]);
    dst[8*16]       = gate_vector<true >(f.x[1], bias, f.acc[0]);
    dst[2*N*16]     = gate_vector<false>(f.x[2], bias, f.acc[1]);
    dst[(2*N+8)*16] = gate_vector<true >(f.x[3], bias, f.acc[1]);
}

__global__ __launch_bounds__(Threads,2)
void tail_pa43(half const* __restrict__ x, half const* __restrict__ wc,
               half const* __restrict__ bc, half const* __restrict__ side,
               half const* __restrict__ wp, half const* __restrict__ bp,
               half* __restrict__ body_out, half* __restrict__ side_out) {
    __shared__ Shared sm;
    int const x0 = blockIdx.x*16, y0 = blockIdx.y*8, base = y0*N + x0;
    ConvHalf z[2] = {};
    tail_conv(sm.conv, z, x, wc, bc, x0, y0);
    __syncthreads();  // All patch/weight/bias reads complete; reuse the arena.

    stage_weights(sm.pa, wp);
    store_body(sm.pa, z[0]);
    int const vec = ((threadIdx.x >> 5) & 3)*4 + (threadIdx.x & 3);
    uint4 const bias = reinterpret_cast<uint4 const*>(bp)[vec];
    wait_groups<0>();
    __syncthreads();
    {
        // Only 16 packed words/thread of conv output survive this projection.
        GateFrag f{};
        project(sm.pa, f);
        __syncthreads();
        store_body(sm.pa, z[1]);
        write_pa(f, bias, body_out, base, 0);
    }

    // Body odd -> side even -> side odd. Each side prefetch can overlap
    // the preceding sigmoid/stores. The PA matrix stays resident throughout.
    #pragma unroll 1
    for (int pass=1; pass<4; ++pass) {
        wait_groups<0>();
        __syncthreads();
        GateFrag f{};
        project(sm.pa, f);
        if (pass < 3) {
            __syncthreads();
            stage_side(sm.pa, side, base, (pass+1)&1);
        }
        write_pa(f, bias, pass == 1 ? body_out : side_out, base, pass&1);
    }
}

// TensorRT 11: one static, stateless V3 creator in its own plugin library.
constexpr char kName[] = "Six_TailPA43";
constexpr int kInputs = 6;
struct Shape {
    int rank;
    int d[4];
    bool match(PluginTensorDesc const& x) const noexcept {
        if (x.type != DataType::kHALF || x.format != TensorFormat::kLINEAR ||
            x.dims.nbDims != rank) return false;
        for (int k=0; k<rank; ++k) if (x.dims.d[k] != d[k]) return false;
        return true;
    }
};
constexpr Shape image{4, {1,N,N,128}};
constexpr Shape slots[kInputs] = {
    image, {3,{36,128,32}}, {1,{128}}, image, {2,{128,128}}, {1,{128}}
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
    int32_t getNbOutputs() const noexcept override { return 2; }

    int32_t getOutputDataTypes(DataType* out,int32_t no,DataType const* in,int32_t ni) const noexcept override {
        if(!in || !out || no!=getNbOutputs() || ni!=kInputs) return 1;
        out[0] = out[1] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
                            DimsExprs* out,int32_t no,IExprBuilder&) noexcept override {
        if(!in || !out || ni!=kInputs || no!=getNbOutputs() || ns!=0) return 1;
        out[0] = out[1] = in[0];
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
        return image.match(out[0].desc) && image.match(out[1].desc) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int32_t,
                            DynamicPluginTensorDesc const*,int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,
                          PluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=kInputs || no!=getNbOutputs()) return 1;
        for(int p=0;p<ni;++p) if(!slots[p].match(in[p])) return 1;
        return image.match(out[0]) && image.match(out[1]) ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* d,PluginTensorDesc const* od,void const* const* in,
                    void* const* out,void*,cudaStream_t s) noexcept override {
        if(!out || !in || onShapeChange(d,kInputs,od,getNbOutputs())) return 1;
        // All global copies and stores are 16 bytes. TRT owns distinct outputs.
        for(int p=0; p<kInputs; ++p)
            if(!in[p] || (reinterpret_cast<std::uintptr_t>(in[p]) & 15)) return 1;
        for(int p=0; p<getNbOutputs(); ++p)
            if(!out[p] || (reinterpret_cast<std::uintptr_t>(out[p]) & 15)) return 1;
        if(out[0] == out[1]) return 1;
        tail_pa43<<<dim3(N/16,N/8),Threads,0,s>>>(
            static_cast<half const*>(in[0]), static_cast<half const*>(in[1]),
            static_cast<half const*>(in[2]), static_cast<half const*>(in[3]),
            static_cast<half const*>(in[4]), static_cast<half const*>(in[5]),
            static_cast<half*>(out[0]), static_cast<half*>(out[1]));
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
} // namespace six_tailpa43


nvinfer1::IPluginCreatorInterface* const* six_group_tail_attention(int32_t& n) noexcept {
    static six_tailpa43::Creator creator;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&creator};
    n=1;
    return creators;
}
