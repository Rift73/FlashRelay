// Pool and gate only. The graph consumes both outputs separately.
#define SIX_CHANNEL_NAMESPACE conv_gate
#include "channel.cuh"
#undef SIX_CHANNEL_NAMESPACE

namespace conv_gate {
namespace convgate97 {
constexpr int W = 288, Threads = 512, Blocks = P / 2;
static_assert(N == W * W && C == 128 && P == 648 && P % 4 == 0 && W % 32 == 0);

// One K32 group at a time. Each strip has 32 output positions + L/R halo.
// Rows have 4, 5, 5, 4 strips, compactly indexed as 0..3,4..8,9..13,14..17.
struct Panels {
    uint4 a[18][34][4];
    uint4 b[3][128][4];
};
struct Shared {
    union {
        Panels ab;
        uint2 tile[256][32];         // 256 pixels, 32 four-channel lanes
        float4 sums[2][8][32];       // two separate pool128 reductions
    };
    uint2 bias[32];
};
static_assert(sizeof(Panels) == 63744 && sizeof(Shared) == 65792);

__device__ __forceinline__ void copy16(void* dst, uint4 const* src, int bytes) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(bytes) : "memory");
}

template<int Row>
__device__ __forceinline__ void load_row(Panels& ab, uint4 const* x, int p, int g, int t) {
    constexpr int first = Row == 0 ? 0 : 5 * Row - 1;
    constexpr int count = Row == 0 || Row == 3 ? 4 : 5;
    constexpr int offset = (Row - 1) * W - (Row == 0 ? 0 : 32);
    int c = t & 3;
    #pragma unroll
    for (int wave = 0; wave < 2; ++wave) {
        int i = (t >> 2) + 128 * wave;
        if (i < count * 34) {
            int strip = i / 34, j = i % 34;
            // A 32-aligned center cannot straddle a row. Check the halo
            // relative to its own center, even when the chunk wraps at x=288.
            int center = p + offset + 32 * strip;
            int dx = j - 1;
            bool ok = unsigned(center) < N && unsigned(center % W + dx) < W;
            int pixel = ok ? center + dx : 0;
            copy16(&ab.a[first + strip][j][c ^ ((j >> 1) & 3)],
                   x + pixel * 16 + g * 4 + c, ok ? 16 : 0);
        }
    }
}

__device__ __forceinline__ void load_weight(Panels& ab, uint4 const* w, int g, int tap, int t) {
    int r = t >> 2, c = t & 3;
    copy16(&ab.b[tap % 3][r][c ^ ((r >> 1) & 3)], w + (g * 9 + tap) * 512 + t, 16);
}

__device__ __forceinline__ uint4 load4(uint4 const* ptr) {
    uint4 v;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}

__global__ __launch_bounds__(Threads, 1)
void conv_pool(uint4 const* __restrict__ x, uint4 const* __restrict__ w,
               uint4 const* __restrict__ b, uint2* __restrict__ z,
               float4* __restrict__ partial) {
    extern __shared__ uint4 pair_mem[];
    Shared& sm = *reinterpret_cast<Shared*>(pair_mem);
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int wm = warp >> 1, wn = warp & 1;
    int q = 4 * (blockIdx.x >> 1) + (blockIdx.x & 1);
    int p = 128 * q;
    if (t < 16) copy16(&sm.bias[t * 2], b + t, 16);
    load_row<0>(sm.ab, x, p, 0, t);
    load_row<1>(sm.ab, x, p, 0, t);
    load_weight(sm.ab, w, 0, 0, t);
    edge::cp_async_commit();
    load_weight(sm.ab, w, 0, 1, t);
    edge::cp_async_commit();

    // Each warp has a 32x64 fragment. Keep Spindle truck's g,tap,k16 order
    // and its FP16 MMA accumulator. The two cohorts share every B panel.
    uint2 acc[2][8] = {};
    #pragma unroll 1
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int s = 0; s < 9; ++s) {
            edge::cp_async_wait<1>();
            __syncthreads();
            // After the barrier no warp is still reading the slot for s-1.
            // B: 3-slot ring, two commits of lead, including group rollover.
            if (s + 2 < 9 || g < 3) load_weight(sm.ab, w, g, s + 2, t);
            // A: row 2 first read at s=3, row 3 at s=6. Last reads of
            // rows 0/1 are s=2/5; only then refill them for the next K32.
            if (s == 0) load_row<2>(sm.ab, x, p, g, t);
            if (s == 3) load_row<3>(sm.ab, x, p, g, t);
            if (s == 4 && g < 3) load_row<0>(sm.ab, x, p, g + 1, t);
            if (s == 6 && g < 3) load_row<1>(sm.ab, x, p, g + 1, t);
            edge::cp_async_commit();

            // Cohort 1 is shifted by 256 = W - 32. Thus its strip index
            // starts at 4 instead of 0; both cohorts use 5*ky + wm.
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint4 a[2];
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int j = m * 16 + (lane & 15) + s % 3;
                    int c = (k * 2 + (lane >> 4)) ^ ((j >> 1) & 3);
                    a[m] = load4(&sm.ab.a[5 * (s / 3) + wm][j][c]);
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int r = wn * 64 + n * 16 + (lane & 7) + (lane >> 4) * 8;
                    int c = (k * 2 + ((lane >> 3) & 1)) ^ ((r >> 1) & 3);
                    uint4 v = load4(&sm.ab.b[s % 3][r][c]);
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        uint2& lo = acc[m][2 * n];
                        uint2& hi = acc[m][2 * n + 1];
                        auto u = a[m];
                        edge::mma_m16n8k16_f16(lo.x, lo.y, u.x, u.y, u.z, u.w, v.x, v.y, lo.x, lo.y);
                        edge::mma_m16n8k16_f16(hi.x, hi.y, u.x, u.y, u.z, u.w, v.z, v.w, hi.x, hi.y);
                    }
                }
            }
        }
    }
    edge::cp_async_wait<0>();
    __syncthreads();   // panels -> tile (bias lives outside the union)
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int r = wm * 32 + m * 16 + (lane & 15);
            int c = (wn * 8 + n * 2 + (lane >> 4)) ^ (r & 7);
            unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&sm.tile[r][2 * c]));
            uint2 lo = acc[m][2 * n], hi = acc[m][2 * n + 1];
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                         :: "r"(addr), "r"(lo.x), "r"(lo.y), "r"(hi.x), "r"(hi.y) : "memory");
        }
    }
    __syncthreads();

    // Exactly pool128: lane owns four adjacent channels, warp w gets
    // w, w+8, ..., w+120. The *same* rounded half bits feed z and the sum.
    int cohort = warp >> 3, local = warp & 7;
    int group = q + 2 * cohort;
    uint2 bias = sm.bias[lane];
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int pixel = 8 * i + local;
        uint2 v = sm.tile[128 * cohort + pixel][lane ^ (2 * local)];
        auto* u = reinterpret_cast<half2*>(&v);
        auto const* h = reinterpret_cast<half2 const*>(&bias);
        u[0] = __hadd2(u[0], h[0]);
        u[1] = __hadd2(u[1], h[1]);
        z[(group * 128 + pixel) * 32 + lane] = v;
        float2 a = __half22float2(u[0]), b2 = __half22float2(u[1]);
        sum.x += a.x; sum.y += a.y; sum.z += b2.x; sum.w += b2.y;
    }
    __syncthreads();   // tile -> sums, both cohorts must finish reading
    sm.sums[cohort][local][lane] = sum;
    __syncthreads();
    if (local == 0) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            float4 v = sm.sums[cohort][i][lane];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        partial[group * 32 + lane] = sum;
    }
}

// Same expression and reduction as six_ops.cu::eca3 (including sigmoid
// from six_base.cuh). Match the original six_ops.cu math compiler flags.
__global__ void eca3(float const *pooled,float const* weight,half* gates){
    __shared__ float mu[130];
    unsigned c=threadIdx.x;
    float sum=0;
    #pragma unroll
    for (int i=0;i<27;++i) sum+=pooled[128*i+c];
    mu[c+1]=sum/float(N);
    if(c==0){mu[0]=0;mu[129]=0;}
    __syncthreads();
    float v=mu[c]*weight[0]+mu[c+1]*weight[1]+mu[c+2]*weight[2];
    gates[c]=__float2half_rn(2.f*sigmoid(v));
}

cudaError_t prepare() {
    return cudaFuncSetAttribute(conv_pool, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(sizeof(Shared)));
}

constexpr char const* PluginName = "Six_ConvGate";
constexpr size_t PoolBytes = size_t(P + 27) * C * sizeof(float);
static_assert(PoolBytes == 345600);

static bool activation(Dims const& d) noexcept {
    return d.nbDims == 4 && d.d[0] == 1 && d.d[1] == W && d.d[2] == W && d.d[3] == C;
}

static bool valid(int i, PluginTensorDesc const& a) noexcept {
    if (a.format != TensorFormat::kLINEAR ||
        a.type != (i == 3 ? DataType::kFLOAT : DataType::kHALF)) return false;
    auto const& d = a.dims;
    switch (i) {
    case 0: case 4: return activation(d); // y, z
    case 1: return d.nbDims == 3 && d.d[0] == 36 && d.d[1] == C && d.d[2] == 32;
    case 2: case 5: return d.nbDims == 1 && d.d[0] == C; // bias, gate
    case 3: return d.nbDims == 1 && d.d[0] == 3;
    default: return false;
    }
}

class ConvGatePlugin final : public IPluginV3, public IPluginV3OneCore,
                             public IPluginV3OneBuild, public IPluginV3OneRuntime {
    PluginFieldCollection fields_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ConvGatePlugin; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return PluginName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t getOutputDataTypes(DataType* o, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!o || !in || ni != 4 || no != 2) return 1;
        o[0] = o[1] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder& eb) noexcept override {
        if (!in || !out || ni != 4 || no != 2 || ns || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        out[1].nbDims = 1;
        out[1].d[0] = eb.constant(C);
        return out[1].d[0] ? 0 : 1;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io,
                                   int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 4 || no != 2 || pos < 0 || pos >= 6) return false;
        auto const& d = io[pos].desc;
        return d.format == TensorFormat::kLINEAR &&
               d.type == (pos == 3 ? DataType::kFLOAT : DataType::kHALF);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || !out || ni != 4 || no != 2) return 1;
        for (int i = 0; i < ni; ++i) if (!valid(i, in[i].desc)) return 1;
        return valid(4, out[0].desc) && valid(5, out[1].desc) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override {
        return PoolBytes;
    }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
                          PluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || !out || ni != 4 || no != 2) return 1;
        for (int i = 0; i < ni; ++i) if (!valid(i, in[i])) return 1;
        if (!valid(4, out[0]) || !valid(5, out[1])) return 1;
        return prepare() == cudaSuccess ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* p,
                    void* const* out, void* temp, cudaStream_t stream) noexcept override {
        if (!p || !out || !temp || !p[0] || !p[1] || !p[2] || !p[3] ||
            !out[0] || !out[1] || out[0] == out[1] || out[0] == p[0] || out[1] == p[0]) return 1;
        auto* sums = static_cast<float*>(temp);
        auto* pooled = sums + P * C;
        conv_pool<<<Blocks, Threads, sizeof(Shared), stream>>>(
            static_cast<uint4 const*>(p[0]), static_cast<uint4 const*>(p[1]),
            static_cast<uint4 const*>(p[2]), static_cast<uint2*>(out[0]),
            reinterpret_cast<float4*>(sums));
        reduce128<<<27, 256, 0, stream>>>(sums, pooled);
        eca3<<<1, 128, 0, stream>>>(pooled, static_cast<float const*>(p[3]), static_cast<half*>(out[1]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fields_; }
};

class ConvGateCreator final : public IPluginCreatorV3One {
    PluginFieldCollection fields_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return PluginName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const*, TensorRTPhase) noexcept override {
        return new (std::nothrow) ConvGatePlugin;
    }
};
} // namespace convgate97
} // namespace conv_gate

nvinfer1::IPluginCreatorInterface* const* six_group_conv_gate(int32_t& n) noexcept {
    static conv_gate::convgate97::ConvGateCreator creator;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&creator};
    n = 1;
    return creators;
}
