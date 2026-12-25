#include "fr_plugin_common.h"
// Multi-Arch (SM75..SM120) Pure-CUDA Reverse Projection + Residual Add Plugin (FR_ReverseProjAdd)
//   - BM=128, BN=128, BK=32 double-buffered Tensor Core GEMM + coalesced uint4 residual add epilogue
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace fr_reverse_proj {
__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}
__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n" :: "l"(ptr), "r"(v.x), "r"(v.y));
#else
    *reinterpret_cast<uint2*>(ptr) = v;
#endif
}
__device__ __forceinline__ uint4 ld_u4_cs(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<uint4 const*>(ptr));
#endif
}
__device__ __forceinline__ uint2 ld_u2_cs(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<uint2 const*>(ptr));
#endif
}

using namespace nvinfer1;

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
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
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
#else
    unsigned t0, t1;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                 : "=r"(t0), "=r"(t1)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(c0), "r"(c1));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a2), "r"(a3), "r"(b1), "r"(t0), "r"(t1));
#endif
}
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    float t0, t1, t2, t3;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                 : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a2), "r"(a3), "r"(b1), "f"(t0), "f"(t1), "f"(t2), "f"(t3));
#endif
}
__device__ __forceinline__ void cp_async_16(void* smem_ptr, void const* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}
template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ int swz128(int row, int c8) { return (c8 & 8) | ((c8 & 7) ^ (row & 7)); }
__device__ __forceinline__ int swz64(int row, int c8)  { return c8 ^ (row & 7); }
__device__ __forceinline__ int swz32(int row, int c8)  { return c8 ^ (row & 3); }


// =========================================================================
// Reverse projection + residual add kernel: BM=128, BN=128, BK=32 + coalesced uint4 epilogue
// =========================================================================
template<int MODE>
__global__ __launch_bounds__(256, 2)
void reverse_proj_add_kernel(
    __half const* __restrict__ X,
    __half const* __restrict__ W,
    __half const* __restrict__ B,
    __half const* __restrict__ SKIP,
    __half* __restrict__ OUT,
    int M, int W_img) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int K_IN = (MODE == 2) ? 64 : 128;
    constexpr int K_SLICES = K_IN / BK;

    __shared__ union {
        struct { __half A[2][BM][BK]; __half B[2][BN][BK]; } ab;
        __half epi[128][128];
    } sm;

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const wm = warp >> 1, wn = warp & 1;
    int const m0 = blockIdx.x * BM;
    if (m0 >= M) return;

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_slice = [&](int ks, int st) FR_LAMBDA_INLINE {
        int const k_off = ks * BK;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u4 = tid + it * 256;
            int const r = u4 >> 2, c8 = u4 & 3;
            int const gr = MODE==1 && W_img==288 && M==82944 ?
                ((blockIdx.x/18)*8 + (r>>4))*288 + (blockIdx.x%18)*16+(r&15) : m0+r;
            uint4 valA = make_uint4(0, 0, 0, 0);
            if (gr < M) {
                if constexpr (MODE == 0 || MODE == 2) {
                    valA = __ldg(reinterpret_cast<uint4 const*>(X + static_cast<size_t>(gr) * K_IN + k_off + c8 * 8));
                } else if constexpr (MODE == 3) {
                    size_t const off = static_cast<size_t>(gr) * 128 + k_off + c8 * 8;
                    uint4 const vx = __ldg(reinterpret_cast<uint4 const*>(X + off));
                    uint4 const vz = __ldg(reinterpret_cast<uint4 const*>(B + off));
                    __half2 const* px = reinterpret_cast<__half2 const*>(&vx);
                    __half2 const* pz = reinterpret_cast<__half2 const*>(&vz);
                    __half2* pr = reinterpret_cast<__half2*>(&valA);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 fx = __half22float2(px[i]), fz = __half22float2(pz[i]);
                        pr[i] = __floats2half2_rn(fx.x - fz.x, fx.y - fz.y);
                    }
                } else {
                    int const iy = gr / W_img, ix = gr - iy * W_img;
                    int const ch0 = k_off + c8 * 8;
                    auto sample=[&](int sy,int sx) FR_LAMBDA_INLINE {
                        if(sy<0||sx<0)return make_uint4(0,0,0,0);
                        return __ldg(reinterpret_cast<uint4 const*>(X+((sy*W_img+sx)*128+ch0)));
                    };
                    const uint4 a=sample(iy-1,ix-1), b=sample(iy-1,ix);
                    const uint4 c=sample(iy,ix-1), d=sample(iy,ix);
                    valA=make_uint4(__byte_perm(a.y,b.y,0x5432),__byte_perm(c.x,d.x,0x5432),
                                    __byte_perm(a.w,b.w,0x5432),__byte_perm(c.z,d.z,0x5432));
                }
            }
            reinterpret_cast<uint4*>(sm.ab.A[st][r])[swz32(r, c8)] = valA;
            reinterpret_cast<uint4*>(sm.ab.B[st][r])[swz32(r, c8)] =
                __ldg(reinterpret_cast<uint4 const*>(W + static_cast<size_t>(r) * K_IN + k_off + c8 * 8));
        }
    };

    load_slice(0, 0);
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < K_SLICES; ++ks) {
        int const cur = ks & 1, nxt = cur ^ 1;
        if (ks + 1 < K_SLICES) load_slice(ks + 1, nxt);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const r = wm * 32 + mi * 16 + (lane & 15);
                int const c8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], &sm.ab.A[cur][r][swz32(r, c8) * 8]);
            }
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) {
                int const nr = wn * 64 + nj2 * 16 + (lane & 15);
                int const c8 = kh * 2 + (lane >> 4);
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &sm.ab.B[cur][nr][swz32(nr, c8) * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f32(acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1], acc[mi][nj2*2+0][2], acc[mi][nj2*2+0][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b2,
                                     acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1], acc[mi][nj2*2+0][2], acc[mi][nj2*2+0][3]);
                    mma_m16n8k16_f32(acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1], acc[mi][nj2*2+1][2], acc[mi][nj2*2+1][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b1, b3,
                                     acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1], acc[mi][nj2*2+1][2], acc[mi][nj2*2+1][3]);
                }
            }
        }
        if (ks + 1 < K_SLICES) __syncthreads();
    }
    __syncthreads();

    {
        int const c_base = wn * 64 + ((lane & 3) << 1);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const r0 = wm * 32 + mi * 16 + (lane >> 2), r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int const col = c_base + ni * 8;
                float2 b = make_float2(0.f, 0.f);
                if constexpr (MODE != 3) b = __half22float2(__ldg(reinterpret_cast<__half2 const*>(B + col)));
                *reinterpret_cast<__half2*>(&sm.epi[r0][col ^ ((r0 & 7)<<3)]) = __floats2half2_rn(acc[mi][ni][0] + b.x, acc[mi][ni][1] + b.y);
                *reinterpret_cast<__half2*>(&sm.epi[r1][col ^ ((r0 & 7)<<3)]) = __floats2half2_rn(acc[mi][ni][2] + b.x, acc[mi][ni][3] + b.y);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int const u4 = tid + it * 256;
        int const r = u4 >> 4, c8 = u4 & 15;
            int const gr = MODE==1 && W_img==288 && M==82944 ?
                ((blockIdx.x/18)*8 + (r>>4))*288 + (blockIdx.x%18)*16+(r&15) : m0+r;
        if (gr < M) {
            uint4 const pv = reinterpret_cast<uint4 const*>(sm.epi[r])[c8 ^ (r&7)];
            uint4 const sk = ld_u4_cs(reinterpret_cast<uint4 const*>(SKIP + static_cast<size_t>(gr) * 128) + c8);
            __half2 const* ph = reinterpret_cast<__half2 const*>(&pv);
            __half2 const* sh = reinterpret_cast<__half2 const*>(&sk);
            uint4 ov;
            __half2* oh = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fp = __half22float2(ph[i]), fs = __half22float2(sh[i]);
                oh[i] = __floats2half2_rn(fp.x + fs.x, fp.y + fs.y);
            }
            st_u4_cs(reinterpret_cast<uint4*>(OUT + static_cast<size_t>(gr) * 128) + c8, ov);
        }
    }
}

// ---------- IPluginV3 Wrappers ----------

class ProjAddPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t mode_{0}, hwc8_{0};
    PluginField fields_[2]; PluginFieldCollection fc_{2, fields_};
    void init_f() {
        fields_[0] = {"mode", &mode_, PluginFieldType::kINT32, 1};
        fields_[1] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
    }
public:
    explicit ProjAddPlugin(int32_t m, int32_t h = 0) : mode_(m), hwc8_(h) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ProjAddPlugin(mode_, hwc8_); }
    char const* getPluginName() const noexcept override { return "FR_ReverseProjAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override { return 0; }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override {
        bool const is_act = (pos == 0 || pos == 3 || pos == 4);
        if (is_act ? !fr_match_nhwc_fmt(pos, io, 0, hwc8_ != 0) : (io[pos].desc.format != TensorFormat::kLINEAR)) return false;
        return io[pos].desc.type == DataType::kHALF;
    }
    int32_t getOutputDataTypes(DataType* dt, int32_t, DataType const*, int32_t) const noexcept override { dt[0] = DataType::kHALF; return 0; }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t, IExprBuilder& eb) noexcept override {
        out[0] = in[0]; out[0].d[hwc8_ ? 1 : 3] = eb.constant(128); return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 2 : 1]), W_img = static_cast<int>(inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        int const M = H * W_img, grid = (M + 127) / 128;
        auto* X = static_cast<__half const*>(in[0]); auto* W = static_cast<__half const*>(in[1]);
        auto* B = static_cast<__half const*>(in[2]); auto* SK = static_cast<__half const*>(in[3]);
        auto* O = static_cast<__half*>(out[0]);
        if (mode_ == 0)      reverse_proj_add_kernel<0><<<grid, 256, 0, stream>>>(X, W, B, SK, O, M, W_img);
        else if (mode_ == 1) reverse_proj_add_kernel<1><<<grid, 256, 0, stream>>>(X, W, B, SK, O, M, W_img);
        else if (mode_ == 2) reverse_proj_add_kernel<2><<<grid, 256, 0, stream>>>(X, W, B, SK, O, M, W_img);
        else                 reverse_proj_add_kernel<3><<<grid, 256, 0, stream>>>(X, W, B, SK, O, M, W_img);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};


class ProjAddCreator final : public IPluginCreatorV3One {
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
public:
    ProjAddCreator() {
        f_[0] = {"mode", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
    }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t m = 0, h = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "mode")) m = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) ProjAddPlugin(m, h);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "FR_ReverseProjAdd"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
} // namespace fr_reverse_proj


nvinfer1::IPluginCreatorInterface* const* fr_get_creators_reverse_proj(int32_t& count) noexcept {
    static fr_reverse_proj::ProjAddCreator c1;
    static nvinfer1::IPluginCreatorInterface* const list[] = {&c1};
    count = 1;
    return list;
}

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return fr_get_creators_reverse_proj(nb);
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
