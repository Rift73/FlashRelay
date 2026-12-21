#include "fr_plugin_common.h"
// Multi-Arch (SM75..SM120) Fused Multi-Tap Residual Difference Readout TRT IPluginV3 (FR_MultiTapReadout)
// Eliminates 85-170 MB cat_d intermediate + both Myelin Reshape copies with exact FP16-rounded diff math!
// Inputs:
//   0: y_state [1, H2, W2, 128] FP16
//   1: z0      [1, H2, W2, 128] FP16
//   2: h1      [1, H2, W2, 128] FP16
//   3: h2      [1, H2, W2, 128] FP16
//   4: u       [1, H2, W2, 128] FP16
//   5: w_all   [N_TERMS, 128, 128] FP16 (row-major [N_TERMS, N_out=128, K_in=128] = each W_k^T!)
//   6 (if n_extra >= 1): du1 [1, H2, W2, 128] FP16
//   7 (if n_extra >= 2): du2 [1, H2, W2, 128] FP16
// Output:
//   0: x5_prime [1, H2, W2, 128] FP16
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <new>

namespace fr_rms_condition {
int launch_rms_cond_fp16(__half const* X, __half* Y, int M, cudaStream_t stream) noexcept;
}  // namespace fr_rms_condition

namespace fr_multitap_readout {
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

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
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

// XOR swizzle for 32-half (64-byte = 4x16B chunks) rows -> zero bank conflicts for ldmatrix & uint4 stores!
__device__ __forceinline__ int swz32(int row, int col8) {
    return col8 ^ (row & 3);
}

__device__ __forceinline__ uint4 sub_h8_fp32_rn(uint4 a, uint4 b) {
    uint4 r;
    __half2 const* pa = reinterpret_cast<__half2 const*>(&a);
    __half2 const* pb = reinterpret_cast<__half2 const*>(&b);
    __half2* pr = reinterpret_cast<__half2*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __half22float2(pa[i]);
        float2 fb = __half22float2(pb[i]);
        pr[i] = __floats2half2_rn(fa.x - fb.x, fa.y - fb.y);
    }
    return r;
}

__device__ __forceinline__ uint4 mix_d1_h8_fp32_rn(uint4 h2, uint4 u, uint4 z0, float delta_a) {
    uint4 r;
    __half2 const* ph2 = reinterpret_cast<__half2 const*>(&h2);
    __half2 const* pu  = reinterpret_cast<__half2 const*>(&u);
    __half2 const* pz  = reinterpret_cast<__half2 const*>(&z0);
    __half2* pr = reinterpret_cast<__half2*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fh = __half22float2(ph2[i]);
        float2 fu = __half22float2(pu[i]);
        float2 fz = __half22float2(pz[i]);
        float vx = 0.5f * (fh.x + fu.x) - fz.x;
        float vy = 0.5f * (fh.y + fu.y) - fz.y;
        if (delta_a != 0.0f) {
            vx = fmaf(delta_a, fu.x - fh.x, vx);
            vy = fmaf(delta_a, fu.y - fh.y, vy);
        }
        pr[i] = __floats2half2_rn(vx, vy);
    }
    return r;
}

template<int N_EXTRA, int SUB_MODE, bool OUT_RMS = false>
__global__ __launch_bounds__(256, 2)
void catdiff_gemm_bm128_bn128_bk32_kernel(
    __half const* __restrict__ y_state,
    __half const* __restrict__ z0,
    __half const* __restrict__ h1,
    __half const* __restrict__ h2,
    __half const* __restrict__ u,
    __half const* __restrict__ w_all, // [2+N_EXTRA, 128, 128] row-major (each [N=128, K=128])
    __half const* __restrict__ du1,
    __half const* __restrict__ du2,
    __half* __restrict__ out,
    int M,
    float delta_a,
    __half* __restrict__ out_rms = nullptr) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int N_TERMS = 2 + N_EXTRA;
    constexpr int K_SLICES = N_TERMS * 4; // 4 slices of BK=32 per 128-ch term

    // Double-buffered SMEM: 2 * (128*32 + 128*32) * 2B = 32,768 B (fits SM75..SM120 with 2 CTAs/SM on SM86+!)
    __shared__ union {
        struct { __half A[2][BM][BK]; __half B[2][BN][BK]; } ab;
        __half epi[BM][BN];
    } sm;
    auto& smA = sm.ab.A;
    auto& smB = sm.ab.B;

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const wm = warp >> 1; // 0..3 -> 32 rows each
    int const wn = warp & 1;  // 0..1 -> 64 cols each
    int const m0 = blockIdx.x * BM;
    if (m0 >= M) return;

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_slice = [&](int ks, int st) FR_LAMBDA_INLINE {
        int const term = ks >> 2;
        int const k_off = (ks & 3) * BK; // 0, 32, 64, 96
        // 256 threads load 512 uint4s of A (128x32) and 512 uint4s of B (128x32)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u4_idx = tid + it * 256;
            int const r = u4_idx >> 2;       // 0..127
            int const c8 = u4_idx & 3;       // 0..3 (8-half chunk in 0..31)
            int const gr = m0 + r;
            uint4 valA = make_uint4(0, 0, 0, 0);
            if (gr < M) {
                size_t const off = static_cast<size_t>(gr) * 128 + k_off + c8 * 8;
                if (term == 0) {
                    uint4 vh1 = *reinterpret_cast<uint4 const*>(h1 + off);
                    uint4 vz0 = *reinterpret_cast<uint4 const*>(z0 + off);
                    valA = sub_h8_fp32_rn(vh1, vz0);
                } else if (term == 1) {
                    uint4 vh2 = *reinterpret_cast<uint4 const*>(h2 + off);
                    uint4 vu  = *reinterpret_cast<uint4 const*>(u  + off);
                    uint4 vz0 = *reinterpret_cast<uint4 const*>(z0 + off);
                    valA = mix_d1_h8_fp32_rn(vh2, vu, vz0, delta_a);
                } else if (term == 2) {
                    if constexpr (N_EXTRA >= 1) {
                        uint4 v1 = *reinterpret_cast<uint4 const*>(du1 + off);
                        if constexpr (SUB_MODE == 1) {
                            uint4 vu = *reinterpret_cast<uint4 const*>(u + off);
                            valA = sub_h8_fp32_rn(v1, vu);
                        } else {
                            valA = v1;
                        }
                    }
                } else {
                    if constexpr (N_EXTRA >= 2) {
                        uint4 v2 = *reinterpret_cast<uint4 const*>(du2 + off);
                        if constexpr (SUB_MODE == 1) {
                            uint4 v1 = *reinterpret_cast<uint4 const*>(du1 + off);
                            valA = sub_h8_fp32_rn(v2, v1);
                        } else {
                            valA = v2;
                        }
                    }
                }
            }
            reinterpret_cast<uint4*>(smA[st][r])[swz32(r, c8)] = valA;

            // Load W_term[n=r, k=k_off + c8*8]
            size_t const woff = (static_cast<size_t>(term) * 128 + r) * 128 + k_off + c8 * 8;
            uint4 valB = *reinterpret_cast<uint4 const*>(w_all + woff);
            reinterpret_cast<uint4*>(smB[st][r])[swz32(r, c8)] = valB;
        }
    };

    auto compute_slice = [&](int st) FR_LAMBDA_INLINE {
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) { // two k=16 steps inside BK=32
            unsigned a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const r = wm * 32 + mi * 16 + (lane & 15);
                int const c8 = kh * 2 + (lane >> 4);
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &smA[st][r][swz32(r, c8) * 8]);
            }
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) { // 4 x 16 = 64 cols per warp
                int const nr = wn * 64 + nj2 * 16 + (lane & 15);
                int const c8 = kh * 2 + (lane >> 4);
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &smB[st][nr][swz32(nr, c8) * 8]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f32(
                        acc[mi][nj2 * 2 + 0][0], acc[mi][nj2 * 2 + 0][1],
                        acc[mi][nj2 * 2 + 0][2], acc[mi][nj2 * 2 + 0][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b0, b2,
                        acc[mi][nj2 * 2 + 0][0], acc[mi][nj2 * 2 + 0][1],
                        acc[mi][nj2 * 2 + 0][2], acc[mi][nj2 * 2 + 0][3]);
                    mma_m16n8k16_f32(
                        acc[mi][nj2 * 2 + 1][0], acc[mi][nj2 * 2 + 1][1],
                        acc[mi][nj2 * 2 + 1][2], acc[mi][nj2 * 2 + 1][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b1, b3,
                        acc[mi][nj2 * 2 + 1][0], acc[mi][nj2 * 2 + 1][1],
                        acc[mi][nj2 * 2 + 1][2], acc[mi][nj2 * 2 + 1][3]);
                }
            }
        }
    };

    load_slice(0, 0);
    __syncthreads();
    for (int ks = 0; ks < K_SLICES; ++ks) {
        int const cur = ks & 1;
        int const nxt = cur ^ 1;
        if (ks + 1 < K_SLICES) {
            load_slice(ks + 1, nxt);
        }
        compute_slice(cur);
        __syncthreads();
    }

    // Coalesced uint4 epilogue via dead sm.epi[128][128] (preserves exact FP32 acc + y_state addition!)
    // Actually keep exact FP32 y_state + acc addition by loading y_state in uint4? Wait: acc is FP32!
    // Wait: storing FP16 acc into sm.epi would round acc before + y_state! Keep EXACT math:
    // Load y_state coalesced into sm.epi[128][128] FIRST, add in FP32, store back into sm.epi, then uint4 st_u4_cs!
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int const u4 = tid + it * 256, r = u4 >> 4, c8 = u4 & 15, gr = m0 + r;
        reinterpret_cast<uint4*>(sm.epi[r])[c8 ^ (r & 7)] = (gr < M) ? ld_u4_cs(y_state + static_cast<size_t>(gr) * 128 + c8 * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    int const r_in_16 = lane >> 2, c_in_8 = (lane & 3) << 1;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int const lr0 = wm * 32 + mi * 16 + r_in_16, lr1 = lr0 + 8;
        int const sw0 = (lr0 & 7) << 3, sw1 = (lr1 & 7) << 3;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int const c0 = wn * 64 + ni * 8 + c_in_8;
            int const p0 = c0 ^ sw0, p1 = c0 ^ sw1;
            float2 const fy0 = __half22float2(*reinterpret_cast<__half2 const*>(&sm.epi[lr0][p0]));
            float2 const fy1 = __half22float2(*reinterpret_cast<__half2 const*>(&sm.epi[lr1][p1]));
            *reinterpret_cast<__half2*>(&sm.epi[lr0][p0]) = __floats2half2_rn(fy0.x + acc[mi][ni][0], fy0.y + acc[mi][ni][1]);
            *reinterpret_cast<__half2*>(&sm.epi[lr1][p1]) = __floats2half2_rn(fy1.x + acc[mi][ni][2], fy1.y + acc[mi][ni][3]);
        }
    }
    __syncthreads();
    #pragma unroll (OUT_RMS ? 1 : 8)
    for (int it = 0; it < 8; ++it) {
        int const u4 = tid + it * 256, r = u4 >> 4, c8 = u4 & 15, gr = m0 + r;
        if (gr >= M) continue;
        uint4 const q = reinterpret_cast<uint4 const*>(sm.epi[r])[c8 ^ (r & 7)];
        size_t const goff = static_cast<size_t>(gr) * 128 + c8 * 8;
        st_u4_cs(out + goff, q);
        if constexpr (OUT_RMS) {
            __half2 const* h2p = reinterpret_cast<__half2 const*>(&q);
            float2 const v0 = __half22float2(h2p[0]);
            float2 const v1 = __half22float2(h2p[1]);
            float2 const v2 = __half22float2(h2p[2]);
            float2 const v3 = __half22float2(h2p[3]);
            float sq = fmaf(v0.x, v0.x, v0.y * v0.y) + fmaf(v1.x, v1.x, v1.y * v1.y)
                     + fmaf(v2.x, v2.x, v2.y * v2.y) + fmaf(v3.x, v3.x, v3.y * v3.y);
            unsigned const hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(hw_mask, sq, off, 16);
            float const inv = rsqrtf(fmaf(sq, 1.0f / 128.0f, 1.0f));
            __half2 const r0 = __floats2half2_rn(v0.x * inv, v0.y * inv);
            __half2 const r1 = __floats2half2_rn(v1.x * inv, v1.y * inv);
            __half2 const r2 = __floats2half2_rn(v2.x * inv, v2.y * inv);
            __half2 const r3 = __floats2half2_rn(v3.x * inv, v3.y * inv);
            uint4 const rq = make_uint4(
                *reinterpret_cast<unsigned const*>(&r0),
                *reinterpret_cast<unsigned const*>(&r1),
                *reinterpret_cast<unsigned const*>(&r2),
                *reinterpret_cast<unsigned const*>(&r3));
            st_u4_cs(out_rms + goff, rq);
        }
    }
}

class CatDiffGemmPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int n_extra_;
    float alpha_u_;
    int sub_mode_;
    int hwc8_;
    int out_rms_;
    PluginField f_[5];
    PluginFieldCollection fc_;
    int nb_out() const noexcept { return out_rms_ ? 2 : 1; }
    void init_fields() {
        f_[0] = {"n_extra", &n_extra_, PluginFieldType::kINT32, 1};
        f_[1] = {"alpha_u", &alpha_u_, PluginFieldType::kFLOAT32, 1};
        f_[2] = {"sub_mode", &sub_mode_, PluginFieldType::kINT32, 1};
        f_[3] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
        f_[4] = {"out_rms", &out_rms_, PluginFieldType::kINT32, 1};
        fc_ = {5, f_};
    }
public:
    CatDiffGemmPlugin(int ne, float au, int sm, int hwc8 = 0, int orms = 0)
        : n_extra_(ne), alpha_u_(au), sub_mode_(sm), hwc8_(hwc8), out_rms_(orms) { init_fields(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) CatDiffGemmPlugin(n_extra_, alpha_u_, sub_mode_, hwc8_, out_rms_); }
    char const* getPluginName() const noexcept override { return "FR_MultiTapReadout"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return nb_out(); }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return (no == nb_out()) ? 0 : 1;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || no != nb_out() || pos < 0 || pos >= ni + no) return false;
        bool const is_act = (pos != 5);
        if (is_act ? !fr_match_nhwc_fmt(pos, io, 0, hwc8_ != 0) : (io[pos].desc.format != TensorFormat::kLINEAR)) return false;
        return io[pos].desc.type == DataType::kHALF;
    }
    int32_t getOutputDataTypes(DataType* dt, int32_t no, DataType const*, int32_t) const noexcept override {
        if (!dt || no != nb_out()) return 1;
        dt[0] = DataType::kHALF;
        if (no == 2) dt[1] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || no != nb_out()) return 1;
        out[0] = in[0];
        if (no == 2) out[1] = in[0];
        return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    int32_t enqueue(PluginTensorDesc const* inDesc, PluginTensorDesc const*, void const* const* in,
                    void* const* out, void*, cudaStream_t stream) noexcept override {
        int const M = static_cast<int>(inDesc[0].dims.d[0] * inDesc[0].dims.d[hwc8_ ? 2 : 1] * inDesc[0].dims.d[hwc8_ ? 3 : 2]);
        float const delta_a = 0.5f * (alpha_u_ - 1.0f);
        dim3 grid((M + 127) / 128, 1, 1);
        auto const* ys = static_cast<__half const*>(in[0]);
        auto const* z0 = static_cast<__half const*>(in[1]);
        auto const* h1 = static_cast<__half const*>(in[2]);
        auto const* h2 = static_cast<__half const*>(in[3]);
        auto const* u  = static_cast<__half const*>(in[4]);
        auto const* w  = static_cast<__half const*>(in[5]);
        auto* o = static_cast<__half*>(out[0]);
        auto* o_rms = out_rms_ ? static_cast<__half*>(out[1]) : nullptr;
        if (n_extra_ == 1 && sub_mode_ == 1 && o_rms != nullptr) {
            auto const* du1 = static_cast<__half const*>(in[6]);
            catdiff_gemm_bm128_bn128_bk32_kernel<1, 1, true><<<grid, 256, 0, stream>>>(ys, z0, h1, h2, u, w, du1, nullptr, o, M, delta_a, o_rms);
            return cudaGetLastError() == cudaSuccess ? 0 : 1;
        }
        if (n_extra_ == 0) {
            catdiff_gemm_bm128_bn128_bk32_kernel<0, 0, false><<<grid, 256, 0, stream>>>(ys, z0, h1, h2, u, w, nullptr, nullptr, o, M, delta_a);
        } else if (n_extra_ == 1) {
            auto const* du1 = static_cast<__half const*>(in[6]);
            if (sub_mode_ == 1) catdiff_gemm_bm128_bn128_bk32_kernel<1, 1, false><<<grid, 256, 0, stream>>>(ys, z0, h1, h2, u, w, du1, nullptr, o, M, delta_a);
            else                catdiff_gemm_bm128_bn128_bk32_kernel<1, 0, false><<<grid, 256, 0, stream>>>(ys, z0, h1, h2, u, w, du1, nullptr, o, M, delta_a);
        } else {
            auto const* du1 = static_cast<__half const*>(in[6]);
            auto const* du2 = static_cast<__half const*>(in[7]);
            if (sub_mode_ == 1) catdiff_gemm_bm128_bn128_bk32_kernel<2, 1, false><<<grid, 256, 0, stream>>>(ys, z0, h1, h2, u, w, du1, du2, o, M, delta_a);
            else                catdiff_gemm_bm128_bn128_bk32_kernel<2, 0, false><<<grid, 256, 0, stream>>>(ys, z0, h1, h2, u, w, du1, du2, o, M, delta_a);
        }
        if (o_rms != nullptr) return fr_rms_condition::launch_rms_cond_fp16(o, o_rms, M, stream);
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class Creator final : public IPluginCreatorV3One {
    PluginField f_[5];
    PluginFieldCollection fc_;
public:
    Creator() {
        f_[0] = {"n_extra", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"alpha_u", nullptr, PluginFieldType::kFLOAT32, 1};
        f_[2] = {"sub_mode", nullptr, PluginFieldType::kINT32, 1};
        f_[3] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
        f_[4] = {"out_rms", nullptr, PluginFieldType::kINT32, 1};
        fc_ = {5, f_};
    }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int ne = 0; float au = 1.0f; int sm = 0; int h = 0; int orms = 0;
        if (fc) {
            for (int i = 0; i < fc->nbFields; ++i) {
                if (!fc->fields[i].data || fc->fields[i].length != 1) continue;
                if (!std::strcmp(fc->fields[i].name, "n_extra")) ne = *static_cast<int const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "alpha_u")) au = *static_cast<float const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "sub_mode")) sm = *static_cast<int const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int const*>(fc->fields[i].data);
                else if (!std::strcmp(fc->fields[i].name, "out_rms")) orms = *static_cast<int const*>(fc->fields[i].data);
            }
        }
        return new (std::nothrow) CatDiffGemmPlugin(ne, au, sm, h, orms);
    }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    char const* getPluginName() const noexcept override { return "FR_MultiTapReadout"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
};
} // namespace fr_multitap_readout

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_multitap_readout(int32_t& count) noexcept {
    static fr_multitap_readout::Creator c1;
    static nvinfer1::IPluginCreatorInterface* const list[] = {&c1};
    count = 1;
    return list;
}

#ifndef FR_UNIFIED_PLUGIN_LIB
extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return fr_get_creators_multitap_readout(nb);
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
