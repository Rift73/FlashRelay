#include "rd_plugin_common.h"
// Cycle-10 100% Pure-CUDA Multi-Arch (SM75..SM120) C10CrossNorm_TRT
// Replaces legacy Triton-AOT phaserelay_cross_norm_kernel!
// Math:
//   Inputs: X [1,H,W,128], G [128], OFF [128], W2T_PH [4,32,128] (FP16), B2_PH [4,32] (FP16), S [1,H,W,128]
//   For each (iy, ix):
//     y00 = LN32(X[iy, ix])       -> j00 = y00 @ W2T_PH[3]^T + B2_PH[3]  (32 ch)
//     y01 = LN32(X[iy, ix1])      -> j01 = y01 @ W2T_PH[2]^T + B2_PH[2]  (32 ch)
//     y10 = LN32(X[iy1, ix])      -> j10 = y10 @ W2T_PH[1]^T + B2_PH[1]  (32 ch)
//     y11 = LN32(X[iy1, ix1])     -> j11 = y11 @ W2T_PH[0]^T + B2_PH[0]  (32 ch)
//     j_all[4*c + {0,1,2,3}] = {j00[c], j01[c], j10[c], j11[c]}
//     B_OUT = half(float(S) + float(j_all)), G_OUT = half(GELU(float(B_OUT)))
// Design:
//   - 8x8 spatial tile (9x9 = 81 shared LN inputs, loaded ONCE instead of 4x!)
//   - 8 warps (256 threads): 2 warps per phase (32 rows x 32 cols each!), WMMA/PTX mma.m16n8k16 (SM75 2x m16n8k8)
//   - Zero spill on BOTH SM75 and SM120, ~31 KB SMEM -> 3 CTAs/SM on SM120, 2 CTAs/SM on SM75!
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace c10_cross_norm {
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
__device__ __forceinline__ int swz64(int row, int c8) { return c8 ^ (row & 7); }
__device__ __forceinline__ int jc_swz(int r, int c) { return c ^ ((r & 3) << 1) ^ ((r & 4) << 3); }

template <bool V2_RMS = false>
__global__ __launch_bounds__(256, 2)
void c10_cross_norm_8x8_kernel(
    __half const* __restrict__ X,      // [H, W, 128]
    __half const* __restrict__ G,      // [128]
    __half const* __restrict__ OFF,    // [128]
    __half const* __restrict__ W2T_PH, // [4, 32, 128]
    __half const* __restrict__ B2_PH,  // [4, 32]
    __half const* __restrict__ S,      // [H, W, 128]
    __half* __restrict__ B_OUT,        // [H, W, 128]
    __half* __restrict__ G_OUT,        // [H, W, 128]
    int H, int W) {
    constexpr int TILE = 8, HW9 = 81;
    // SMEM: smY[81][136] = 22,032 B; union { smW[4][32][64] = 16,384 B; smJ[64][128] = 16,384 B; } -> total 38,416 B!
    // Actually: keep smY[81][128] swizzled (20,736 B) + smW[4][32][64] (16,384 B) = 37,120 B -> 2 CTAs/SM SM120, 1 CTA/SM SM75!
    // Even leaner: 2 K-passes with smW[4][32][64] = 16 KB, OR smY[81][128] (20,736 B) + smW[4][32][32] (8,192 B) = 28,928 B -> 3 CTAs/SM SM120, 2 CTAs/SM SM75!
    __shared__ union {
        struct {
            __half smY[HW9][128];     // 20,736 B (swizzled per 64-col half via swz64!)
            __half smW[4][32][32];    //  8,192 B (4 K-slices of 32!)
        } comp;
        __half smJ[64][128];          // 16,384 B (overlaps comp after GEMM!)
    } sm;

    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const y0 = blockIdx.y * TILE, x0 = blockIdx.x * TILE;

    // Step 1: Load 9x9 = 81 inputs and compute exact FP32 LN32 into sm.comp.smY[81][128]
    {
        uint2 const qg = reinterpret_cast<uint2 const*>(G)[lane];
        uint2 const qo = reinterpret_cast<uint2 const*>(OFF)[lane];
        float2 const g0 = __half22float2(*reinterpret_cast<__half2 const*>(&qg.x));
        float2 const g1 = __half22float2(*reinterpret_cast<__half2 const*>(&qg.y));
        float2 const o0 = __half22float2(*reinterpret_cast<__half2 const*>(&qo.x));
        float2 const o1 = __half22float2(*reinterpret_cast<__half2 const*>(&qo.y));
        int const c8_half = (lane >> 1) & 7; // 0..7 in 64-col half? wait: lane 0..15 -> first 64 cols (4 halfs/lane), lane 16..31 -> second 64 cols!
        (void)c8_half;
        #pragma unroll
        for (int idx = warp; idx < HW9; idx += 8) {
            int const hy = idx / 9, hx = idx - hy * 9;
            int const yy = min(y0 + hy, H - 1), xx = min(x0 + hx, W - 1);
            uint2 const qx = __ldg(reinterpret_cast<uint2 const*>(X + static_cast<size_t>(yy * W + xx) * 128) + lane);
            float2 const u = __half22float2(*reinterpret_cast<__half2 const*>(&qx.x));
            float2 const v = __half22float2(*reinterpret_cast<__half2 const*>(&qx.y));
            float s = u.x + u.y + v.x + v.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            float const mean = s * (1.0f / 128.0f);
            float const d0 = u.x - mean, d1 = u.y - mean, d2 = v.x - mean, d3 = v.y - mean;
            float sq = d0*d0 + d1*d1 + d2*d2 + d3*d3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            __half2 const lo = __floats2half2_rn(fmaf(d0 * inv, g0.x, o0.x), fmaf(d1 * inv, g0.y, o0.y));
            __half2 const hi = __floats2half2_rn(fmaf(d2 * inv, g1.x, o1.x), fmaf(d3 * inv, g1.y, o1.y));
            // K3 conflict-free smY XOR swizzle (8-way -> 1-way)
            reinterpret_cast<uint2*>(sm.comp.smY[idx])[lane ^ ((idx & 7) << 1)] =
                make_uint2(*reinterpret_cast<unsigned const*>(&lo), *reinterpret_cast<unsigned const*>(&hi));
        }
    }
    __syncthreads();

    // Step 2: 8 warps compute 4 phases x 64 rows x 32 cols:
    //   ph = warp >> 1 (0..3), rh = warp & 1 (0 -> rows 0..31, 1 -> rows 32..63)
    //   Phase mapping: ph=0 -> (dy=0,dx=0, w_idx=3), ph=1 -> (0,1, w_idx=2), ph=2 -> (1,0, w_idx=1), ph=3 -> (1,1, w_idx=0)
    int const ph = warp >> 1;
    int const rh = warp & 1;
    int const dy = (ph >> 1) & 1, dx = ph & 1;
    int const w_idx = 3 - ph;

    // Each warp holds 2 M-tiles (16 rows each) x 4 N-tiles (8 cols each) in FP16 acc (matching Triton out_dtype=fp16!)
    unsigned acc[2][4][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = 0u;

    // Precompute the 2x16 row indices in smY[81] for ldmatrix!
    int const lane_r = lane & 15;
    int const lane_kh = (lane >> 4) << 3; // 0 or 8 halfs
    int smy_row[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int const r = rh * 32 + mi * 16 + lane_r;
        int const oy = r >> 3, ox = r & 7;
        smy_row[mi] = (oy + dy) * 9 + (ox + dx);
    }

    // 4 K-slices of 32 (4 * 32 * 32 = 4096 halfs = 512 uint4s / 256 threads = 2 uint4s/thread!)
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int const k_off = ks * 32;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u4 = tid + it * 256; // 0..511
            int const p_ld = u4 >> 7;      // 0..3
            int const rem = u4 & 127;
            int const r_w = rem >> 2;      // 0..31
            int const c8 = rem & 3;        // 0..3 (8 halfs each = 32)
            reinterpret_cast<uint4*>(sm.comp.smW[p_ld][r_w])[c8 ^ ((r_w >> 1) & 3)] =
                __ldg(reinterpret_cast<uint4 const*>(W2T_PH + (static_cast<size_t>(p_ld) * 32 + r_w) * 128 + k_off + c8 * 8));
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int const kk = kh * 16;
            unsigned a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const yr = smy_row[mi];
                int const yc = (k_off + kk + lane_kh) ^ ((yr & 7) << 3);
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sm.comp.smY[yr][yc]);
            }
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const wr = nj2 * 16 + lane_r;
                int const wc = (kk + lane_kh) ^ (((wr >> 1) & 3) << 3);
                ldmatrix_x4(b0, b1, b2, b3,
                            &sm.comp.smW[w_idx][wr][wc]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f16(acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b0, b2, acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1]);
                    mma_m16n8k16_f16(acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b1, b3, acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1]);
                }
            }
        }
        __syncthreads();
    }

    // Step 3: Add phase bias and scatter directly into interleaved sm.smJ[64][128] (4*col + ph)!
    int const g_row = lane >> 2;       // 0..7
    int const g_col = (lane & 3) * 2;  // 0,2,4,6
    float b_lo[4], b_hi[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int const c0 = ni * 8 + g_col;
        b_lo[ni] = __half2float(B2_PH[w_idx * 32 + c0]);
        b_hi[ni] = __half2float(B2_PH[w_idx * 32 + c0 + 1]);
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int const r0 = rh * 32 + mi * 16 + g_row;
        int const r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int const c0 = ni * 8 + g_col;
            float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&acc[mi][ni][0]));
            float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&acc[mi][ni][1]));
            sm.smJ[r0][jc_swz(r0, (c0 + 0) * 4 + ph)] = __float2half_rn(f0.x + b_lo[ni]);
            sm.smJ[r0][jc_swz(r0, (c0 + 1) * 4 + ph)] = __float2half_rn(f0.y + b_hi[ni]);
            sm.smJ[r1][jc_swz(r1, (c0 + 0) * 4 + ph)] = __float2half_rn(f1.x + b_lo[ni]);
            sm.smJ[r1][jc_swz(r1, (c0 + 1) * 4 + ph)] = __float2half_rn(f1.y + b_hi[ni]);
        }
    }
    __syncthreads();

    // Step 4: Coalesced S + J -> B_OUT, GELU(B_OUT) -> G_OUT (8 rows per warp!)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int const r = warp + it * 8;
        int const oy = r >> 3, ox = r & 7;
        int const gy = y0 + oy, gx = x0 + ox;
        if (gy >= H || gx >= W) continue;
        size_t const p = static_cast<size_t>(gy) * W + gx;
        int const jlane = lane ^ ((r & 2) >> 1) ^ ((r & 4) << 1);
        uint2 const zj = reinterpret_cast<uint2 const*>(sm.smJ[r])[jlane];
        uint2 const qj = (r & 1) ? make_uint2(zj.y, zj.x) : zj;
        uint2 const qs = ld_u2_cs(reinterpret_cast<uint2 const*>(S + p * 128) + lane);
        float2 const ju = __half22float2(*reinterpret_cast<__half2 const*>(&qj.x));
        float2 const jv = __half22float2(*reinterpret_cast<__half2 const*>(&qj.y));
        float2 const su = __half22float2(*reinterpret_cast<__half2 const*>(&qs.x));
        float2 const sv = __half22float2(*reinterpret_cast<__half2 const*>(&qs.y));
        __half2 const blo = __floats2half2_rn(su.x + ju.x, su.y + ju.y);
        __half2 const bhi = __floats2half2_rn(sv.x + jv.x, sv.y + jv.y);
        st_u2_cs(reinterpret_cast<uint2*>(B_OUT + p * 128) + lane, make_uint2(*reinterpret_cast<unsigned const*>(&blo), *reinterpret_cast<unsigned const*>(&bhi)));
        float2 const bu = __half22float2(blo), bv = __half22float2(bhi);
        float g0 = exact_gelu(bu.x), g1 = exact_gelu(bu.y);
        float g2 = exact_gelu(bv.x), g3 = exact_gelu(bv.y);
        if constexpr (V2_RMS) {
            float sq = fmaf(g0, g0, g1 * g1) + fmaf(g2, g2, g3 * g3);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            float const inv = rsqrtf(1.0f + sq * (1.0f / 128.0f));
            g0 *= inv; g1 *= inv; g2 *= inv; g3 *= inv;
        }
        __half2 const glo = __floats2half2_rn(g0, g1);
        __half2 const ghi = __floats2half2_rn(g2, g3);
        st_u2_cs(reinterpret_cast<uint2*>(G_OUT + p * 128) + lane, make_uint2(*reinterpret_cast<unsigned const*>(&glo), *reinterpret_cast<unsigned const*>(&ghi)));
    }
}

class C10CrossNormPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t hwc8_{0}, v2_rms_{0};
    PluginField f_[2];
    PluginFieldCollection fc_{2, f_};
    void init_f() noexcept {
        f_[0] = {"hwc8", &hwc8_, PluginFieldType::kINT32, 1};
        f_[1] = {"v2_rms", &v2_rms_, PluginFieldType::kINT32, 1};
    }
public:
    explicit C10CrossNormPlugin(int32_t h = 0, int32_t r = 0) : hwc8_(h), v2_rms_(r) { init_f(); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) C10CrossNormPlugin(hwc8_, v2_rms_); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return "C10CrossNorm_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*, int32_t ni) const noexcept override {
        if (!out || no != 2 || ni != 6) return 1; out[0] = out[1] = DataType::kHALF; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns, DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 6 || no != 2 || ns != 0) return 1;
        out[0] = in[5]; out[1] = in[5]; return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io, int32_t ni, int32_t no) noexcept override {
        if (!io || ni != 6 || no != 2 || p < 0 || p >= 8) return false;
        bool const is_act = (p == 0 || p == 5 || p == 6 || p == 7);
        if (is_act ? !rd_match_nhwc_fmt(p, io, 0, hwc8_ != 0) : (io[p].desc.format != TensorFormat::kLINEAR)) return false;
        return io[p].desc.type == DataType::kHALF;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        int const cd = hwc8_ ? 1 : 3;
        return (ni == 6 && no == 2 && in[0].desc.dims.d[cd] == 128 && in[5].desc.dims.d[cd] == 128) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const*, void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int const H = static_cast<int>(in[0].dims.d[hwc8_ ? 2 : 1]), W = static_cast<int>(in[0].dims.d[hwc8_ ? 3 : 2]);
        dim3 grid((W + 7) / 8, (H + 7) / 8, 1);
        if (v2_rms_) {
            c10_cross_norm_8x8_kernel<true><<<grid, 256, 0, stream>>>(
                static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
                static_cast<__half const*>(inputs[4]), static_cast<__half const*>(inputs[5]),
                static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), H, W);
        } else {
            c10_cross_norm_8x8_kernel<false><<<grid, 256, 0, stream>>>(
                static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                static_cast<__half const*>(inputs[2]), static_cast<__half const*>(inputs[3]),
                static_cast<__half const*>(inputs[4]), static_cast<__half const*>(inputs[5]),
                static_cast<__half*>(outputs[0]), static_cast<__half*>(outputs[1]), H, W);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
};

class C10CrossNormCreator final : public IPluginCreatorV3One {
    PluginField f_[2]; PluginFieldCollection fc_{2, f_};
public:
    C10CrossNormCreator() {
        f_[0] = {"hwc8", nullptr, PluginFieldType::kINT32, 1};
        f_[1] = {"v2_rms", nullptr, PluginFieldType::kINT32, 1};
    }
    char const* getPluginName() const noexcept override { return "C10CrossNorm_TRT"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        int32_t h = 0, r = 0;
        if (fc) for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (!std::strcmp(fc->fields[i].name, "hwc8")) h = *static_cast<int32_t const*>(fc->fields[i].data);
            else if (!std::strcmp(fc->fields[i].name, "v2_rms")) r = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        return new (std::nothrow) C10CrossNormPlugin(h, r);
    }
};

static C10CrossNormCreator g_creator;
} // namespace c10_cross_norm

nvinfer1::IPluginCreatorInterface* const* rd_get_creators_cross_norm(int32_t& nb) noexcept {
    static nvinfer1::IPluginCreatorInterface* const cs[] = {&c10_cross_norm::g_creator};
    nb = 1; return cs;
}

#ifndef RD_UNIFIED_PLUGIN_LIB
extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    return rd_get_creators_cross_norm(nb);
}
extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
#endif
