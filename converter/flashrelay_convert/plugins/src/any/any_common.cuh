#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#if defined(_WIN32)
#define FR_ANY_EXPORT __declspec(dllexport)
#define FR_ANY_LAMBDA_INLINE
#else
#define FR_ANY_EXPORT __attribute__((visibility("default")))
#define FR_ANY_LAMBDA_INLINE __attribute__((always_inline))
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace fr_any_v3 {

static inline size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }
static inline int next_pow2(int v) noexcept {
    int p = 16;
    while (p < v && p < (1 << 20)) p <<= 1;
    return p;
}
static inline int query_l2_bytes() noexcept {
    int dev = 0, l2 = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 64 * 1024 * 1024;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) return 64 * 1024 * 1024;
    return l2;
}

__device__ __forceinline__ int fr_mirror_idx_pad(int v, int side, int pad_lo, int pad_hi) {
    if (v < 0) return (side > pad_lo) ? -v : 0;
    if (v >= side) return (side > pad_hi) ? (2 * (side - 1) - v) : (side - 1);
    return v;
}
static inline int mirror_idx_pad_host(int v, int side, int pad_lo, int pad_hi) noexcept {
    if (v < 0) return (side > pad_lo) ? -v : 0;
    if (v >= side) return (side > pad_hi) ? (2 * (side - 1) - v) : (side - 1);
    return v;
}

__device__ __forceinline__ float exact_gelu(float x) {
    float const z = x * 0.7071067811865475f;
    float const az = fabsf(z);
    float const t = 1.0f / fmaf(0.3275911f, az, 1.0f);
    float const poly = t * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    float const e = fmaf(-poly, exp2f(-1.4426950408889634f * az * az), 1.0f);
    return 0.5f * x * (1.0f + copysignf(e, z));
}

template <typename T> __device__ __forceinline__ float act_to_f32(T v);
template <> __device__ __forceinline__ float act_to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float act_to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T f32_to_act(float v);
template <> __device__ __forceinline__ __half f32_to_act<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 f32_to_act<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T> __device__ __forceinline__ float2 u32_to_f2(unsigned u);
template <> __device__ __forceinline__ float2 u32_to_f2<__half>(unsigned u) {
    return __half22float2(*reinterpret_cast<__half2 const*>(&u));
}
template <> __device__ __forceinline__ float2 u32_to_f2<__nv_bfloat16>(unsigned u) {
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&u));
}

template <typename T> __device__ __forceinline__ unsigned f2_to_u32(float a, float b);
template <> __device__ __forceinline__ unsigned f2_to_u32<__half>(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned const*>(&h);
}
template <> __device__ __forceinline__ unsigned f2_to_u32<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned const*>(&h);
}

__device__ __forceinline__ __half2 h2bits(unsigned v) {
    return __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(v)),
        __ushort_as_half(static_cast<unsigned short>(v >> 16)));
}
__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void mma_m16n8k16_f16(
    unsigned& d0, unsigned& d1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned c0, unsigned c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
template <typename T>
__device__ __forceinline__ void mma_m16n8k16_act_f32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3);

template <>
__device__ __forceinline__ void mma_m16n8k16_act_f32<__half>(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3) {
    mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
template <>
__device__ __forceinline__ void mma_m16n8k16_act_f32<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, void const* gmem_ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_16_cg(void* smem_ptr, void const* gmem_ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_16_cg_z(void* smem_ptr, void const* gmem_ptr, int bytes) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm), "l"(gmem_ptr), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ int swz32_v2(int r, int c8) { return c8 ^ ((r >> 1) & 3); }
__device__ __forceinline__ int swz64(int r, int c8)    { return c8 ^ (r & 7); }
__device__ __forceinline__ int swz128(int r, int c8)   { return c8 ^ (r & 7); }
__device__ __forceinline__ uint4 quad_transpose_4x4(unsigned v0, unsigned v1, unsigned v2, unsigned v3, int t) {
    unsigned p0 = (t & 1) ? v0 : v1;
    unsigned q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    unsigned a0 = (t & 1) ? q0 : v0;
    unsigned a1 = (t & 1) ? v1 : q0;
    unsigned p2 = (t & 1) ? v2 : v3;
    unsigned q2 = __shfl_xor_sync(0xffffffffu, p2, 1);
    unsigned b0 = (t & 1) ? q2 : v2;
    unsigned b1 = (t & 1) ? v3 : q2;
    unsigned s0 = (t & 2) ? a0 : b0;
    unsigned r0 = __shfl_xor_sync(0xffffffffu, s0, 2);
    unsigned s1 = (t & 2) ? a1 : b1;
    unsigned r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
    return make_uint4((t & 2) ? r0 : a0, (t & 2) ? r1 : a1, (t & 2) ? b0 : r0, (t & 2) ? b1 : r1);
}
__device__ __forceinline__ unsigned ex2_f16x2(unsigned x) {
    unsigned y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ unsigned max_f16x2(unsigned a, unsigned b) {
    unsigned y; asm("max.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}
__device__ __forceinline__ unsigned sub_f16x2(unsigned a, unsigned b) {
    unsigned y; asm("sub.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}
__device__ __forceinline__ unsigned mul_f16x2(unsigned a, unsigned b) {
    unsigned y; asm("mul.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}

// =========================================================================================
// Fast-Math Kernel Launchers (defined in any_fast_kernels.cu, compiled with --use_fast_math)
// =========================================================================================

bool init_fast_smem_attrs() noexcept;
bool init_strict_smem_attrs() noexcept;

template <typename ActT>
void launch_k1_ln_qkvg(
    ActT const* X_full, float const* ln_w, float const* ln_b,
    __half const* W_qkvg, float const* B_qkvg, __half* QKVG_band,
    int p0_tok, int M_band, cudaStream_t stream) noexcept;

void launch_near_disp(
    int n_near, int nsh, int half_qk,
    __half const* qkvg, __half const* pq, __half const* pk,
    __half* out, int H, int W, int wy0, int nwin, int p0, int o_mask, cudaStream_t stream) noexcept;

void launch_far_disp(
    int nf, int fsh, int half_qk,
    __half const* qkvg, __half const* pq, __half const* pk,
    int4 const* desc, int ntiles, __half* out,
    int H, int W, int p0, int o_mask, cudaStream_t stream) noexcept;

template <typename ActT, bool HAS_IET_FAR>
void launch_k3_proj_ln2_fc1(
    __half const* O_ring, __half const* O_far_iet, __half const* QKVG_full,
    ActT const* X_full, __half const* W_proj, float const* B_proj,
    float const* ln2_w, float const* ln2_b, __half const* W_fc1, float const* B_fc1,
    float const* lng_w, float const* lng_b,
    ActT* Z_inner, __half* A_inner, __half* GN_proj,
    int H, int W, int proj_r0, int M_proj, int inner_off_tok, int M_ffn,
    int o_ring_mask, int n_near, cudaStream_t stream) noexcept;

template <typename ActT>
void launch_k_standalone_ln_fc1(
    ActT const* X_full, float const* ln_w, float const* ln_b,
    __half const* W_fc1, float const* B_fc1, float const* lng_w, float const* lng_b,
    __half* A_inner, __half* GN_proj,
    int proj_r0_tok, int M_proj, int inner_off_tok, int M_ffn, cudaStream_t stream) noexcept;

template <typename ActT>
void launch_k4_spatial_dw_fc2_res(
    __half const* A_inner, __half const* GN_proj, ActT const* Z_inner,
    float const* dw_w, float const* dw_b, __half const* W_fc2, float const* B_fc2,
    ActT* Y_full, int H, int W, int ffn_r0, int ffn_r1, int proj_r0, int proj_r1,
    cudaStream_t stream) noexcept;

template <typename ActT>
void launch_regional_atd(
    ActT const* x_in, ActT const* dk_hat, float const* dv_in, float const* gate_in,
    float const* s_pool_ptr, float const* s_read_ptr, ActT* y_out,
    void* workspace, int H, int W, cudaStream_t stream) noexcept;

template <typename ActT>
void launch_six_dense_add(
    int depth, ActT const* const* taps, ActT const* x_res, ActT const* W_dense,
    float const* B_dense, ActT* out, int M, cudaStream_t stream) noexcept;

void launch_iet_attention(
    int mode, int n_near, int half_qk, int emit_ids,
    __half const* qkvg, __half const* pq_loc, float const* pk_loc, float const* freq,
    int32_t const* ids_in, float const* mass_in,
    __half* o_far, int32_t* ids_out, float* mass_out,
    void* workspace, int H, int W, cudaStream_t stream) noexcept;

template <typename ActT>
void launch_conv3x3_res(
    int mode, ActT const* x, ActT const* w_packed, float const* bias,
    ActT* y, int H, int W, cudaStream_t stream) noexcept;

template <typename ActT>
void launch_multi_tap_readout(
    ActT const* y_state, ActT const* z0, ActT const* h1, ActT const* h2,
    ActT const* u_t, ActT const* h13, ActT const* W_packed,
    ActT* out, int M, float c_u, cudaStream_t stream) noexcept;

}  // namespace fr_any_v3
