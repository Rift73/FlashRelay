#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

#if defined(_WIN32)
#define RD_EXPORT __declspec(dllexport)
#define RD_LAMBDA_INLINE
#else
#define RD_EXPORT __attribute__((visibility("default")))
#define RD_LAMBDA_INLINE __attribute__((always_inline))
#endif

#ifdef __CUDACC__
// Exact deterministic mirror/replicate reflection matching PyTorch `_mirror_pad_bhwc`.
__device__ __forceinline__ int rd_mirror_idx_pad(int v, int side, int pad_lo, int pad_hi) {
    if (v < 0) return (side > pad_lo) ? -v : 0;
    if (v >= side) return (side > pad_hi) ? (2 * (side - 1) - v) : (side - 1);
    return v;
}
#endif

int rd_trt_version() noexcept;

inline bool rd_use_hwc_format() noexcept {
    return rd_trt_version() >= 110000;
}

// Use TensorFormat::kHWC on TensorRT 11+ (matches Myelin native NHWC with zero MoveResh)
// and TensorFormat::kHWC8 on TensorRT 10.x (identical memory layout for multiple-of-8 channels).
template <typename DescT>
inline bool rd_match_nhwc_fmt(int32_t p, DescT const* io, int32_t, bool hwc_mode) noexcept {
    using TF = decltype(io[0].desc.format);
    auto const req = hwc_mode ? (rd_use_hwc_format() ? TF::kHWC : TF::kHWC8) : TF::kLINEAR;
    return io[p].desc.format == req;
}
