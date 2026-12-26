#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

#if defined(_WIN32)
#define FR_EXPORT __declspec(dllexport)
#define FR_LAMBDA_INLINE
#else
#define FR_EXPORT __attribute__((visibility("default")))
#define FR_LAMBDA_INLINE __attribute__((always_inline))
#endif

#ifdef __CUDACC__
// Exact deterministic mirror/replicate reflection matching PyTorch `_mirror_pad_bhwc`.
__device__ __forceinline__ int fr_mirror_idx_pad(int v, int side, int pad_lo, int pad_hi) {
    if (v < 0) return (side > pad_lo) ? -v : 0;
    if (v >= side) return (side > pad_hi) ? (2 * (side - 1) - v) : (side - 1);
    return v;
}
#endif

int fr_trt_version() noexcept;

inline bool fr_use_hwc_format() noexcept {
    return fr_trt_version() >= 110000;
}

// Use TensorFormat::kHWC on TensorRT 11+ (matches Myelin native NHWC with zero reformatting)
// and TensorFormat::kHWC8 on TensorRT 10.x (identical memory layout for multiple-of-8 channels).
template <typename DescT>
inline bool fr_match_nhwc_fmt(int32_t p, DescT const* io, int32_t, bool hwc_mode) noexcept {
    using TF = decltype(io[0].desc.format);
    auto const req = hwc_mode ? (fr_use_hwc_format() ? TF::kHWC : TF::kHWC8) : TF::kLINEAR;
    return io[p].desc.format == req;
}
