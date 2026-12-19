#include "rd_plugin_common.h"
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <cstdint>
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

int rd_trt_version() noexcept {
    static int const cached = []() noexcept -> int {
        using VerFn = int32_t (*)();
#if defined(_WIN32)
        char const* const names[] = {"nvinfer_12.dll", "nvinfer_11.dll", "nvinfer_10.dll", "nvinfer.dll"};
        for (char const* name : names) {
            HMODULE h = GetModuleHandleA(name);
            if (!h) continue;
            auto fn = reinterpret_cast<VerFn>(GetProcAddress(h, "getInferLibVersion"));
            if (fn) return static_cast<int>(fn());
        }
#else
        char const* const names[] = {"libnvinfer.so.12", "libnvinfer.so.11", "libnvinfer.so.10", "libnvinfer.so"};
        for (char const* name : names) {
            void* h = dlopen(name, RTLD_NOLOAD | RTLD_LAZY);
            if (!h) continue;
            auto fn = reinterpret_cast<VerFn>(dlsym(h, "getInferLibVersion"));
            dlclose(h);
            if (fn) return static_cast<int>(fn());
        }
        auto fn = reinterpret_cast<VerFn>(dlsym(RTLD_DEFAULT, "getInferLibVersion"));
        if (fn) return static_cast<int>(fn());
#endif
        return 110000;
    }();
    return cached;
}

// Unified TensorRT IPluginV3One creator registry for RelayDual Stage 1.5 + K5 pure-CUDA fleet.
// Exports a single `getCreators` and `setLoggerFinder` symbol for both Windows (.dll) and Linux (.so).
namespace c15_stem80_plugin { nvinfer1::IPluginCreatorInterface* get_creator() noexcept; }
namespace c16_tc_plugin     { nvinfer1::IPluginCreatorInterface* get_creator() noexcept; }
namespace c22_atd           { nvinfer1::IPluginCreatorInterface* get_creator() noexcept; }
namespace c24_iet           { void collect_creators(nvinfer1::IPluginCreatorInterface** dst, int32_t& idx) noexcept; }
namespace c10_bifocal       { void collect_creators(nvinfer1::IPluginCreatorInterface** dst, int32_t& idx) noexcept; }

nvinfer1::IPluginCreatorInterface* const* rd_get_creators_cross_norm(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_celv2_gemm(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_catdiff(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_phasegate(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_refinetail(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_prcross(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_fusegemm(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_spatialffn(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_superffn(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_superblock(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_rmscond(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* rd_get_creators_smoothq(int32_t& nb) noexcept;

namespace {

using CollectorFn = nvinfer1::IPluginCreatorInterface* const* (*)(int32_t&) noexcept;

void append_group(nvinfer1::IPluginCreatorInterface** dst, int32_t& idx, CollectorFn fn) noexcept {
    int32_t n = 0;
    auto* list = fn(n);
    for (int32_t i = 0; i < n; ++i) {
        dst[idx++] = list[i];
    }
}

}  // namespace

namespace {

struct CreatorRegistry {
    nvinfer1::IPluginCreatorInterface* creators[64];
    int32_t count{0};

    CreatorRegistry() noexcept {
        int32_t idx = 0;
        creators[idx++] = c15_stem80_plugin::get_creator();
        creators[idx++] = c16_tc_plugin::get_creator();
        creators[idx++] = c22_atd::get_creator();
        c24_iet::collect_creators(creators, idx);
        c10_bifocal::collect_creators(creators, idx);
        append_group(creators, idx, rd_get_creators_cross_norm);
        append_group(creators, idx, rd_get_creators_celv2_gemm);
        append_group(creators, idx, rd_get_creators_catdiff);
        append_group(creators, idx, rd_get_creators_phasegate);
        append_group(creators, idx, rd_get_creators_refinetail);
        append_group(creators, idx, rd_get_creators_prcross);
        append_group(creators, idx, rd_get_creators_fusegemm);
        append_group(creators, idx, rd_get_creators_spatialffn);
        append_group(creators, idx, rd_get_creators_superffn);
        append_group(creators, idx, rd_get_creators_superblock);
        append_group(creators, idx, rd_get_creators_rmscond);
        append_group(creators, idx, rd_get_creators_smoothq);
        count = idx;
    }
};

}  // namespace

extern "C" RD_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    static CreatorRegistry const reg;
    nb = reg.count;
    return reg.creators;
}

extern "C" RD_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
