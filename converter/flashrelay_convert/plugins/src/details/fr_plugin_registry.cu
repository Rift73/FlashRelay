#include "fr_plugin_common.h"
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <cstdint>
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

int fr_trt_version() noexcept {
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

// Unified TensorRT IPluginV3One creator registry for all FlashRelay pure-CUDA plugins.
// Exports a single `getCreators` and `setLoggerFinder` symbol for both Windows (.dll) and Linux (.so).
namespace fr_stem_pack        { nvinfer1::IPluginCreatorInterface* get_creator() noexcept; }
#include <cstring>
namespace fr_bicubic_output   { nvinfer1::IPluginCreatorInterface* get_creator() noexcept; }
namespace fr_regional_atd     { nvinfer1::IPluginCreatorInterface* get_creator() noexcept; }
namespace fr_tile_routed_attn { void collect_creators(nvinfer1::IPluginCreatorInterface** dst, int32_t& idx) noexcept; }

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_phase_crossing(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_reverse_proj(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_multitap_readout(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_detail_head_gate(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_tail_fusion(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_chart_bridge(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_norm_gemm(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_spatial_ffn(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_fused_ffn(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_transformer_block(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_rms_condition(int32_t& nb) noexcept;
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_smooth_query(int32_t& nb) noexcept;

nvinfer1::IPluginCreatorInterface* const* fr_get_creators_contour(int32_t& nb) noexcept;

namespace {
using CollectorFn = nvinfer1::IPluginCreatorInterface* const* (*)(int32_t&) noexcept;

void append_group(nvinfer1::IPluginCreatorInterface** dst, int32_t& idx, CollectorFn fn) noexcept {
    int32_t n = 0;
    auto* list = fn(n);
    for (int32_t i = 0; i < n; ++i) {
        dst[idx++] = list[i];
    }
}

struct CreatorRegistry {
    nvinfer1::IPluginCreatorInterface* creators[64];
    nvinfer1::IPluginCreatorInterface* allowed[34]{};
    int32_t count{0};

    CreatorRegistry() noexcept {
        int32_t idx = 0;
        creators[idx++] = fr_stem_pack::get_creator();
        creators[idx++] = fr_bicubic_output::get_creator();
        creators[idx++] = fr_regional_atd::get_creator();
        fr_tile_routed_attn::collect_creators(creators, idx);
        append_group(creators, idx, fr_get_creators_phase_crossing);
        append_group(creators, idx, fr_get_creators_reverse_proj);
        append_group(creators, idx, fr_get_creators_multitap_readout);
        append_group(creators, idx, fr_get_creators_detail_head_gate);
        append_group(creators, idx, fr_get_creators_tail_fusion);
        append_group(creators, idx, fr_get_creators_chart_bridge);
        append_group(creators, idx, fr_get_creators_norm_gemm);
        append_group(creators, idx, fr_get_creators_spatial_ffn);
        append_group(creators, idx, fr_get_creators_fused_ffn);
        append_group(creators, idx, fr_get_creators_transformer_block);
        append_group(creators, idx, fr_get_creators_rms_condition);
        append_group(creators, idx, fr_get_creators_smooth_query);
        append_group(creators, idx, fr_get_creators_contour);
        // Only this experiment's 576x576 v3/Loom layout. Do not expose generic
        // standalone operators over kernels which now assume a packed QKV.
        constexpr char const* names[] = {
            "FR316_TransformerAdd",
            "FR4R_TileRoutedBlock",
            "FR316_FfnAdd",
            "FR_PhaseCrossing",
            "FR_RMSCondition",
            "FR_ReverseProjAdd",
            "FR_StemPack",
            "FR_NormGemmPacked",
            "FR_SpatialFFNAddPacked",
            "FR317_Area",
            "FR318_ChartGemm",
            "FR317_MultiTap",
            "FR_TailPackInputs",
            "FR_TailFuseAndHaar",
            "FR319_TransformerExit",
            "FR_DetailHeadPack",
            "FR315_Gate48",
            "FR_BicubicOutput",
            "FR312_SpindleSource",
            "FR312_SpindleOutput",
            "FR312_DetailRead",
            "FR312_InkPrimary",
            "FR312_Residual128",
            "FR312_MixAct",
            "FR312_PhaseBar",
            "FR312_Haar32",
            "FR312_StemGelu",
            "FR312_StemRead0",
            "FR312_StemRead1",
            "FR312_SideUnpack",
            "FR315_Luma48",
            "FR312_ResidualRms",
            "FR312_TailConv",
            "FR316_ScaleConv",
        };
        static_assert(sizeof(names) / sizeof(*names) == sizeof(allowed) / sizeof(*allowed));
        int32_t kept = 0;
        for (auto name : names) {
            nvinfer1::IPluginCreatorV3One* match = nullptr;
            for (int32_t j = 0; j < idx; ++j) {
                auto* op = dynamic_cast<nvinfer1::IPluginCreatorV3One*>(creators[j]);
                if (op && std::strcmp(name, op->getPluginName()) == 0) {
                    if (match) return;
                    match = op;
                }
            }
            if (!match) return; // fail closed: count stays zero
            allowed[kept++] = match;
        }
        count = kept;
    }
};

}  // namespace

extern "C" FR_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb) {
    static CreatorRegistry const reg;
    nb = reg.count;
    return reg.allowed;
}

extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
