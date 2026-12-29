#include "fr_plugin_common.h"
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include "phase48.cuh"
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

// One library for the fixed 576x576 Details graph. Some shared units define
// additional operators whose tensor contract is not part of this graph.
namespace fr_regional_atd { nvinfer1::IPluginCreatorInterface* get_creator() noexcept; }
namespace fr_tile_routed_attn {
void collect_creators(nvinfer1::IPluginCreatorInterface** dst, int32_t& idx) noexcept;
}
using Creator = nvinfer1::IPluginCreatorInterface;
Creator* const* entry_get_creators_transformer_block(int32_t&) noexcept;
Creator* const* fr_get_creators_reverse_proj(int32_t&) noexcept;
Creator* const* fr_get_creators_multitap_readout(int32_t&) noexcept;
Creator* const* fr_get_creators_norm_gemm(int32_t&) noexcept;
Creator* const* fr_get_creators_spatial_ffn(int32_t&) noexcept;
Creator* const* fr_get_creators_fused_ffn(int32_t&) noexcept;
Creator* const* fr_get_creators_transformer_block(int32_t&) noexcept;
Creator* const* fr_get_creators_detail_head_gate(int32_t&) noexcept;
Creator* const* fr_get_creators_contour(int32_t&) noexcept;
Creator* const* six_group_overlap(int32_t&) noexcept;
Creator* const* six_group_add_swiglu(int32_t&) noexcept;
Creator* const* six_group_dense(int32_t&) noexcept;
Creator* const* six_group_conv_gate(int32_t&) noexcept;
Creator* const* six_group_chart(int32_t&) noexcept;
Creator* const* six_group_cross(int32_t&) noexcept;
Creator* const* six_group_stem_cross(int32_t&) noexcept;
Creator* const* six_group_conv_cross(int32_t&) noexcept;
Creator* const* six_group_hr_writer(int32_t&) noexcept;
Creator* const* six_group_hr_prime(int32_t&) noexcept;
Creator* const* six_group_pixel_attention(int32_t&) noexcept;
Creator* const* six_group_tail_attention(int32_t&) noexcept;

namespace {
constexpr char const* names[] = {
    "FR_TransformerBlockAdd",
    "FR_ReverseProjAdd",
    "FR_NormGemmPacked",
    "FR_SpatialFFNAddPacked",
    "FR_RegionalATD",
    "FR_MultiTapReadout",
    "Six_ECA",
    "Six_NormQKV",
    "Six_Overlap32Pair",
    "Six_PreRGB",
    "Six_Add128LNSwiGLU",
    "Six_DWJoint7",
    "Six_DWJoint6",
    "Six_ConvGate",
    "Six_TailPA43",
    "Six_DuoV1",
    "Six_DuoExit",
    "FR312_Residual128",
    "FR312_DetailRead",
    "FR312_StemGelu",
    "FR312_StemRead0",
    "FR312_PhaseBar",
    "Six_MixAct",
    "FR312_Haar32",
    "Six_GeluUnpack",
    "FR4R_TileRoutedBlock",
    "FR316_FfnAdd",
    "FR315_Gate48",
    "Six_Final16Split",
    "Six_ConvChart123",
    "Six_GeluResidual128",
    "Six_CrossB",
    "Six_StemCrossB",
    "Six_ConvCrossB",
    "Six_PlusFuse59",
    "Six_Prime32",
    "Six_PlainPA128",
};
constexpr int32_t count = sizeof(names) / sizeof(names[0]);
struct Registry {
    Creator* exposed[count]{};
    bool valid{true};

    void add(Creator* candidate) noexcept {
        auto* v3 = dynamic_cast<nvinfer1::IPluginCreatorV3One*>(candidate);
        if (!v3) { valid = false; return; }
        for (int32_t i = 0; i < count; ++i) {
            if (std::strcmp(v3->getPluginName(), names[i]) != 0) continue;
            if (exposed[i] || std::strcmp(v3->getPluginVersion(), "1") != 0
                || v3->getPluginNamespace()[0] != '\0') valid = false;
            exposed[i] = v3;
            break;
        }
    }

    Registry() noexcept {
        static six_phase48::Creator split;
        add(&split);
        add(fr_regional_atd::get_creator());
        Creator* routed[16]{};
        int32_t size = 0;
        fr_tile_routed_attn::collect_creators(routed, size);
        for (int32_t i = 0; i < size; ++i) add(routed[i]);
        using Group = Creator* const* (*)(int32_t&) noexcept;
        for (Group group : {
            entry_get_creators_transformer_block,
            fr_get_creators_reverse_proj,
            fr_get_creators_multitap_readout,
            fr_get_creators_norm_gemm,
            fr_get_creators_spatial_ffn,
            fr_get_creators_fused_ffn,
            fr_get_creators_transformer_block,
            fr_get_creators_detail_head_gate,
            fr_get_creators_contour,
            six_group_overlap,
            six_group_add_swiglu,
            six_group_dense,
            six_group_conv_gate,
            six_group_chart,
            six_group_cross,
            six_group_stem_cross,
            six_group_conv_cross,
            six_group_hr_writer,
            six_group_hr_prime,
            six_group_pixel_attention,
            six_group_tail_attention,
        }) {
            size = 0;
            auto entries = group(size);
            for (int32_t i = 0; i < size; ++i) add(entries[i]);
        }
        for (auto* entry : exposed) if (!entry) valid = false;
    }
};
}  // namespace

extern "C" FR_EXPORT Creator* const* getCreators(int32_t& nb) {
    static Registry const registry;
    nb = registry.valid ? count : 0;
    return registry.exposed;
}
extern "C" FR_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder*) {}
