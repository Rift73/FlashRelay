# flashrelay-convert

`flashrelay-convert` turns a trained FlashRelay checkpoint (`.safetensors` or `.pth`) into a fast, ready-to-run **NVIDIA TensorRT** engine:

- **TensorRT-only ONNX** (`--onnx`): an intermediate ONNX graph containing FlashRelay's custom fused `FR_*` TensorRT plugin nodes (intended for this tool's engine builder);
- **Self-contained TensorRT engine** (`--engine`): a compiled `.engine` file with FlashRelay's CUDA kernels embedded directly inside it — ready to load in any app using the same TensorRT version with **no external `.dll` or `.so` required**;
- **Both** in a single command (the default).

After every checkpoint build, the converter automatically loads the finished `.engine` in a clean process (without loading any external plugin library), runs it on a seeded test image (including CUDA graph replay), and verifies its output against CPU PyTorch FP32 whenever free RAM and time budget allow (falling back to a finite-output smoke test recorded in the `.json` sidecar if the CPU reference cannot fit) before marking the engine ready.

---

## Requirements

- **OS:** Windows 10/11 (64-bit, Visual C++ 2015–2022 Redistributable) or Linux / WSL2 (`x86_64`, `glibc >= 2.34`).
- **GPU:** NVIDIA RTX 20 series or newer (`SM75+`) with a current NVIDIA driver.
- **Python:** 64-bit Python 3.12, 3.13, or 3.14.
- **No compiler needed:** prebuilt 5-architecture CUDA plugin libraries (`SM75, SM80, SM86, SM89, SM120 + PTX`) for Windows and Linux are bundled. You do not need Visual Studio, GCC, or the CUDA Toolkit to convert models.

---

## Install

### Windows

1. Unpack the repository and open the `converter` folder.
2. Double-click `install venv.bat` and select the TensorRT version matching the app that will load your engines (default `11.4.0.106`; also supports `11.3.0.99` and `11.2.1.2`).
3. Double-click `run.bat` to open a command prompt where `flashrelay-convert` works from any folder.

For non-interactive installation, run `"install venv.bat" 11.4.0.106`.

### Linux / WSL2

```bash
chmod +x install_venv.sh
./install_venv.sh 11.4.0.106
source venv/bin/activate
```

Running the installer again with another version switches the TensorRT version inside the existing `venv`.

> **Note:** A compiled TensorRT `.engine` file is specific to the GPU model and TensorRT version that built it.

---

## Usage

```text
flashrelay-convert model.safetensors --size 576x576
flashrelay-convert model.safetensors --size 576x576 --test photo.png
flashrelay-convert model_576x576.onnx
flashrelay-convert -help
```

### Input size

FlashRelay's fused TensorRT plugins specialize to fixed **`576×576`** input (`1152×1152` output). Passing `--size 576x576` is optional (it is the default).

### All options

| Option | Purpose |
|---|---|
| `<input>` | Raw unfused FlashRelay checkpoint (`.safetensors` or `.pth`) or an `.onnx` file exported by this tool |
| `--onnx` | Write only the TensorRT-only `.onnx` graph |
| `--engine` | Build only the self-contained `.engine` file (omit both flags to write both) |
| `--size WxH` | Fixed input size (default and required: `576x576`) |
| `--state-key KEY` | Dictionary key inside a `.pth` file (default: auto-detects `params_ema`, `params`, `state_dict`, or `model`) |
| `--out FOLDER` | Output folder (default: same folder as `<input>`) |
| `--test IMAGE` | Upscale a `576×576` `IMAGE` with the new engine, save a PNG beside it, and print inference time |
| `--no-verify` | Skip the post-build PyTorch FP32 accuracy check |
| `--overwrite` | Overwrite existing outputs from a previous run |
| `--gpu INDEX` | NVIDIA GPU index (default `0`) |
| `--plugin-lib LIB` | Override the bundled plugin library (`.dll` / `.so`) |
| `--verbose` | Show TensorRT warnings and builder info logs |
| `-h`, `-help`, `--help` | Show full CLI help |

### Output files

Outputs are saved as `<model>_576x576.onnx`, `<model>_576x576_trt<version>.engine`, and `<model>_576x576_trt<version>.json`. Existing files are never overwritten unless `--overwrite` is passed. During verification, the engine is staged as `.engine.unchecked` and both the `.engine` and `.json` sidecar are promoted only after the check succeeds (leaving `.engine.failed` on failure).

---

## Loading an Engine in Your Own App

Each engine writes a matching `.json` sidecar describing its exact I/O contract:

- **Input:** `input_aligned_4`, FP32, NCHW, batch `1`, RGB in `[0, 1]`, shape `1×3×576×576`.
- **Output:** `output`, FP32, NCHW, RGB, shape `1×3×1152×1152`. Clip to `[0, 1]` before converting to 8-bit.
- **Zero external plugin dependencies (trusted engines):** enable embedded host code on your TensorRT runtime (`runtime.engine_host_code_allowed = True` in Python, or `IRuntime::setEngineHostCodeAllowed(true)` in C++) before calling `deserializeCudaEngine` in the matching TensorRT version. Because embedded plugins execute native code, enable this only for engines you trust.
- **Capture CUDA graphs for peak speed:** run one uncaptured warm-up call per execution context, capture one `enqueueV3` / `execute_async_v3` call into a CUDA graph, and replay that graph on every subsequent frame.

---

## Inside the Custom CUDA Plugin Library

All FlashRelay TensorRT plugins live in [`flashrelay_convert/plugins/src/`](flashrelay_convert/plugins/src/) and compile into one unified multi-architecture library (`SM75, SM80, SM86, SM89, SM120 + PTX`) exporting exactly **16** registered `FR_*` TensorRT plugins:

| Source file(s) | Registered TensorRT Op(s) | Role in the network |
|---|---|---|
| `fr_stem_pack.cu` | `FR_StemPack` | Dual-origin `(0,0)` + `(1,1)` stem GELU and 80-ch aligned packing |
| `fr_transformer_block.cu` | `FR_TransformerBlockAdd` | Whole-block fused Transformer block (NormGemm + Bifocal W8/W32 + late-gated FFN) |
| `fr_tile_routed_attn.cu` | `FR_TileRoutedBlock` | Fused NormGemm + 16×16 tile-routed sparse attention (Flash-IET) |
| `fr_fused_ffn.cu` | `FR_FusedFFNAdd` | Late-gated attention projection + `3×3` depthwise spatial-gated FFN for routed blocks |
| `fr_bifocal_attn.cu`, `fr_attn_near_w8.cu`, `fr_attn_near_w8_late.cu`, `fr_attn_far_w32.cu` | *(linked kernels)* | Split-head W8 near + W32 far FlashAttention device kernels |
| `fr_norm_gemm.cu`, `fr_norm_gemm_late.cu` | `FR_NormGemmPacked` | Fused LayerNorm + Tensor Core GEMM (standalone for `side_norm_g4` and linked into blocks) |
| `fr_smooth_query.cu` | *(linked kernel)* | Spatially gated W32 smooth-query blending (`G1.2` far head) |
| `fr_spatial_ffn.cu` | `FR_SpatialFFNAddPacked` | Standalone `3×3` depthwise spatial-gated FFN (`side_ffn_g4`) |
| `fr_phase_crossing.cu`, `fr_reverse_proj.cu` | `FR_PhaseCrossing`, `FR_ReverseProjAdd` | Synchronization bridges between `(0,0)` primary and `(1,1)` companion grids |
| `fr_regional_atd.cu` | `FR_RegionalATD` | Zero-sort 64-slot regional adaptive token dictionary (`G4` exit) |
| `fr_rms_condition.cu` | `FR_RMSCondition` | Affine-free FP32 bounded RMS conditioning |
| `fr_chart_bridge.cu`, `fr_multitap_readout.cu` | `FR_ChartBridge`, `FR_MultiTapReadout` | `G5` full-res feature-chart bridge and 3-tap residual difference readout |
| `fr_contour.cu` *(compiled strict, no `--use_fast_math`)* | `FR_ContourExtend`, `FR_ContourWeave`, `FR_ContourCodes`, `FR_ContourOutput` | Native-lattice contour reconstruction, exact FP32 opponent-chroma transport, and fused 2× FP32 bicubic base skip |
| `fr_plugin_registry.cu`, `fr_plugin_common.h`, `local.map` | — | Unified TensorRT `IPluginV3` 16-creator registry and symbol-visibility map |

### Rebuilding the CUDA plugins (optional)

Rebuilding the full 5-architecture fatbin (`SM75, SM80, SM86, SM89, SM120 + PTX`) requires `nvcc` (CUDA 12.8+ or 13.x), TensorRT 11.x headers (`NvInfer.h`), and GCC (Linux) or an MSVC x64 Developer Command Prompt (Windows):

```bash
python flashrelay_convert/plugins/src/build_plugins.py
```

`build_plugins.py` automatically compiles `fr_contour.cu` without `--use_fast_math` (to preserve exact FP32 `erff`, `tanhf`, and chroma transport precision) and compiles all remaining trunk kernels with `--use_fast_math`.

---

## Limits

- Supports the FlashRelay 2× architecture (`1×3×576×576 → 1×3×1152×1152`, FP16 Tensor Core trunk, FP32 I/O and FP32 native contour output).
- Requires a raw unfused training checkpoint; export-folded checkpoints cannot be converted directly.

## License

MIT; see [`LICENSE`](../LICENSE) in the repository root.
