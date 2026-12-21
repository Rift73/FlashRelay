# flashrelay-convert

`flashrelay-convert` turns any trained FlashRelay checkpoint (`.safetensors` or `.pth`) into a fast, ready-to-run **NVIDIA TensorRT** engine:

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
flashrelay-convert net_g_ema.pth --min 256x256 --opt 576x576 --max 1280x720
flashrelay-convert model_dynamic.onnx --min 256x256 --opt 960x540 --max 1920x1088
flashrelay-convert -help
```

### Choosing sizes (required)

Sizes are written `WIDTHxHEIGHT` in pixels; both dimensions must be at least `32` and multiples of `4`.

- **`--size WxH`** — builds a **fixed-size** engine tuned exclusively for one resolution (fastest).
- **`--min WxH --opt WxH --max WxH`** — builds a **size-range** (dynamic) engine that accepts any 4-aligned resolution from `--min` to `--max`, optimized around `--opt`.
- **From an `.onnx` file:** a fixed ONNX carries its own size; a dynamic ONNX requires `--min --opt --max`.

### All options

| Option | Purpose |
|---|---|
| `<input>` | Checkpoint (`.safetensors` or `.pth`) or an `.onnx` file exported by this tool |
| `--onnx` | Write only the TensorRT-only `.onnx` graph |
| `--engine` | Build only the self-contained `.engine` file (omit both flags to write both) |
| `--size WxH` | Single fixed input size |
| `--min`, `--opt`, `--max WxH` | Smallest, optimal, and largest input sizes for a dynamic engine |
| `--state-key KEY` | Dictionary key inside a `.pth` file (default: auto-detects `params_ema`, `params`, `state_dict`, or `model`) |
| `--legacy-fold-state STATE` | Explicit fold state for unmarked legacy checkpoints (`auto`, `raw`, `slow_gains`, `weight_norms`, `fully_folded`) |
| `--out FOLDER` | Output folder (default: same folder as `<input>`) |
| `--test IMAGE` | Upscale `IMAGE` with the new engine, save a PNG beside it, and print inference time |
| `--no-verify` | Skip the post-build PyTorch FP32 accuracy check |
| `--overwrite` | Overwrite existing outputs from a previous run |
| `--gpu INDEX` | NVIDIA GPU index (default `0`) |
| `--plugin-lib LIB` | Override the bundled plugin library (`.dll` / `.so`) |
| `--verbose` | Show TensorRT warnings and builder info logs |
| `-h`, `-help`, `--help` | Show full CLI help |

### Output files

Outputs are saved as `<model>_<size>.onnx`, `<model>_<size_or_range>_trt<version>.engine`, and `<model>_<size_or_range>_trt<version>.json`. Existing files are never overwritten unless `--overwrite` is passed. During verification, the engine is staged as `.engine.unchecked` and both the `.engine` and `.json` sidecar are promoted only after the check (numerical FP32 comparison, or finite-output smoke test when CPU budget is exceeded) succeeds (leaving `.engine.failed` on failure).

---

## Loading an Engine in Your Own App

Each engine writes a matching `.json` sidecar describing its exact I/O contract:

- **Input:** `input_aligned_4`, FP32, NCHW, batch `1`, RGB in `[0, 1]`. Pass multiples of `4` (`>= 32`) directly; for unaligned images, pad to multiples of `4` with reflect/edge padding, crop the 2× output, and (for exact border parity with PyTorch) replace the cropped padded 2× bicubic skip with the unpadded image's 2× bicubic upscale (`flashrelay-convert --test` does this automatically). Note that images smaller than the engine's minimum `32 px` dimension require extra padding that changes residual trunk context.
- **Output:** `output`, FP32, NCHW, RGB, `2×` input width and height. Clip to `[0, 1]` before converting to 8-bit.
- **Zero external plugin dependencies (trusted engines):** enable embedded host code on your TensorRT runtime (`runtime.engine_host_code_allowed = True` in Python, or `IRuntime::setEngineHostCodeAllowed(true)` in C++) before calling `deserializeCudaEngine` in the matching TensorRT version. Because embedded plugins execute native code, enable this only for engines you trust.
- **Capture CUDA graphs for peak speed:** run one uncaptured warm-up call per execution context and shape, capture one `enqueueV3` / `execute_async_v3` call into a CUDA graph, and replay that graph on every subsequent frame.

---

## Inside the Custom CUDA Plugin Library

All FlashRelay TensorRT plugins live in [`flashrelay_convert/plugins/src/`](flashrelay_convert/plugins/src/) and compile into one unified multi-architecture library (`915` audited kernels, `0` register spills across `SM75–SM120 + PTX`):

| Source file | TensorRT Op(s) | Role in the network |
|---|---|---|
| `fr_stem_pack.cu` | `FR_StemPack` | Dual-origin `(0,0)` + `(1,1)` stem GELU and 80-ch aligned packing |
| `fr_transformer_block.cu` | `FR_TransformerBlockAdd`, `FR_TransformerBlockSub` | Whole-block L2-resident fused Transformer block (NormGemm + Bifocal + FFN) |
| `fr_tile_routed_attn.cu` | `FR_TileRoutedBlock`, `FR_TileRoutedAttn*` | 16×16 tile-routed sparse attention (Flash-IET) & fused routed block |
| `fr_bifocal_attn.cu`, `fr_attn_near_w8.cu`, `fr_attn_far_w32.cu` | `FR_BifocalAttn*` | Split-head W8 near + W32 far FlashAttention kernels |
| `fr_norm_gemm.cu` | `FR_NormGemmAttn`, `FR_NormGemmPacked`, `FR_ProjFusePacked` | Fused LayerNorm + Tensor Core GEMM (with optional bounded Q/K norm) |
| `fr_smooth_query.cu` | `FR_SmoothQuery` | Spatially gated W32 smooth-query blending (`G1.2` far head) |
| `fr_fused_ffn.cu`, `fr_spatial_ffn.cu` | `FR_FusedFFNAdd/Sub`, `FR_SpatialFFNAdd/SubPacked` | L2-resident fused attention projection + `3×3` depthwise spatial-gated FFN |
| `fr_phase_crossing.cu`, `fr_reverse_proj.cu` | `FR_PhaseCrossing`, `FR_ReverseProjAdd` | Synchronization bridges between `(0,0)` primary and `(1,1)` companion grids |
| `fr_regional_atd.cu` | `FR_RegionalATD` | Zero-sort 64-slot regional adaptive token dictionary (`G4` exit) |
| `fr_rms_condition.cu` | `FR_RMSCondition` | Affine-free FP32 bounded RMS conditioning |
| `fr_chart_bridge.cu`, `fr_multitap_readout.cu` | `FR_ChartBridge`, `FR_MultiTapReadout` | `G5` full-res feature-chart bridge and 3-tap residual difference readout |
| `fr_tail_fusion.cu`, `fr_detail_head_gate.cu` | `FR_TailPackInputs`, `FR_TailFuseAndHaar`, `FR_DetailHeadPack`, `FR_DetailHeadGate` | Dual-origin tail fusion, Haar feedback packing, and detail-head spatial gate |
| `fr_bicubic_output.cu` | `FR_BicubicOutput` | Fused 2× FP32 bicubic base skip + FP16 residual epilogue → FP32 output |
| `fr_plugin_registry.cu`, `fr_plugin_common.h` | — | Unified TensorRT `IPluginV3` creator registry and cross-version format helpers |

### Rebuilding the CUDA plugins (optional)

Rebuilding the full default 5-architecture fatbin (`SM75, SM80, SM86, SM89, SM120 + PTX`) requires `nvcc` (CUDA 12.8+ or 13.x), TensorRT 11.x headers (`NvInfer.h`), and GCC (Linux) or an MSVC x64 Developer Command Prompt (Windows):

```bash
python flashrelay_convert/plugins/src/build_plugins.py --audit
```

---

## Limits

- Supports the FlashRelay 2× architecture (batch 1, FP16 Tensor Core trunk, FP32 I/O) only.
- The largest input size must keep `448 × (W / 2) × (H / 2) < 2^31` and both dimensions `<= 262,140` px for 32-bit indexing and CUDA grid bounds.

## License

MIT; see [`LICENSE`](../LICENSE) in the repository root.
