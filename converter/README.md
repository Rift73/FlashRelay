# flashrelay-convert

`flashrelay-convert` turns a trained FlashRelay checkpoint (`.safetensors` or `.pth`) into an **NVIDIA TensorRT** engine. It automatically identifies **`flashrelay_details`** (W8 without OCAB, schema `[-6, 4, 8, 0, 0, 128, 12]`) and **`flashrelay_denoise`** (W8 with luma guard, schema `[-6, 5, 8, 0, 0, 128, 12]`):

- **TensorRT-only ONNX** (`--onnx`): an intermediate ONNX graph containing FlashRelay's fused custom TensorRT plugin nodes (intended for this tool's engine builder);
- **Self-contained TensorRT engine** (`--engine`): a compiled `.engine` file with FlashRelay's CUDA plugin library embedded directly inside it — ready to load in any app using the same TensorRT version with **no external `.dll` or `.so` required**;
- **Both** in a single command (the default).

After every checkpoint build, the converter automatically loads the finished `.engine` in a clean process (without loading any external plugin library), runs it on a seeded test image (including CUDA graph replay), and verifies its output against CPU PyTorch FP32 whenever free RAM and time budget allow (falling back to a finite-output smoke test recorded in the `.json` sidecar if the CPU reference cannot fit) before marking the engine ready.

---

## Requirements

- **OS:** Windows 10/11 (64-bit, Visual C++ 2015–2022 Redistributable) or Linux / WSL2 (`x86_64`, `glibc >= 2.34`).
- **GPU:** NVIDIA RTX 50-series / Blackwell (`SM 12.0`) for `flashrelay_details` (`SM 12.0 + PTX`), and NVIDIA `SM 7.5–12.0 + PTX` (Turing through Blackwell) for `flashrelay_denoise`.
- **Python:** 64-bit Python 3.12, 3.13, or 3.14.
- **No compiler needed:** `flashrelay_convert/plugins/bin/` includes Windows and Linux libraries for Details (32 creators) and Denoise (33 creators). You do not need Visual Studio, GCC, or the CUDA Toolkit to convert models.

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
| `<input>` | Raw unfused FP32 FlashRelay checkpoint (`.safetensors` or `.pth`) or an `.onnx` file exported by this tool |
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
- **Builder settings:** Strongly typed (`STRONGLY_TYPED`), `DIRECT_IO`, `builder_optimization_level = 5`, `max_aux_streams = 0`, `8 GiB` workspace. Internal FP16 kernels use FP32 for selected operations. Both families use the same W8 reconstruction. Denoise also runs a final, color-preserving FP32 brightness correction.
- **Zero external plugin dependencies (trusted engines):** enable embedded host code on your TensorRT runtime (`runtime.engine_host_code_allowed = True` in Python, or `IRuntime::setEngineHostCodeAllowed(true)` in C++) before calling `deserializeCudaEngine` in the matching TensorRT version. Because embedded plugins execute native code, enable this only for engines you trust.
- **Using both families in the same application:** give each family its own TensorRT runtime. Their embedded libraries share 32 creator names. Keep the runtime alive until all its engines and execution contexts have been released.
- **Capture CUDA graphs for peak speed:** run one uncaptured warm-up call per execution context, capture one `enqueueV3` / `execute_async_v3` call into a CUDA graph, and replay that graph on every subsequent frame.

---

## Inside the Custom CUDA Plugin Libraries

FlashRelay ships dedicated pure-CUDA `IPluginV3` plugin libraries under [`flashrelay_convert/plugins/src/`](flashrelay_convert/plugins/src/) so each model family embeds only its own optimized kernels inside built `.engine` files:

- **`details/`** (`flashrelay_details_trt_plugins.dll`, `libflashrelay_details_trt_plugins.so`, SM 12.0 + PTX, **33 CUDA units**, **32 creators**): W8 entry and trunk blocks, routed attention, channel-gated edge convolutions, pixel attention and the combined 59-channel HR readout. Both bundled binaries were rebuilt with CUDA 13.4.92 and TensorRT 11.4.0.106 headers, without the five obsolete creators.
- **`denoise/`** (`flashrelay_denoise_trt_plugins.dll`, `libflashrelay_denoise_trt_plugins.so`, SM 7.5/8.0/8.6/8.9/12.0 + PTX, **34 CUDA units**, **33 creators**): the shared W8 sources plus `Six_LumaGuard`. This last plugin consumes the LR image, the RGB prediction from `Six_PlusFuse59` and two FP32 strength values. It keeps the luma correction in FP32.

In both families, the five dense exits concatenate 7, 6, 7, 6 and 7 block outputs, respectively, along the NHWC channel axis (`Concat`, axis 3). Each applies `MatMul` with the transposed linear weight, adds the bias and the last block output, then feeds `Six_ConvGate`. The projection uses ordinary channel order, not a packed joint FFN layout.

Both families require raw W8 weights without OCAB, including both HR convolutions and all six early local branches. Earlier Six revisions and the W16 experiment are incompatible. Regenerate ONNX files and engines; the converter rejects old graph revisions and wiring. The old v4 contour model (`[12, 0, 0]`) needs its matching converter. To start from raw W8 Details weights, run `python -m flashrelay_convert.init_denoise donor.safetensors denoise_init.safetensors` from this directory before exporting. Existing files are not overwritten.

### Rebuilding the CUDA plugins (optional)

Rebuilding requires `nvcc` (CUDA 12.8+ or 13.x), TensorRT 11.x headers (`NvInfer.h`), and GCC (Linux) or an MSVC x64 Developer Command Prompt (Windows):

```bash
python flashrelay_convert/plugins/src/build_plugins.py --family all --audit
python flashrelay_convert/plugins/src/build_plugins.py --family details --audit
python flashrelay_convert/plugins/src/build_plugins.py --family denoise --audit
```

---

## Limits

- Input is fixed at `1×3×576×576` and output at `1×3×1152×1152`, both FP32. See the hardware requirements above for the GPU targets for each family.
- Requires a raw unfused FP32 training checkpoint; export-folded checkpoints cannot be converted directly.

## License

MIT; see [`LICENSE`](../LICENSE) in the repository root.
