# flashrelay-convert

`flashrelay-convert` turns a trained FlashRelay checkpoint (`.safetensors` or `.pth`) into an **NVIDIA TensorRT** engine. It automatically identifies **`flashrelay_details`** (current schema `[-6, 3, 32, 48, 5, 128, 12]`) and **`flashrelay_denoise`** (`[12, 0, 0]`):

- **TensorRT-only ONNX** (`--onnx`): an intermediate ONNX graph containing FlashRelay's fused custom TensorRT plugin nodes (intended for this tool's engine builder);
- **Self-contained TensorRT engine** (`--engine`): a compiled `.engine` file with FlashRelay's CUDA plugin library embedded directly inside it — ready to load in any app using the same TensorRT version with **no external `.dll` or `.so` required**;
- **Both** in a single command (the default).

After every checkpoint build, the converter automatically loads the finished `.engine` in a clean process (without loading any external plugin library), runs it on a seeded test image (including CUDA graph replay), and verifies its output against CPU PyTorch FP32 whenever free RAM and time budget allow (falling back to a finite-output smoke test recorded in the `.json` sidecar if the CPU reference cannot fit) before marking the engine ready.

---

## Requirements

- **OS:** Windows 10/11 (64-bit, Visual C++ 2015–2022 Redistributable) or Linux / WSL2 (`x86_64`, `glibc >= 2.34`).
- **GPU:** NVIDIA RTX 50-series / Blackwell (`SM 12.0`) for `flashrelay_details` (`SM 12.0 + PTX`), and NVIDIA `SM 7.5–12.0 + PTX` (Turing through Blackwell) for `flashrelay_denoise`.
- **Python:** 64-bit Python 3.12, 3.13, or 3.14.
- **No compiler needed:** prebuilt CUDA plugin libraries for both families and both platforms are bundled under `flashrelay_convert/plugins/bin/` (`flashrelay_details_trt_plugins.{dll,so}` with 37 creators; `flashrelay_denoise_trt_plugins.{dll,so}` with 16 creators). You do not need Visual Studio, GCC, or the CUDA Toolkit to convert models.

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
- **Builder settings:** Strongly typed (`STRONGLY_TYPED`), `DIRECT_IO`, `builder_optimization_level = 5`, `max_aux_streams = 0`, `8 GiB` workspace. Internal FP16 kernels use FP32 for selected operations. Details and Denoise use different reconstruction kernels.
- **Zero external plugin dependencies (trusted engines):** enable embedded host code on your TensorRT runtime (`runtime.engine_host_code_allowed = True` in Python, or `IRuntime::setEngineHostCodeAllowed(true)` in C++) before calling `deserializeCudaEngine` in the matching TensorRT version. Because embedded plugins execute native code, enable this only for engines you trust.
- **Capture CUDA graphs for peak speed:** run one uncaptured warm-up call per execution context, capture one `enqueueV3` / `execute_async_v3` call into a CUDA graph, and replay that graph on every subsequent frame.

---

## Inside the Custom CUDA Plugin Libraries

FlashRelay ships dedicated pure-CUDA `IPluginV3` plugin libraries under [`flashrelay_convert/plugins/src/`](flashrelay_convert/plugins/src/) so each model family embeds only its own optimized kernels inside built `.engine` files:

- **`details/`** (`flashrelay_details_trt_plugins.dll`, `libflashrelay_details_trt_plugins.so`, SM 12.0 + PTX, **35 CUDA units**, **37 creators**): specialized entry and trunk blocks, routed attention, dense taps, 32/48 overlapping attention with paired bias, pixel attention, and parallel 59-channel HR reconstruction. Six revisions 1–3 are accepted as raw checkpoints. Regenerate ONNX files after upgrading; graphs with a different plugin contract are rejected.
- **`denoise/`** (`flashrelay_denoise_trt_plugins.{dll,so}`, `SM 7.5–12.0 + PTX`, **20 CUDA units**, **16 creators**): fused trunk + native-lattice `ContourHead` (`FR_ContourExtend`, `FR_ContourWeave`, `FR_ContourCodes`, `FR_ContourOutput`, with `fr_contour.cu` compiled without `--use_fast_math`).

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
