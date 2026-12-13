# flashrelay-convert

`flashrelay-convert` converts a trained FlashRelay checkpoint (`.safetensors` or `.pth`) for NVIDIA TensorRT:

- **TensorRT-only ONNX** (`--onnx`): the exported graph with FlashRelay's TensorRT plugin nodes (read only by this tool's engine builder);
- **Self-contained TensorRT engine** (`--engine`): an `.engine` file with FlashRelay's CUDA kernels built in, ready to load in any program using the same TensorRT version with no external plugin library;
- **Both** in one command (the default).

After each build from a checkpoint, the engine is loaded in a fresh process with no external plugin library, run on a seeded test image, and verified against the PyTorch FP32 model on CPU.

## What you need

- **OS:** Windows 10/11 (64-bit, Visual C++ 2015–2022 Redistributable) or Linux / WSL2 (`x86_64`, `glibc >= 2.34`).
- **GPU:** NVIDIA RTX 20 series or newer (`SM75+`) with a current NVIDIA driver.
- **Python:** 64-bit Python 3.12, 3.13, or 3.14.
- **No compiler required:** prebuilt CUDA plugin libraries for Windows and Linux are bundled. Visual Studio, GCC, and the CUDA Toolkit are not needed to convert models.

## Install

### Windows

1. Unpack the repository and open its `converter` folder.
2. Double-click `install venv.bat` and choose the TensorRT version matching the application that will load your engines (default `11.4.0.106`; also `11.3.0.99` or `11.2.1.2`).
3. Double-click `run.bat` to open a command prompt where `flashrelay-convert` works from any folder.

To install non-interactively, run `"install venv.bat" 11.4.0.106`.

### Linux / WSL2

```bash
chmod +x install_venv.sh
./install_venv.sh 11.4.0.106
source venv/bin/activate
```

Running the installer again with another version switches the TensorRT version of the existing `venv`.

**Note:** A TensorRT engine only loads in the TensorRT version and on the GPU model that built it.

## Use

```text
flashrelay-convert model.safetensors --size 576x576
flashrelay-convert model.safetensors --size 576x576 --test photo.png
flashrelay-convert net_g_ema.pth --min 256x256 --opt 576x576 --max 1280x720
flashrelay-convert model_dynamic.onnx --min 256x256 --opt 960x540 --max 1920x1088
flashrelay-convert -help
```

### Sizes (required)

Sizes are written `WIDTHxHEIGHT` in pixels; both dimensions must be at least 32 and multiples of 4.

- `--size WxH`: a **fixed** engine for one input resolution.
- `--min WxH --opt WxH --max WxH`: a dynamic ONNX and a **size-range** engine accepting any aligned resolution from `--min` to `--max`, tuned for `--opt`.
- From an `.onnx` file: a fixed ONNX carries its own size; a dynamic ONNX requires `--min --opt --max`.

### Options

| Option | Meaning |
|---|---|
| `<input>` | Checkpoint (`.safetensors` or `.pth`) or an `.onnx` file written by this tool |
| `--onnx` | Write the TensorRT-only ONNX |
| `--engine` | Build the self-contained TensorRT engine (neither flag: both) |
| `--size WxH` | One fixed input size |
| `--min`, `--opt`, `--max WxH` | Smallest, optimal, and largest size of a size range |
| `--state-key KEY` | Entry of a `.pth` file holding the weights (default: `params_ema`, else `params`) |
| `--out FOLDER` | Output directory (default: input file's directory) |
| `--test IMAGE` | Upscale `IMAGE` with the new engine, save a PNG beside it, and print time per image |
| `--no-verify` | Skip the post-build PyTorch FP32 self-check |
| `--overwrite` | Replace existing outputs from this run |
| `--gpu INDEX` | NVIDIA GPU index (default `0`) |
| `--plugin-lib LIB` | Override the bundled plugin library (`.dll` / `.so`) |
| `--verbose` | Print TensorRT warnings and info logs |
| `-h`, `-help`, `--help` | Show full help |

### Output names

Outputs are written as `<model>_<size>.onnx`, `<model>_<size or range>_trt<version>.engine`, and `<model>_<size or range>_trt<version>.json`. Existing files are never overwritten unless `--overwrite` is passed. During verification, the engine is held as `.engine.unchecked` and renamed to `.engine` only after passing (or `.engine.failed` if verification fails).

## Using an engine in your own program

The `.json` sidecar beside each engine records its exact interface:

- **Input:** `input_aligned_4`, FP32, NCHW, batch 1, RGB in `[0, 1]`. For exact border parity with PyTorch, feed multiples of 4 (`>= 32`); unaligned inputs can be reflect/edge-padded to multiples of 4 and cropped after inference.
- **Output:** `output`, FP32, NCHW, RGB, `2×` input width and height. Clip to `[0, 1]` before converting to 8-bit.
- **No plugin library required (trusted engines):** enable embedded host code on your TensorRT runtime (`runtime.engine_host_code_allowed = True` in Python, or `IRuntime::setEngineHostCodeAllowed(true)` in C++) before calling `deserializeCudaEngine` in the matching TensorRT version. Because embedded plugins execute native code, enable this only for trusted engines you built yourself.
- **Use CUDA graphs:** capture one `enqueueV3` / `execute_async_v3` call per execution context and shape (after one uncaptured warm-up call for that shape), then replay the graph for subsequent frames.

## Limits

- Supports the FlashRelay ×2 architecture (batch 1, FP16 Tensor Core trunk, FP32 I/O) only.
- The largest input size must keep `448 × (W / 2) × (H / 2) < 2^31` and both dimensions `<= 262,140` px for 32-bit indexing and CUDA grid launch bounds.

## Rebuilding the CUDA plugins (optional)

Source files and the build script live in [`flashrelay_convert/plugins/src/`](flashrelay_convert/plugins/src/). Rebuilding the full default target set (`SM75, SM80, SM86, SM89, SM120 + PTX`) requires NVCC (CUDA 12.8+ or 13.x), TensorRT 11.x headers (`NvInfer.h`), and GCC (Linux) or an MSVC x64 Developer Command Prompt (Windows):

```bash
python flashrelay_convert/plugins/src/build_plugins.py --audit
```

## License

MIT; see [`LICENSE`](../LICENSE) in the repository root.
