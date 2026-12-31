"""Build a self-contained TensorRT engine from a FlashRelay TensorRT-only ONNX.

The matching Details, Denoise, or multi-arch Any-size CUDA library is embedded in
the engine via `config.plugins_to_serialize`. Load trusted engines with a compatible runtime.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import UserError
from .onnx_export import INPUT_NAME, OUTPUT_NAME
from .plugins import plugin_library_path

if TYPE_CHECKING:
    import tensorrt as trt

WORKSPACE_GIB = 8
OPTIMIZATION_LEVEL = 5
ANY_OPTIMIZATION_LEVEL = 3
MAX_AUX_STREAMS = 0
OUTPUT = OUTPUT_NAME

_PINNED_LIBS: dict[str, ctypes.CDLL] = {}
_LOADED_HANDLES: list[Any] = []


def family_from_manifest(manifest: dict[str, Any]) -> str:
    family = manifest.get("family")
    if family not in ("flashrelay_details", "flashrelay_denoise"):
        raise ValueError(f"Unsupported FlashRelay model family: {family!r}")
    return family


def plugin_family_from_manifest(manifest: dict[str, Any]) -> str:
    plugin_family = manifest.get("plugin_family")
    if plugin_family == "flashrelay_any":
        return "flashrelay_any"
    return family_from_manifest(manifest)


def input_name(spec: dict[str, Any]) -> str:
    return str(spec.get("input_name", INPUT_NAME))


def logger(verbose: bool) -> trt.ILogger:
    """TensorRT's messages: errors always, warnings and info with `verbose`."""
    import tensorrt as trt

    shown = trt.ILogger.Severity.INFO if verbose else trt.ILogger.Severity.ERROR

    class _Logger(trt.ILogger):
        def __init__(self) -> None:
            super().__init__()

        def log(self, severity: trt.ILogger.Severity, message: str) -> None:
            if severity <= shown:
                print(f"TensorRT {severity.name.lower()}: {message}", flush=True)

    return _Logger()


def _set_device(gpu: int) -> None:
    try:
        from cuda.bindings import runtime as cudart

        (err,) = cudart.cudaSetDevice(gpu)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"GPU {gpu} cannot be used: {err}")
    except ImportError:
        import torch

        if not torch.cuda.is_available() or gpu < 0 or gpu >= torch.cuda.device_count():
            raise RuntimeError(f"GPU {gpu} cannot be used.")
        torch.cuda.set_device(gpu)


def build_engine(
    onnx_bytes: bytes,
    manifest: dict[str, Any],
    gpu: int,
    profile: tuple[tuple[int, int], ...] | None,
    *,
    verbose: bool,
    plugin_lib: str | Path | None = None,
) -> bytes:
    """Build and serialize a self-contained TensorRT engine with embedded CUDA plugins."""
    import tensorrt as trt

    spec = manifest["specialization"]
    dynamic = bool(spec.get("dynamic", False))
    if dynamic != (profile is not None):
        raise ValueError("Only a dynamic FlashRelay ONNX takes a size profile.")

    _set_device(gpu)
    cap = gpu_capability(gpu)
    plugin_family = plugin_family_from_manifest(manifest)
    precision = str(spec.get("precision", "fp16"))
    if plugin_family == "flashrelay_details" and plugin_lib is None and cap < (12, 0):
        raise UserError(
            f"This static 576x576 flashrelay_details ONNX targets SM 12.0+ (GPU {gpu} is SM {cap[0]}.{cap[1]}). "
            "Build directly from the .safetensors/.pth checkpoint (or re-export ONNX with --backend any) "
            "to use the multi-arch SM 8.0-12.0+ plugin library."
        )
    if plugin_family == "flashrelay_any" and cap < (8, 0):
        raise UserError(
            f"The arbitrary-size / BF16 FlashRelay backend requires NVIDIA Ampere (SM 8.0) or newer "
            f"(GPU {gpu} is SM {cap[0]}.{cap[1]})."
        )
    if precision == "bf16" and cap < (8, 0):
        raise UserError(f"BF16 precision requires SM 8.0+ (GPU {gpu} is SM {cap[0]}.{cap[1]}).")

    lib_path = plugin_library_path(plugin_lib, family=plugin_family)
    lib_str = str(lib_path)
    # Pin the native plugin library in the OS loader so Python shutdown never unloads
    # it before TensorRT's C++ IPluginV3 / INetworkDefinition objects are destroyed.
    if lib_str not in _PINNED_LIBS:
        _PINNED_LIBS[lib_str] = ctypes.CDLL(lib_str)

    log = logger(verbose)
    builder = trt.Builder(log)
    reg = builder.get_plugin_registry()
    handle = reg.load_library(lib_str)
    if handle is None:
        raise RuntimeError(f"TensorRT could not load plugin library: {lib_path}")
    _LOADED_HANDLES.append(handle)

    network_flags = (
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
        else 0
    )
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, log)
    if not parser.parse(onnx_bytes):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT could not read the ONNX:\n" + "\n".join(errors))
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise RuntimeError(
            f"Expected 1 input and 1 output in FlashRelay ONNX, got {network.num_inputs} and {network.num_outputs}."
        )
    out_tensor = network.get_output(0)
    out_dims = tuple(out_tensor.shape)
    if len(out_dims) != 4 or (out_dims[0] not in (-1, 1)) or (out_dims[1] not in (-1, 3)):
        raise RuntimeError(f"Unexpected FlashRelay ONNX output shape: {out_dims}.")
    if not dynamic:
        exp_h = int(spec["height"]) * int(spec["scale"])
        exp_w = int(spec["width"]) * int(spec["scale"])
        if (out_dims[2] > 0 and out_dims[2] != exp_h) or (out_dims[3] > 0 and out_dims[3] != exp_w):
            raise RuntimeError(
                f"Parsed ONNX output size ({out_dims[3]}x{out_dims[2]}) does not match manifest ({exp_w}x{exp_h})."
            )

    config = builder.create_builder_config()
    config.builder_optimization_level = (
        ANY_OPTIMIZATION_LEVEL if plugin_family == "flashrelay_any" else OPTIMIZATION_LEVEL
    )
    config.max_aux_streams = MAX_AUX_STREAMS
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_GIB << 30)
    if hasattr(trt.BuilderFlag, "DIRECT_IO") and plugin_family != "flashrelay_any":
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
    config.plugins_to_serialize = [lib_str]

    image = network.get_input(0)
    image.name = input_name(spec)
    if profile is not None:
        opt_profile = builder.create_optimization_profile()
        # TensorRT 11.4+ returns None on success (TRT 10.x returns bool True); only False indicates rejection.
        if opt_profile.set_shape(image.name, *((1, 3, h, w) for h, w in profile)) is False:
            raise RuntimeError("TensorRT rejected the optimization profile shape range.")
        if config.add_optimization_profile(opt_profile) < 0:
            raise RuntimeError("TensorRT failed to register the optimization profile.")

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build the engine (see its errors above).")
    buf = bytes(serialized)
    if buf.count(lib_path.read_bytes()) != 1:
        raise RuntimeError("Built engine is missing its embedded plugin library.")
    return buf


def gpu_names() -> list[str]:
    """The names of the NVIDIA GPUs CUDA sees, in index order."""
    try:
        from cuda.bindings import runtime as cudart

        error, count = cudart.cudaGetDeviceCount()
        if error != cudart.cudaError_t.cudaSuccess:
            return []
        return [gpu_name(i) for i in range(count)]
    except ImportError:
        import torch

        if not torch.cuda.is_available():
            return []
        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]


def gpu_name(gpu: int) -> str:
    try:
        from cuda.bindings import runtime as cudart

        error, props = cudart.cudaGetDeviceProperties(gpu)
        if error != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"GPU {gpu} cannot be read: {error}")
        return props.name.split(b"\0", 1)[0].decode()
    except ImportError:
        import torch

        return str(torch.cuda.get_device_name(gpu))


def gpu_capability(gpu: int) -> tuple[int, int]:
    """Return `(major, minor)` CUDA compute capability for `gpu`."""
    try:
        from cuda.bindings import runtime as cudart

        error, props = cudart.cudaGetDeviceProperties(gpu)
        if error != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"GPU {gpu} cannot be read: {error}")
        return int(props.major), int(props.minor)
    except ImportError:
        import torch

        cap = torch.cuda.get_device_capability(gpu)
        return int(cap[0]), int(cap[1])
