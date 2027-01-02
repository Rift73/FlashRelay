"""Verify installed packages, NVIDIA GPUs, and the bundled FlashRelay plugin libraries:

    python -m flashrelay_convert.environment
"""

from __future__ import annotations

from importlib import metadata

from .plugins import count_exported_creators, plugin_library_path

OPTIONAL_PACKAGES = (
    "torch",
    "numpy",
    "onnx",
    "safetensors",
    "pillow",
    "cuda-bindings",
    "tensorrt",
    "tensorrt_cu13_bindings",
    "tensorrt_cu13_libs",
    "tensorrt_cu12_bindings",
    "tensorrt_cu12_libs",
)


def main() -> None:
    import numpy
    import onnx
    import PIL
    import safetensors
    import tensorrt
    import torch

    for module in (numpy, onnx, PIL, safetensors, tensorrt, torch):
        print(f"import {module.__name__}: ok")
    print(f"tensorrt runtime {tensorrt.__version__}")
    for pkg in OPTIONAL_PACKAGES:
        try:
            ver = metadata.version(pkg)
            if ver:
                print(f"{pkg} {ver}")
        except metadata.PackageNotFoundError:
            pass

    for family, expected in (("flashrelay_details", 33), ("flashrelay_denoise", 34), ("flashrelay_any", 16)):
        try:
            lib_path = plugin_library_path(family=family)
        except FileNotFoundError as err:
            if family == "flashrelay_any":
                print(f"FlashRelay CUDA plugins (optional until built on this OS): {err}")
                continue
            raise
        nb_creators = count_exported_creators(lib_path)
        if nb_creators != expected:
            raise SystemExit(
                f"FlashRelay CUDA plugin library {lib_path.name} exported {nb_creators} creators "
                f"(expected {expected} for {family})."
            )
        print(f"FlashRelay CUDA plugins: {lib_path.name} ({nb_creators} creators exported)")

    supported = False
    try:
        from cuda.bindings import runtime as cudart

        err, count = cudart.cudaGetDeviceCount()
        if err != cudart.cudaError_t.cudaSuccess or count == 0:
            raise SystemExit(f"No NVIDIA GPU is usable ({err}): install or update the NVIDIA driver.")
        for idx in range(count):
            err, props = cudart.cudaGetDeviceProperties(idx)
            if err != cudart.cudaError_t.cudaSuccess:
                raise SystemExit(f"GPU {idx} cannot be read: {err}")
            name = props.name.split(b"\0", 1)[0].decode()
            if (props.major, props.minor) >= (7, 5):
                supported = True
            print(f"GPU {idx}: {name} (compute {props.major}.{props.minor})")
    except ImportError:
        if not torch.cuda.is_available():
            raise SystemExit("No NVIDIA GPU is usable: install or update the NVIDIA driver.")
        for idx in range(torch.cuda.device_count()):
            cap = torch.cuda.get_device_capability(idx)
            if cap >= (7, 5):
                supported = True
            print(f"GPU {idx}: {torch.cuda.get_device_name(idx)} (compute {cap[0]}.{cap[1]})")
    if not supported:
        raise SystemExit("FlashRelay requires an NVIDIA RTX 20 series or newer GPU (compute capability 7.5+).")


if __name__ == "__main__":
    main()
