"""Locate and validate the bundled FlashRelay pure-CUDA TensorRT plugin libraries."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform

BIN_DIR = Path(__file__).resolve().parent / "bin"
SRC_DIR = Path(__file__).resolve().parent / "src"

_FAMILY_LIB_BASENAMES: dict[str, tuple[str, str]] = {
    "flashrelay_details": ("flashrelay_details_trt_plugins.dll", "libflashrelay_details_trt_plugins.so"),
    "flashrelay_denoise": ("flashrelay_denoise_trt_plugins.dll", "libflashrelay_denoise_trt_plugins.so"),
    "flashrelay_any": ("flashrelay_any_trt_plugins.dll", "libflashrelay_any_trt_plugins.so"),
}


def plugin_library_path(
    explicit: str | Path | None = None,
    *,
    family: str = "flashrelay_details",
) -> Path:
    """Return the platform- and family-appropriate FlashRelay TensorRT plugin library (.dll / .so)."""
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Plugin library not found: {p}")
        return p
    pair = _FAMILY_LIB_BASENAMES.get(family)
    if pair is None:
        raise ValueError(f"Unsupported FlashRelay model family: {family!r}")
    name = pair[0] if platform.system() == "Windows" else pair[1]
    p = (BIN_DIR / name).resolve()
    if not p.is_file():
        short = family.removeprefix("flashrelay_")
        raise FileNotFoundError(
            f"Prebuilt plugin library {p} is missing. Rebuild it with:\n"
            f"  python \"{SRC_DIR / 'build_plugins.py'}\" --family {short} --trt-include <tensorrt-include-dir>"
        )
    return p


def count_exported_creators(lib_path: Path) -> int:
    """Verify the plugin library loads cleanly and returns its TensorRT IPluginCreatorV3One count."""
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.getCreators
    fn.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    fn.restype = ctypes.c_void_p
    nb = ctypes.c_int32(0)
    ptr = fn(ctypes.byref(nb))
    if not ptr or nb.value <= 0:
        raise RuntimeError(f"{lib_path.name} loaded but exported no TensorRT plugin creators.")
    return int(nb.value)
