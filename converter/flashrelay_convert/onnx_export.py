"""Auto-detecting ONNX exporter and manifest validator for FlashRelay (`details` and `denoise`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import onnx

from . import UserError
from . import onnx_export_any as _any
from . import onnx_export_details as _w8
from .checkpoint import detect_family, read_state
from .sizes import ALIGNMENT

MANIFEST_KEY = "flashrelay.tensorrt.export"
INPUT_NAME = f"input_aligned_{ALIGNMENT}"
OUTPUT_NAME = "output"
STATIC_SIZE = (576, 576)


def export_onnx(
    checkpoint: Path,
    *,
    scale: int = 2,
    size: tuple[int, int] | None = STATIC_SIZE,
    state_key: str | None = None,
    precision: str = "auto",
    backend: str = "auto",
) -> tuple[bytes, dict[str, Any]]:
    """Auto-detect `flashrelay_details` vs `flashrelay_denoise` and export TensorRT-plugin ONNX + manifest.

    Uses the specialized static 576x576 FP16 exporter when `size == (576, 576)`, `backend` allows it,
    and FP16 activation bounds pass; automatically routes arbitrary sizes (`--size WxH`), `--precision bf16`,
    high-activation checkpoints (>16,000), or explicit `backend="any"` to the multi-arch `flashrelay_any` exporter.
    """
    if precision not in ("auto", "fp16", "bf16"):
        raise UserError(f"Unsupported precision {precision!r}; expected auto, fp16, or bf16.")
    if backend not in ("auto", "static", "any"):
        raise UserError(f"Unsupported backend {backend!r}; expected auto, static, or any.")

    target_size = STATIC_SIZE if size is None else size
    state, _ = read_state(checkpoint, state_key)
    family, _ = detect_family(state)

    if backend == "static":
        if precision == "bf16":
            raise UserError("The static 576x576 W8 backend supports only FP16; omit --backend static for BF16.")
        return _w8.export_onnx(checkpoint, state, scale, target_size, family)

    if backend == "auto" and target_size == STATIC_SIZE and precision in ("auto", "fp16"):
        try:
            return _w8.export_onnx(checkpoint, state, scale, target_size, family)
        except UserError as err:
            msg = str(err)
            is_fp16_range = (
                "Unsafe FP16 activation" in msg
                or "Attention bounds exceed this FP16 engine's safe range" in msg
            )
            if precision == "auto" and is_fp16_range:
                return _any.export_onnx_any(
                    checkpoint, state, scale, target_size, family, precision="bf16"
                )
            raise

    return _any.export_onnx_any(
        checkpoint, state, scale, target_size, family, precision=precision
    )


def read_manifest(onnx_bytes: bytes) -> dict[str, Any]:
    """Read and strictly validate a FlashRelay ONNX manifest for either `details` or `denoise`."""
    try:
        proto = onnx.load_from_string(onnx_bytes)
    except Exception as error:
        raise UserError(f"ONNX file could not be read: {error}") from error
    raw_manifest: dict[str, Any] | None = None
    for prop in proto.metadata_props:
        if prop.key == MANIFEST_KEY:
            try:
                parsed = json.loads(prop.value)
            except json.JSONDecodeError as error:
                raise UserError(f"ONNX manifest is corrupted: {error}") from error
            if isinstance(parsed, dict):
                raw_manifest = parsed
            break
    if raw_manifest is None:
        raise UserError("This .onnx file was not written by flashrelay-convert.")

    if raw_manifest.get("plugin_family") == _any.ANY_PLUGIN_FAMILY:
        return _any.read_manifest_any(proto, raw_manifest)
    return _w8.read_manifest(proto, raw_manifest)
