"""Auto-detecting ONNX exporter and manifest validator for FlashRelay (`details` and `denoise`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import onnx

from . import UserError
from . import onnx_export_denoise as _denoise
from . import onnx_export_details as _details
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
) -> tuple[bytes, dict[str, Any]]:
    """Auto-detect `flashrelay_details` vs `flashrelay_denoise` and export static 576x576 ONNX + manifest."""
    state, _ = read_state(checkpoint, state_key)
    family, _ = detect_family(state)
    del state
    if family == "flashrelay_denoise":
        return _denoise.export_onnx(checkpoint, scale=scale, size=size, state_key=state_key)
    return _details.export_onnx(checkpoint, scale=scale, size=size, state_key=state_key)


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

    family = raw_manifest.get("family")
    spec_model = raw_manifest.get("specialization", {}).get("model") if isinstance(raw_manifest.get("specialization"), dict) else None
    structure = raw_manifest.get("structure") if isinstance(raw_manifest.get("structure"), dict) else {}
    if (
        family == "flashrelay_denoise"
        or spec_model == "flashrelay_denoise"
        or raw_manifest.get("schema") == 12
        or "wiring" in structure
    ):
        return _denoise.read_manifest(onnx_bytes)
    return _details.read_manifest(onnx_bytes)
