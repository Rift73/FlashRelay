"""Load FlashRelay checkpoints (.safetensors / .pth), auto-detect family, and verify raw unfused FP32 weights."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any
import zipfile

from . import UserError
from .vendor.flashrelay_arch import (
    normalize_state_dict,
    resolve_checkpoint_schema,
)

STATE_KEYS = ("params_ema", "params", "state_dict", "model")

DETAILS_REQUIRED_KEYS = (
    "_flashrelay_schema",
    "stem_full.weight",
    "groups.0.six.ocab.table",
    "groups.4.six.dense.weight",
    "g5_blocks.12.proj.weight",
    "priv_block_2.proj.weight",
    "tail_last.weight",
)

DENOISE_REQUIRED_KEYS = (
    "_flashrelay_schema",
    "stem_full.weight",
    "stem_pack.weight",
    "atd_g4.gate",
    "g5_blocks.12.proj.weight",
    "refine.1.proj.weight",
    "finish.context.coeff",
    "finish.light.coeff",
    "finish.balance.coeff",
    "finish.commands.weight",
)

REQUIRED_KEYS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "flashrelay_details": DETAILS_REQUIRED_KEYS,
    "flashrelay_denoise": DENOISE_REQUIRED_KEYS,
}


def read_state(path: Path, state_key: str | None) -> tuple[dict[str, Any], str | None]:
    """Read a finite raw FP32 tensor state dict from .safetensors or .pth."""
    import torch

    if path.suffix.lower() == ".safetensors":
        if state_key:
            raise UserError(
                f"{path.name} is a .safetensors file, which holds one state dict: omit --state-key."
            )
        from safetensors import SafetensorError
        from safetensors.torch import load_file

        try:
            state = load_file(str(path), device="cpu")
        except (SafetensorError, OSError) as error:
            raise UserError(f"{path.name} cannot be read as safetensors: {error}") from error
    else:
        try:
            content = torch.load(path, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, EOFError, zipfile.BadZipFile, RuntimeError) as error:
            first = (str(error).strip() or type(error).__name__).splitlines()[0]
            raise UserError(f"{path.name} cannot be read as a .pth checkpoint: {first}") from error
        if not isinstance(content, dict):
            raise UserError(f"{path.name} does not hold a dictionary of weights.")
        if state_key is None:
            state_key = next((k for k in STATE_KEYS if isinstance(content.get(k), dict)), None)
        if state_key is None:
            state = content
        elif isinstance(content.get(state_key), dict):
            state = content[state_key]
        else:
            keys = ", ".join(str(k) for k in content)
            raise UserError(f"{path.name} has no state dict under {state_key!r}; its keys: {keys}.")

    if not state or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise UserError(
            f"{path.name} holds no state dict of tensors"
            + (f" under {state_key!r}" if state_key else "")
            + "; --state-key chooses the entry that holds the weights."
        )
    try:
        state = normalize_state_dict(state)
    except ValueError as error:
        raise UserError(f"{path.name} has an invalid FlashRelay state dict: {error}") from error
    if any(v.is_floating_point() and not torch.isfinite(v).all().item() for v in state.values()):
        raise UserError(f"{path.name} holds weights that are not finite numbers.")
    return state, state_key


def detect_family(state: dict[str, Any]) -> tuple[str, int]:
    """Verify a raw unfused FP32 FlashRelay state dict and return `(family, scale)`."""
    import torch

    try:
        family, slow_gains_folded, wn_folded = resolve_checkpoint_schema(state)
    except ValueError as error:
        raise UserError(str(error)) from error
    if slow_gains_folded or wn_folded:
        raise UserError(
            "flashrelay-convert requires a raw unfused FlashRelay training checkpoint; "
            "export-folded checkpoints are not supported as input."
        )
    schema = state["_flashrelay_schema"].tolist()
    required = REQUIRED_KEYS_BY_FAMILY[family]
    if family == "flashrelay_details":
        if schema[1] >= 2:
            required += ("hr_refine.weight",)
        if schema[1] >= 3:
            required += ("plus.group_gain", "plus.project.weight")
        if ("hr_refine.weight" in state) != (schema[1] >= 2) or (
            any(k.startswith("plus.") for k in state) != (schema[1] >= 3)
        ):
            raise UserError("FlashRelay Details schema disagrees with its reconstruction layers.")
    missing = [k for k in required if k not in state]
    if missing:
        raise UserError(f"Schema {schema} ({family}) is missing required weights: {', '.join(missing)}.")
    for key, tensor in state.items():
        if key == "_flashrelay_schema":
            continue
        if tensor.dtype != torch.float32:
            raise UserError(
                f"flashrelay-convert requires canonical FP32 training weights; {key} has dtype {tensor.dtype}."
            )
    return family, 2


def detect(state: dict[str, Any]) -> int:
    """Verify a raw unfused FP32 FlashRelay state dict and return its integer scale (2)."""
    _, scale = detect_family(state)
    return scale
