"""Load a test image as FP32 RGB in [0, 1] for `--test IMAGE`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import UserError

GREY_16 = ("I;16", "I;16B", "I;16L")


def read_image(path: Path) -> tuple[np.ndarray, str | None]:
    """Return FP32 [H, W, 3] in [0, 1] and an optional note if alpha was dropped."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(path) as image:
            image.load()
            image = ImageOps.exif_transpose(image)
            mode = image.mode
            transparent = "A" in mode or "transparency" in image.info
            if mode in GREY_16:
                grey = np.asarray(image, dtype=np.float64) / 65535.0
                pixels = np.repeat(np.clip(grey, 0.0, 1.0)[..., None], 3, axis=2)
            elif mode == "I":
                arr = np.asarray(image, dtype=np.float64)
                denom = 65535.0 if arr.max(initial=0.0) <= 65535.0 else float(arr.max())
                grey = arr / max(denom, 1.0)
                pixels = np.repeat(np.clip(grey, 0.0, 1.0)[..., None], 3, axis=2)
            else:
                pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    except FileNotFoundError as error:
        raise UserError(f"the test picture {path} does not exist.") from error
    except (UnidentifiedImageError, OSError) as error:
        raise UserError(f"the test picture {path.name} cannot be read: {error}") from error
    note = (
        f"{path.name}: its transparency is dropped (the engine takes RGB)."
        if transparent
        else None
    )
    return pixels.astype(np.float32), note
