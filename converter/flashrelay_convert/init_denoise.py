"""Initialize one new W8 Denoise checkpoint from one raw Details G or EMA."""

import argparse
from pathlib import Path

from safetensors.torch import save

from . import UserError
from .checkpoint import detect_family, read_state
from .vendor.flashrelay_arch import FlashRelayDenoise


def initialize(source: Path, destination: Path, state_key: str | None = None) -> None:
    """Convert weights only. Never rewrite the donor or carry over optimizer state."""
    if destination.suffix.lower() != ".safetensors":
        raise UserError("The destination must be a new .safetensors file.")
    state, key = read_state(source, state_key)
    if detect_family(state)[0] != "flashrelay_details":
        raise UserError("Only raw W8 Details weights can initialize Denoise.")
    model = FlashRelayDenoise.from_details(state)
    payload = save(model.state_dict(), metadata={
        "architecture": "flashrelay_denoise",
        "source": source.name,
        "source_key": key or "",
        "description": "W8 Details transfer with initialized luma guard; no Denoise training",
    })
    with destination.open("xb") as stream:
        stream.write(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--state-key", help="Explicit .pth dictionary entry, e.g. params or params_ema")
    args = parser.parse_args()
    try:
        initialize(args.source, args.destination, args.state_key)
    except (OSError, UserError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Initialized W8 Denoise: {args.destination}")


if __name__ == "__main__":
    main()
