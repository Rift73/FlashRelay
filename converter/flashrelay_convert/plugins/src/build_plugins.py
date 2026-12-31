"""Top-level builder for FlashRelay TensorRT CUDA plugin libraries (`details` and `denoise`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description="Build FlashRelay TensorRT plugin libraries for details and/or denoise")
    ap.add_argument(
        "--family",
        choices=("details", "denoise", "any", "all"),
        default="all",
        help="Which model family plugin library to build (default: all)",
    )
    args, forwarded = ap.parse_known_args()
    src_root = Path(__file__).resolve().parent
    targets = ("details", "denoise", "any") if args.family == "all" else (args.family,)
    for family in targets:
        builder = src_root / family / "build_plugins.py"
        print(f"=== Building {family} plugin library ===", flush=True)
        subprocess.run([sys.executable, str(builder), *forwarded], check=True)


if __name__ == "__main__":
    main()
