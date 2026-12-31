"""Build the Denoise library from the shared W8 units and its own output stage."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    builder = Path(__file__).resolve().parent.parent / "details" / "build_plugins.py"
    run_path(str(builder))["main"](denoise=True)
