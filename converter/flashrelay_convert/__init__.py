"""Convert FlashRelay image super-resolution checkpoints for NVIDIA TensorRT."""

from __future__ import annotations

__version__ = "1.0.0"


class UserError(Exception):
    """An error caused by invalid CLI arguments, input files, or size bounds."""


class FP16RangeError(UserError):
    """Raised when a checkpoint exceeds safe FP16 activation or attention bounds."""
