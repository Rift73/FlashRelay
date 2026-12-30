"""Local SM120 training attention for FlashRelay, with runtime window counts.

Re-tile FP32 W32 and tile-routed products after AOTAutograd. The generator
still owns Fourier expansion, centering and the saved tensors.
Enabled only by the explicit local build; the eager/export graphs do not change.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch._inductor.custom_graph_pass import CustomInferenceAwareGraphPass
from torch._inductor.inductor_prims import force_stride_order

# One z block per actual window. Batches, crops and accumulation are not kernel
# parameters; check the real tensors after AOT, including a final partial chunk.
_MAX_WINDOWS = 65535


def _supported_shape(n: int, h: int, m: int, keys: int, dtype: torch.dtype) -> bool:
    if not (1 <= n <= _MAX_WINDOWS):
        return False
    return dtype == torch.float32 and keys == 1024 and (h, m) in ((2, 1024), (1, 256))


_NATIVE_FORWARD = torch.ops.aten._scaled_dot_product_efficient_attention.default  # noqa: SLF001
_NATIVE_BACKWARD = (
    torch.ops.aten._scaled_dot_product_efficient_attention_backward.default  # noqa: SLF001
)

_POINTERS = ct.POINTER(ct.c_void_p)
_STRIDES = ct.POINTER(ct.c_int64)
_STREAM = ct.c_void_p
_WORKSPACE_TILE = 8208  # 16-byte header and a 64 x 32 FP32 dQ tile.
_libs: dict[str, ct.CDLL] = {}
_active_key: bytes | None = None


def _check(rc: int) -> None:
    if rc:
        raise RuntimeError(f"FlashRelay Six attention kernel returned {rc}")


def _pointers(*args: Tensor | None) -> ct.Array:
    return (ct.c_void_p * len(args))(
        *(None if t is None else t.data_ptr() for t in args)
    )


def _strides(*args: Tensor | None) -> ct.Array:
    return (ct.c_int64 * (3 * len(args)))(
        *(s for t in args for s in ((0, 0, 0) if t is None else t.stride()[:3]))
    )


def _load(path: Path, *, backward: bool) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.fr6_init.argtypes = [_STRIDES]
    info = (ct.c_int64 * 6)()
    _check(lib.fr6_init(info))
    if backward:
        if info[1] != 2 * 16 * _WORKSPACE_TILE:
            raise RuntimeError("FlashRelay Six incompatible dQ workspace")
        lib.fr6_far_backward.argtypes = [
            _POINTERS,
            _STRIDES,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int64,
            _STREAM,
        ]
    else:
        lib.fr6_forward.argtypes = [
            _POINTERS,
            _STRIDES,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            _STREAM,
        ]
    return lib


def _tokens(t: Tensor) -> Tensor:
    _n, h, m, d = t.shape
    # Same (batch, token, head, feature) storage as efficient SDPA.
    return torch.empty_strided(
        t.shape, (m * h * d, d, h * d, 1), dtype=t.dtype, device=t.device
    )


def _supported_layout(q: Tensor, k: Tensor, v: Tensor) -> bool:
    return all(
        t.is_contiguous() or t.transpose(1, 2).is_contiguous() for t in (q, k, v)
    )


def _guard(q: Tensor, k: Tensor, v: Tensor) -> None:
    # The custom op is callable independently of FX; guard native arguments too.
    n, h, m, d = q.shape
    if not (
        d == 32
        and q.is_cuda
        and q.device.index == torch.cuda.current_device()
        and _supported_shape(n, h, m, k.shape[2], q.dtype)
        and _libs
        and k.shape == v.shape == (n, h, 1024, d)
        and _supported_layout(q, k, v)
    ):
        raise ValueError("Unexpected FlashRelay Six attention shape or device")
    for t in (q, k, v):
        if t.dtype != q.dtype or t.device != q.device or t.data_ptr() % 16:
            raise ValueError("Unsupported FlashRelay Six attention input layout")


def _forward_fake(
    q: Tensor, k: Tensor, v: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # Dropout is always zero. The two placeholder Philox values are never consumed.
    return (
        _tokens(q),
        torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device),
        torch.zeros((), dtype=torch.int64, device=q.device),
        torch.zeros((), dtype=torch.int64, device=q.device),
    )


def _forward(
    q: Tensor, k: Tensor, v: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _guard(q, k, v)
    result = _forward_fake(q, k, v)
    _check(
        _libs["forward"].fr6_forward(
            _pointers(q, k, v, None, *result[:2]),
            _strides(q, k, v, None),
            *q.shape[:3],
            k.shape[2],
            torch.cuda.current_stream().cuda_stream,
        )
    )
    return result


def _backward_fake(
    dy: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    lse: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    # Preserve ATen's fourth result (no bias gradient).
    return _tokens(q), _tokens(k), _tokens(v), None


def _backward(
    dy: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    lse: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    _guard(q, k, v)
    n, h, m, _ = q.shape
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError(
            "FlashRelay Six split-K attention requires nondeterministic training"
        )
    for t in (dy, o):
        if not (
            t.shape == q.shape
            and t.device == q.device
            and t.dtype == q.dtype
            and t.transpose(1, 2).is_contiguous()
            and t.data_ptr() % 16 == 0
        ):
            raise ValueError("Expected token-major attention output and gradient")
    if not (
        lse.shape == q.shape[:3]
        and lse.device == q.device
        and lse.dtype == torch.float32
        and lse.is_contiguous()
        and lse.data_ptr() % 16 == 0
    ):
        raise ValueError("Expected contiguous FP32 attention statistics")

    result = _backward_fake(dy, q, k, v, o, lse)
    # Match ATen's dot(dO, O) reduction.
    delta = (
        (dy.transpose(1, 2) * o.transpose(1, 2))
        .sum(-1)
        .transpose(-1, -2)
        .contiguous()
    )
    ws = torch.empty(
        n * h * (m // 64) * _WORKSPACE_TILE, dtype=torch.uint8, device=q.device
    )
    inputs = q, k, v, None, o, lse, dy
    ptrs = _pointers(*inputs, delta, *result, ws)
    strides = _strides(*inputs)
    stream = torch.cuda.current_stream().cuda_stream
    _check(_libs["backward"].fr6_far_backward(ptrs, strides, n, h, m, 0, ws.numel(), stream))
    return result


_lib = torch.library.Library("flashrelay_details_128", "DEF")
_tags = (torch.Tag.needs_fixed_stride_order, torch.Tag.pt2_compliant_tag)
_lib.define(
    "sdpa_fwd(Tensor q, Tensor k, Tensor v) -> (Tensor, Tensor, Tensor, Tensor)",
    tags=_tags,
)
_lib.define(
    "sdpa_bwd(Tensor grad, Tensor q, Tensor k, Tensor v, Tensor o, Tensor lse) -> (Tensor, Tensor, Tensor, Tensor?)",
    tags=(*_tags, torch.Tag.nondeterministic_bitwise),
)
_lib.impl("sdpa_fwd", _forward, "CUDA")
_lib.impl("sdpa_bwd", _backward, "CUDA")
torch.library.register_fake("flashrelay_details_128::sdpa_fwd", _forward_fake, lib=_lib)
torch.library.register_fake("flashrelay_details_128::sdpa_bwd", _backward_fake, lib=_lib)
_FORWARD = torch.ops.flashrelay_details_128.sdpa_fwd.default
_BACKWARD = torch.ops.flashrelay_details_128.sdpa_bwd.default


@dataclass(frozen=True)
class _AttentionPass(CustomInferenceAwareGraphPass):
    key: bytes

    def uuid(self) -> bytes:
        return self.key

    def __call__(self, graph: torch.fx.Graph, is_inference: bool) -> None:
        if is_inference:
            return
        for node in list(graph.nodes):
            if node.target not in (_NATIVE_FORWARD, _NATIVE_BACKWARD):
                continue
            bw = node.target is _NATIVE_BACKWARD
            a = node.args
            if not _supported_call(node, bw):
                continue
            q, k, v = a[int(bw) : int(bw) + 3]
            if bw:
                dy = a[0]
                _n, h, m, d = q.meta["val"].shape
                token_stride = (m * h * d, d, h * d, 1)
                if dy.meta["val"].stride() != token_stride:
                    with graph.inserting_before(node):
                        dy = graph.call_function(force_stride_order, (dy, token_stride))
                node.args = (dy, q, k, v, a[5], a[6])
                node.target = _BACKWARD
            else:
                node.args = (q, k, v)
                node.target = _FORWARD
            node.kwargs = {}


def _supported_call(node: torch.fx.Node, bw: bool) -> bool:
    a, kw = node.args, node.kwargs
    if (
        set(kw) - {"dropout_p", "scale", "is_causal"}
        or kw.get("dropout_p", 0.0)
        or kw.get("is_causal", False)
    ):
        return False
    if bw:
        if len(a) not in (11, 12) or a[9] != 0 or (len(a) == 12 and a[11]):
            return False
    elif not (5 <= len(a) <= 7 and a[4] is True and not any(a[5:])):
        return False
    # Scale is based on the 24 content channels for Fourier-augmented heads.
    start = int(bw)
    if a[start + 3] is not None or kw.get("scale") != 1 / math.sqrt(24):
        return False
    q, k, v = (x.meta["val"] for x in a[start : start + 3])
    if not all(
        isinstance(x, Tensor)
        and x.ndim == 4
        and x.is_cuda
        and x.dtype == q.dtype
        and all(type(s) is int for s in x.shape)
        for x in (q, k, v)
    ):
        return False
    n, h, m, d = q.shape
    if d != 32 or k.shape != v.shape or k.shape != (n, h, k.shape[2], d):
        return False
    if not _supported_shape(n, h, m, k.shape[2], q.dtype):
        return False
    if not _supported_layout(q, k, v):
        return False
    if bw:
        if tuple(a[10]) != (True, True, True, False):
            return False
        o, lse = (x.meta["val"] for x in a[5:7])
        if not (
            o.shape == q.shape
            and o.dtype == q.dtype
            and o.transpose(1, 2).is_contiguous()
            and lse.shape == q.shape[:3]
            and lse.dtype == torch.float32
            and lse.is_contiguous()
        ):
            return False
    return True


def bind(manifest: Path) -> _AttentionPass:
    """Verify and prime the locally enabled library set before graph capture."""
    global _active_key
    record = json.loads(manifest.read_text())
    build = record["build"]
    if (
        not isinstance(build, str)
        or len(build) != 64
        or any(c not in "0123456789abcdef" for c in build)
    ):
        raise RuntimeError("Invalid FlashRelay Six build key")
    root = manifest.parent / build / "prod"
    if record != json.loads((root / "manifest.json").read_text()):
        raise RuntimeError("FlashRelay Six active build does not match its manifest")
    digest = hashlib.sha256(Path(__file__).read_bytes() + build.encode())
    paths = {}
    if set(record["libraries"]) != {"fp32_forward.so", "fp32_backward.so"}:
        raise RuntimeError("Rebuild and re-enable the FlashRelay Details training kernels.")
    for direction in ("backward", "forward"):
        name = f"fp32_{direction}.so"
        path = root / name
        sha = hashlib.sha256(path.read_bytes())
        if sha.hexdigest() != record["libraries"][name]:
            raise RuntimeError(f"FlashRelay Six binary mismatch: {name}")
        paths[direction] = path
        digest.update(sha.digest())
    key = digest.digest()
    if _active_key is None:
        loaded = {
            direction: _load(path, backward=direction == "backward")
            for direction, path in paths.items()
        }
        _libs.update(loaded)
        _active_key = key
    elif key != _active_key:
        raise RuntimeError(
            "Restart the training worker to change FlashRelay Six builds"
        )
    return _AttentionPass(key)
