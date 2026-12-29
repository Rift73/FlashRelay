"""Local SM120 training attention for FlashRelay, with runtime window counts.

Re-tile only the 32-channel products, after AOTAutograd. The generator still
owns attention math (including Fourier expansion, centering and relative bias),
its saved tensors, and the reduction of each window's dense bias gradient.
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
    if (h, m, keys) == (4, 1024, 2304):
        return dtype in (torch.bfloat16, torch.float32)
    return dtype == torch.float32 and keys == 1024 and (h, m) in ((2, 1024), (1, 256))


_NATIVE_FORWARD = torch.ops.aten._scaled_dot_product_efficient_attention.default  # noqa: SLF001
_NATIVE_BACKWARD = (
    torch.ops.aten._scaled_dot_product_efficient_attention_backward.default  # noqa: SLF001
)

_POINTERS = ct.POINTER(ct.c_void_p)
_STRIDES = ct.POINTER(ct.c_int64)
_STREAM = ct.c_void_p
_WORKSPACE_TILE = 8208  # 16-byte header and a 64 x 32 FP32 dQ tile.
_libs: dict[tuple[torch.dtype, bool], ct.CDLL] = {}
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


def _load(path: Path, *, backward: bool, fp32: bool) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.fr6_init.argtypes = [_STRIDES]
    info = (ct.c_int64 * 6)()
    _check(lib.fr6_init(info))
    if backward:
        if info[1] != 4 * 16 * _WORKSPACE_TILE:
            raise RuntimeError("FlashRelay Six incompatible dQ workspace")
        lib.fr6_backward_windows.argtypes = [_POINTERS, _STRIDES, ct.c_int, ct.c_int64, _STREAM]
        if fp32:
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
    # The BF16 launchers accept head-major Q and either *matching* K/V
    # layout. The FP32 kernels take all three strides independently.
    if q.dtype == torch.bfloat16 and (
        not q.is_contiguous() or k.stride() != v.stride()
    ):
        return False
    return all(
        t.is_contiguous() or t.transpose(1, 2).is_contiguous() for t in (q, k, v)
    )


def _guard(q: Tensor, k: Tensor, v: Tensor, b: Tensor | None) -> None:
    # The custom op is callable independently of FX; guard native arguments too.
    n, h, m, d = q.shape
    wide = h == 4
    if not (
        d == 32
        and q.is_cuda
        and q.device.index == torch.cuda.current_device()
        and _supported_shape(n, h, m, k.shape[2], q.dtype)
        and (q.dtype, True) in _libs
        and k.shape == v.shape == (n, h, 2304 if wide else 1024, d)
        and _supported_layout(q, k, v)
        and (b is not None) == wide
    ):
        raise ValueError("Unexpected FlashRelay Six attention shape or device")
    if b is not None and (b.shape != (4, 1024, 2304) or not b.is_contiguous()):
        raise ValueError("Expected one shared OCAB bias per head")
    for t in (q, k, v, b):
        if t is not None and (
            t.dtype != q.dtype or t.device != q.device or t.data_ptr() % 16
        ):
            raise ValueError("Unsupported FlashRelay Six attention input layout")


def _forward_fake(
    q: Tensor, k: Tensor, v: Tensor, b: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # Dropout is always zero. The two placeholder Philox values are never consumed.
    return (
        _tokens(q),
        torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device),
        torch.zeros((), dtype=torch.int64, device=q.device),
        torch.zeros((), dtype=torch.int64, device=q.device),
    )


def _forward(
    q: Tensor, k: Tensor, v: Tensor, b: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _guard(q, k, v, b)
    result = _forward_fake(q, k, v, b)
    bias = None if b is None else b.as_strided((q.size(0), *b.shape), (0, *b.stride()))
    _check(
        _libs[q.dtype, False].fr6_forward(
            _pointers(q, k, v, bias, *result[:2]),
            _strides(q, k, v, bias),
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
    b: Tensor | None,
    o: Tensor,
    lse: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    db = (
        None
        if b is None
        else torch.empty((q.size(0), *b.shape), device=q.device, dtype=q.dtype)
    )
    return _tokens(q), _tokens(k), _tokens(v), db


def _backward(
    dy: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    b: Tensor | None,
    o: Tensor,
    lse: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    _guard(q, k, v, b)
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

    bias = None if b is None else b.as_strided((q.size(0), *b.shape), (0, *b.stride()))
    result = _backward_fake(dy, q, k, v, b, o, lse)
    # Match ATen's dot(dO, O) reduction; BF16 computes it inside the CUDA kernel.
    if q.dtype == torch.float32:
        delta = (
            (dy.transpose(1, 2) * o.transpose(1, 2))
            .sum(-1)
            .transpose(-1, -2)
            .contiguous()
        )
    else:
        delta = torch.empty_like(lse, memory_format=torch.contiguous_format)
    ws = torch.empty(
        n * h * (m // 64) * _WORKSPACE_TILE, dtype=torch.uint8, device=q.device
    )
    inputs = q, k, v, bias, o, lse, dy
    ptrs = _pointers(*inputs, delta, *result, ws)
    strides = _strides(*inputs)
    stream = torch.cuda.current_stream().cuda_stream
    lib = _libs[q.dtype, True]
    if b is None:
        _check(lib.fr6_far_backward(ptrs, strides, n, h, m, 0, ws.numel(), stream))
    else:
        _check(lib.fr6_backward_windows(ptrs, strides, n, ws.numel(), stream))
    return result


_lib = torch.library.Library("flashrelay_six_128", "DEF")
_tags = (torch.Tag.needs_fixed_stride_order, torch.Tag.pt2_compliant_tag)
_lib.define(
    "sdpa_fwd(Tensor q, Tensor k, Tensor v, Tensor? bias) -> (Tensor, Tensor, Tensor, Tensor)",
    tags=_tags,
)
_lib.define(
    "sdpa_bwd(Tensor grad, Tensor q, Tensor k, Tensor v, Tensor? bias, Tensor o, Tensor lse) -> (Tensor, Tensor, Tensor, Tensor?)",
    tags=(*_tags, torch.Tag.nondeterministic_bitwise),
)
_lib.impl("sdpa_fwd", _forward, "CUDA")
_lib.impl("sdpa_bwd", _backward, "CUDA")
torch.library.register_fake("flashrelay_six_128::sdpa_fwd", _forward_fake, lib=_lib)
torch.library.register_fake("flashrelay_six_128::sdpa_bwd", _backward_fake, lib=_lib)
_FORWARD = torch.ops.flashrelay_six_128.sdpa_fwd.default
_BACKWARD = torch.ops.flashrelay_six_128.sdpa_bwd.default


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
            q, k, v, b = a[int(bw) : int(bw) + 4]
            _n, h, m, d = q.meta["val"].shape
            with graph.inserting_before(node):
                if bw:
                    dy = a[0]
                    token_stride = (m * h * d, d, h * d, 1)
                    if dy.meta["val"].stride() != token_stride:
                        dy = graph.call_function(force_stride_order, (dy, token_stride))
                if b is not None:
                    # Never materialize N copies of the relative position table.
                    b = graph.call_function(torch.ops.aten.select.int, (b, 0, 0))
            if bw:
                node.args = (dy, q, k, v, b, a[5], a[6])
                node.target = _BACKWARD
            else:
                node.args = (q, k, v, b)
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
    q, k, v, b = (
        x.meta["val"] if isinstance(x, torch.fx.Node) else x
        for x in a[int(bw) : int(bw) + 4]
    )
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
    wide = h == 4
    if d != 32 or k.shape != v.shape or k.shape != (n, h, k.shape[2], d):
        return False
    if not _supported_shape(n, h, m, k.shape[2], q.dtype):
        return False
    if not _supported_layout(q, k, v):
        return False
    if bw:
        if tuple(a[10]) != (True, True, True, wide):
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
    # Scale is based on the 24 content channels for Fourier-augmented heads.
    if wide:
        return (
            kw.get("scale") in (None, 1 / math.sqrt(32))
            and q.dtype in (torch.bfloat16, torch.float32)
            and isinstance(b, Tensor)
            and b.dtype == q.dtype
            and b.shape == (n, 4, 1024, 2304)
            and (n == 1 or b.stride(0) == 0)
            and b.stride()[1:] == (2359296, 2304, 1)
        )
    return (
        b is None
        and q.dtype == torch.float32
        and kw.get("scale") == 1 / math.sqrt(24)
    )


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
    for dtype, label in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        for backward, suffix in ((True, "backward"), (False, "forward")):
            name = f"{label}_{suffix}.so"
            path = root / name
            sha = hashlib.sha256(path.read_bytes())
            if sha.hexdigest() != record["libraries"][name]:
                raise RuntimeError(f"FlashRelay Six binary mismatch: {name}")
            paths[dtype, backward] = path
            digest.update(sha.digest())
    key = digest.digest()
    if _active_key is None:
        loaded = {
            (t, bw): _load(path, backward=bw, fp32=t == torch.float32)
            for (t, bw), path in paths.items()
        }
        _libs.update(loaded)
        _active_key = key
    elif key != _active_key:
        raise RuntimeError(
            "Restart the training worker to change FlashRelay Six builds"
        )
    return _AttentionPass(key)
