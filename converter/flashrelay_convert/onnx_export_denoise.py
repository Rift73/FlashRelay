"""Export a raw FlashRelay checkpoint to a TensorRT-only ONNX graph.

Applies three passes automatically:
  1. Folds SlowGain x4, bounded LayerNorms, spectral caps, and Q/K/Gate weight norms,
     materializes plugin buffers and Contour lift/command kernels, and traces the
     static 576x576 FlashRelay graph.
  2. Unties constants, rewrites stem packing to 80-ch padded PU2, applies offline MMA
     weight packing, FFN/block/RMS fusions, and late-gated 39+9 block repacking.
  3. Verifies exact Contour wiring fingerprint and embeds a JSON manifest in
     `metadata_props["flashrelay.tensorrt.export"]`.
"""

from __future__ import annotations

import collections
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import tempfile
from types import MethodType
from typing import Any

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto
from onnx import helper as oh
from onnx import numpy_helper as nh
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from . import UserError
from .checkpoint import detect_family, read_state
from .sizes import ALIGNMENT, check_indexing
from .vendor import flashrelay_arch as arch
from .vendor.flashrelay_arch import (
    BifocalBlock,
    FlashRelayDenoise as FlashRelay,
    FlashRelayGroup,
    PhaseCrossing,
    RegionalFlashATD,
    _SCHEMA_DENOISE,
    _fourier_local_and_axis,
)

MANIFEST_KEY = "flashrelay.tensorrt.export"
BACKEND_REVISION = "flashrelay-denoise-576-v1"
INPUT_NAME = f"input_aligned_{ALIGNMENT}"
OUTPUT_NAME = "output"
STATIC_SIZE = (576, 576)
WIRING_PIN = "88b22ef48474bc9dee4e71d8ff8ae1e58f9c58ca2c3105fb0df18082afcf78af"

def _sizes4(val: Any) -> list[int | None]:
    sz = val.type().sizes()
    if sz is not None and len(sz) == 4:
        return list(sz)
    vsz = val.type().varyingSizes()
    if vsz is not None and len(vsz) == 4:
        return list(vsz)
    return [None, None, None, None]


def _half_dim(d: int | None) -> int | None:
    return (d // 2) if isinstance(d, int) else None


def _double_dim(d: int | None) -> int | None:
    return (d * 2) if isinstance(d, int) else None


def _tile_count_dim(h: int | None, w: int | None) -> int | None:
    if isinstance(h, int) and isinstance(w, int):
        return ((h + 15) // 16) * ((w + 15) // 16)
    return None


# ---------------------------------------------------------------------------
# Symbolic TensorRT plugin autograd stubs (fixed & dynamic spatial dimensions)
# ---------------------------------------------------------------------------

class _ReverseProjAddOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, b_or_z: Tensor, skip: Tensor, mode: int) -> Tensor:
        return torch.empty_like(skip)

    @staticmethod
    def symbolic(g, x, w, b_or_z, skip, mode):
        return g.op("FR_ReverseProjAdd", x, w, b_or_z, skip, mode_i=mode).setType(skip.type())


class _PhaseCrossingOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gn, off, wph, bph, s, v2_rms: int = 0) -> tuple[Tensor, Tensor]:
        return torch.empty_like(s), torch.empty_like(s)

    @staticmethod
    def symbolic(g, x, gn, off, wph, bph, s, v2_rms=0):
        if int(v2_rms):
            bo, go = g.op("FR_PhaseCrossing", x, gn, off, wph, bph, s, v2_rms_i=1, outputs=2)
        else:
            bo, go = g.op("FR_PhaseCrossing", x, gn, off, wph, bph, s, outputs=2)
        bo.setType(s.type())
        go.setType(s.type())
        return bo, go


class _RMSConditionOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        return torch.empty_like(x)

    @staticmethod
    def symbolic(g, x):
        return g.op("FR_RMSCondition", x).setType(x.type())


class _SmoothQueryOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, qkvg: Tensor, x: Tensor, lw: Tensor, lb: Tensor, sq_w: Tensor, sq_b: Tensor, head_idx: int
    ) -> Tensor:
        return torch.empty_like(qkvg)

    @staticmethod
    def symbolic(g, qkvg, x, lw, lb, sq_w, sq_b, head_idx):
        return g.op(
            "FR_SmoothQuery", qkvg, x, lw, lb, sq_w, sq_b, head_idx_i=int(head_idx)
        ).setType(qkvg.type())


class _NormGemmOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: Tensor, lw: Tensor, lb: Tensor, w: Tensor, b: Tensor, n_out: int, do_gelu: int, qk_norm: int = 0
    ) -> Tensor:
        return torch.empty(x.shape[0], x.shape[1], x.shape[2], n_out, device=x.device, dtype=x.dtype)

    @staticmethod
    def symbolic(g, x, lw, lb, w, b, n_out, do_gelu, qk_norm=0):
        sz = _sizes4(x)
        if int(qk_norm):
            node = g.op("FR_NormGemm", x, lw, lb, w, b, n_out_i=n_out, do_gelu_i=do_gelu, qk_norm_i=1)
        else:
            node = g.op("FR_NormGemm", x, lw, lb, w, b, n_out_i=n_out, do_gelu_i=do_gelu)
        return node.setType(x.type().with_sizes([sz[0], sz[1], sz[2], n_out]))


class _ProjFuseOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: Tensor, w1: Tensor, b1: Tensor, skip: Tensor, lw: Tensor, lb: Tensor,
        w2: Tensor, b2: Tensor, n_out: int, do_gelu: int,
    ) -> tuple[Tensor, Tensor]:
        return (
            torch.empty(skip.shape[0], skip.shape[1], skip.shape[2], n_out, device=skip.device, dtype=skip.dtype),
            torch.empty_like(skip),
        )

    @staticmethod
    def symbolic(g, x, w1, b1, skip, lw, lb, w2, b2, n_out, do_gelu):
        sz = _sizes4(skip)
        out, s = g.op("FR_ProjFuse", x, w1, b1, skip, lw, lb, w2, b2, n_out_i=n_out, do_gelu_i=do_gelu, outputs=2)
        out.setType(skip.type().with_sizes([sz[0], sz[1], sz[2], n_out]))
        s.setType(skip.type())
        return out, s


class _SpatialFFNAddOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip) -> Tensor:
        return torch.empty_like(skip)

    @staticmethod
    def symbolic(g, h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip):
        return g.op("FR_SpatialFFNAdd", h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip).setType(skip.type())


class _SpatialFFNSubOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip, u_sub) -> Tensor:
        return torch.empty_like(skip)

    @staticmethod
    def symbolic(g, h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip, u_sub):
        return g.op("FR_SpatialFFNSub", h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip, u_sub).setType(skip.type())


class _BifocalAttnOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, qkvg: Tensor, pqn: Tensor, pkn: Tensor, n_near: int, near_shift: int,
        far_shift: int, half_qk: int, far_ws: int, pqf: Tensor | None = None, pkf: Tensor | None = None,
    ) -> Tensor:
        return torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, n_near, near_shift, far_shift, half_qk, far_ws, pqf=None, pkf=None):
        sz = _sizes4(qkvg)
        args = [qkvg, pqn, pkn] if n_near == 4 else [qkvg, pqn, pkn, pqf, pkf]
        return g.op(
            "FR_BifocalAttn", *args,
            n_near_i=n_near, near_shift_i=near_shift, far_shift_i=far_shift, half_qk_i=half_qk, far_ws_i=far_ws,
        ).setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))


class _StemPackRawOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feat: Tensor, raw_full_nhwc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        h2, w2 = feat.shape[2] // 2, feat.shape[3] // 2
        return (
            torch.empty_like(raw_full_nhwc),
            torch.empty(feat.shape[0], h2, w2, 76, device=feat.device, dtype=feat.dtype),
            torch.empty(feat.shape[0], h2, w2, 76, device=feat.device, dtype=feat.dtype),
        )

    @staticmethod
    def symbolic(g, feat, raw_full_nhwc):
        sz = _sizes4(feat)
        full, p0, p1 = g.op("FR_StemPackRaw", feat, raw_full_nhwc, outputs=3)
        full.setType(raw_full_nhwc.type())
        p0.setType(feat.type().with_sizes([sz[0], _half_dim(sz[2]), _half_dim(sz[3]), 76]))
        p1.setType(feat.type().with_sizes([sz[0], _half_dim(sz[2]), _half_dim(sz[3]), 76]))
        return full, p0, p1


class _ChartBridgeOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, full_nhwc, e_w) -> Tensor:
        return torch.empty_like(dy)

    @staticmethod
    def symbolic(g, dy, full_nhwc, e_w):
        return g.op("FR_ChartBridge", dy, full_nhwc, e_w, dual_i=0).setType(dy.type())


class _MultiTapReadoutOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_state: Tensor, z0: Tensor, h1: Tensor, h2: Tensor, u: Tensor, w_all: Tensor, h13: Tensor, alpha_u: float) -> Tensor:
        return torch.empty_like(y_state)

    @staticmethod
    def symbolic(g, y_state, z0, h1, h2, u, w_all, h13, alpha_u):
        return g.op(
            "FR_MultiTapReadout", y_state, z0, h1, h2, u, w_all, h13,
            n_extra_i=1, alpha_u_f=alpha_u, sub_mode_i=1,
        ).setType(y_state.type())



class _ExtendOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        return x.new_zeros((1, 290, 290, 128))

    @staticmethod
    def symbolic(g: Any, x: Any) -> Any:
        return g.op("FR_ContourExtend", x).setType(x.type().with_sizes([1, 290, 290, 128]))


class _WeaveOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, y: Tensor, t: Tensor) -> Tensor:
        return x.new_zeros((1, 578, 578, 64))

    @staticmethod
    def symbolic(g: Any, x: Any, y: Any, t: Any) -> Any:
        return g.op("FR_ContourWeave", x, y, t).setType(x.type().with_sizes([1, 578, 578, 64]))


class _CodesOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, y: Tensor) -> Tensor:
        return torch.zeros_like(x)

    @staticmethod
    def symbolic(g: Any, x: Any, y: Any) -> Any:
        return g.op("FR_ContourCodes", x, y).setType(x.type())


class _OutputOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, t: Tensor, w: Tensor) -> Tensor:
        return t.new_zeros((1, 3, 1152, 1152))

    @staticmethod
    def symbolic(g: Any, t: Any, w: Any) -> Any:
        return g.op("FR_ContourOutput", t, w).setType(t.type().with_sizes([1, 3, 1152, 1152]))


def _nhwc_conv(block: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    return F.conv2d(block.permute(0, 3, 1, 2), weight, bias).permute(0, 2, 3, 1)

class _TileRoutedSeedOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, pqn, pkn, pq_loc, pk_loc, freq, near_shift, half_qk):
        nt = ((qkvg.shape[1] + 15) // 16) * ((qkvg.shape[2] + 15) // 16)
        out = torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)
        s_ids = torch.empty(2, nt, 4, device=qkvg.device, dtype=torch.int32)
        s_mass = torch.empty(2, nt, 4, device=qkvg.device, dtype=torch.float32)
        return out, s_ids, s_mass

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, pq_loc, pk_loc, freq, near_shift, half_qk):
        sz = _sizes4(qkvg)
        nt_dim = _tile_count_dim(sz[1], sz[2])
        out, s_ids, s_mass = g.op(
            "FR_TileRoutedAttn",
            qkvg, pqn, pkn, pq_loc, pk_loc, freq,
            near_shift_i=near_shift, mode_i=0, emit_ids_i=1, half_qk_i=half_qk, outputs=3,
        )
        out.setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))
        s_ids.setType(qkvg.type().with_dtype(torch.int32).with_sizes([2, nt_dim, 4]))
        s_mass.setType(qkvg.type().with_dtype(torch.float32).with_sizes([2, nt_dim, 4]))
        return out, s_ids, s_mass


class _TileRoutedExploreEmitOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass, near_shift, half_qk):
        nt = ((qkvg.shape[1] + 15) // 16) * ((qkvg.shape[2] + 15) // 16)
        out = torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)
        e_ids = torch.empty(2, nt, 4, device=qkvg.device, dtype=torch.int32)
        return out, e_ids

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass, near_shift, half_qk):
        sz = _sizes4(qkvg)
        nt_dim = _tile_count_dim(sz[1], sz[2])
        out, e_ids = g.op(
            "FR_TileRoutedAttn",
            qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass,
            near_shift_i=near_shift, mode_i=1, emit_ids_i=1, half_qk_i=half_qk, outputs=2,
        )
        out.setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))
        e_ids.setType(qkvg.type().with_dtype(torch.int32).with_sizes([2, nt_dim, 4]))
        return out, e_ids


class _TileRoutedExploreOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass, near_shift, half_qk):
        return torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass, near_shift, half_qk):
        sz = _sizes4(qkvg)
        return g.op(
            "FR_TileRoutedAttn",
            qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass,
            near_shift_i=near_shift, mode_i=1, emit_ids_i=0, half_qk_i=half_qk,
        ).setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))


class _TileRoutedReuseOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, pqn, pkn, pq_loc, pk_loc, freq, reuse_ids, near_shift, half_qk):
        return torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, pq_loc, pk_loc, freq, reuse_ids, near_shift, half_qk):
        sz = _sizes4(qkvg)
        return g.op(
            "FR_TileRoutedAttn",
            qkvg, pqn, pkn, pq_loc, pk_loc, freq, reuse_ids,
            near_shift_i=near_shift, mode_i=2, emit_ids_i=0, half_qk_i=half_qk,
        ).setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))


class _RegionalATDOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, dk_hat: Tensor, dv: Tensor, gate: Tensor, s_pool: Tensor, s_read: Tensor) -> Tensor:
        return torch.empty_like(x)

    @staticmethod
    def symbolic(g, x, dk_hat, dv, gate, s_pool, s_read):
        return g.op("FR_RegionalATD", x, dk_hat, dv, gate, s_pool, s_read).setType(x.type())


# ---------------------------------------------------------------------------
# Graph binding & precomputed buffer installation
# ---------------------------------------------------------------------------

def _run_phase_crossing(cr: PhaseCrossing, s: Tensor, x_primary: Tensor) -> Tensor:
    v2_rms = 1 if getattr(cr, "rms_cond", False) else 0
    b_s, gelu_b = _PhaseCrossingOp.apply(x_primary, cr.norm_x.weight, cr.norm_x.bias, cr.exp_w_ph, cr.exp_b_ph, s, v2_rms)
    return (b_s.permute(0, 3, 1, 2) + cr.conv_s(gelu_b.permute(0, 3, 1, 2))).permute(0, 2, 3, 1)


def _run_bifocal_attn(blk: BifocalBlock, qkvg: Tensor) -> Tensor:
    ns = 4 if blk.near_shift else 0
    fs = 16 if blk.far_shift else 0
    hq = int(getattr(blk, "exp_half_qk", 1))
    if blk.n_near == 4:
        return _BifocalAttnOp.apply(qkvg, blk.exp_pqn, blk.exp_pkn, 4, ns, 0, hq, 32)
    return _BifocalAttnOp.apply(qkvg, blk.exp_pqn, blk.exp_pkn, blk.n_near, ns, fs, hq, 32, blk.exp_pqf, blk.exp_pkf)


def _run_dense_blocks(blks: list[nn.Module], x: Tensor, capture_after: set[int] | None = None) -> tuple[Tensor, dict[int, Tensor]]:
    captured: dict[int, Tensor] = {}
    for i, mod in enumerate(blks):
        if not isinstance(mod, BifocalBlock):
            if capture_after is not None and i in capture_after:
                captured[i] = x
            continue
        qn = 1 if getattr(mod, "qk_norm", False) else 0
        qkvg = _NormGemmOp.apply(x, mod.norm1.weight, mod.norm1.bias, mod.qkvg.weight, mod.qkvg.bias, 448, 0, qn)
        if getattr(mod, "smooth_q_gate", None) is not None and getattr(mod, "smooth_q_far_head", None) is not None:
            qkvg = _SmoothQueryOp.apply(
                qkvg, x, mod.norm1.weight, mod.norm1.bias, mod.exp_sq_w, mod.exp_sq_b, mod.n_near + mod.smooth_q_far_head
            )
        o = _run_bifocal_attn(mod, qkvg)
        h, z = _ProjFuseOp.apply(o, mod.proj.weight, mod.proj.bias, x, mod.norm2.weight, mod.norm2.bias, mod.ffn.fc1.weight, mod.ffn.fc1.bias, 256, 1)
        x = _SpatialFFNAddOp.apply(h, mod.ffn.exp_ln_w, mod.ffn.exp_ln_b, mod.ffn.exp_dw_w, mod.ffn.exp_dw_b, mod.ffn.exp_fc2_wt, mod.ffn.fc2.bias, z)
        if capture_after is not None and i in capture_after:
            captured[i] = x
    return x, captured


def _group_fwd_dense(group: FlashRelayGroup, x: Tensor) -> Tensor:
    raw = list(group.blocks)
    rms_cond = bool(getattr(group, "rms_cond", False))
    if group.mid_conv is not None:
        m = group.mid_idx
        pre = [b for b in raw[:m] if isinstance(b, BifocalBlock)]
        post = [b for b in raw[m:] if isinstance(b, BifocalBlock)]
        h, _ = _run_dense_blocks(pre, x) if pre else (x, {})
        hn = h.permute(0, 3, 1, 2)
        hc = _RMSConditionOp.apply(h).permute(0, 3, 1, 2) if rms_cond else hn
        h = (hn + group.mid_conv(hc)).permute(0, 2, 3, 1)
        h, _ = _run_dense_blocks(post, h) if post else (h, {})
    else:
        active = [b for b in raw if isinstance(b, BifocalBlock)]
        h, _ = _run_dense_blocks(active, x) if active else (x, {})
    hn = h.permute(0, 3, 1, 2)
    hc = _RMSConditionOp.apply(h).permute(0, 3, 1, 2) if rms_cond else hn
    return (hn + group.conv(hc)).permute(0, 2, 3, 1)


def _explore_needs_emit(roles: Mapping[int, str], exp_idx: int, n_blks: int) -> bool:
    for j in range(exp_idx + 1, n_blks):
        r = roles.get(j, "std")
        if r == "reuse":
            return True
        if r in ("seed", "explore"):
            return False
    return False


def _run_routed_block(
    blk: BifocalBlock, x: Tensor, role: str, emit_ids: bool,
    seed_state: tuple[Tensor, Tensor] | None, reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor | None]:
    qn = 1 if getattr(blk, "qk_norm", False) else 0
    qkvg = _NormGemmOp.apply(x, blk.norm1.weight, blk.norm1.bias, blk.qkvg.weight, blk.qkvg.bias, 448, 0, qn)
    ns = 4 if blk.near_shift else 0
    hq = int(getattr(blk, "exp_half_qk", 1))
    out_seed = seed_state
    out_reuse = reuse_ids
    if role == "seed":
        o, s_ids, s_mass = _TileRoutedSeedOp.apply(
            qkvg, blk.exp_pqn, blk.exp_pkn, blk.exp_iet_pq_loc, blk.exp_iet_pk_loc, blk.exp_iet_freq, ns, hq,
        )
        out_seed = (s_ids, s_mass)
        out_reuse = s_ids
    elif role == "explore":
        assert seed_state is not None
        if emit_ids:
            o, e_ids = _TileRoutedExploreEmitOp.apply(
                qkvg, blk.exp_pqn, blk.exp_pkn, blk.exp_iet_pq_loc, blk.exp_iet_pk_loc, blk.exp_iet_freq,
                seed_state[0], seed_state[1], ns, hq,
            )
            out_reuse = e_ids
        else:
            o = _TileRoutedExploreOp.apply(
                qkvg, blk.exp_pqn, blk.exp_pkn, blk.exp_iet_pq_loc, blk.exp_iet_pk_loc, blk.exp_iet_freq,
                seed_state[0], seed_state[1], ns, hq,
            )
    elif role == "reuse":
        assert reuse_ids is not None
        o = _TileRoutedReuseOp.apply(
            qkvg, blk.exp_pqn, blk.exp_pkn, blk.exp_iet_pq_loc, blk.exp_iet_pk_loc, blk.exp_iet_freq,
            reuse_ids, ns, hq,
        )
    else:
        o = _run_bifocal_attn(blk, qkvg)

    h, z = _ProjFuseOp.apply(
        o, blk.proj.weight, blk.proj.bias, x,
        blk.norm2.weight, blk.norm2.bias, blk.ffn.fc1.weight, blk.ffn.fc1.bias, 256, 1,
    )
    x = _SpatialFFNAddOp.apply(
        h, blk.ffn.exp_ln_w, blk.ffn.exp_ln_b, blk.ffn.exp_dw_w, blk.ffn.exp_dw_b,
        blk.ffn.exp_fc2_wt, blk.ffn.fc2.bias, z,
    )
    return x, out_seed, out_reuse


def _group_fwd_routed(group: FlashRelayGroup, x: Tensor) -> Tensor:
    roles = group.iet_roles
    rms_cond = bool(getattr(group, "rms_cond", False))
    n_blks = len(group.blocks)
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    h = x
    for i, blk in enumerate(group.blocks):
        if isinstance(blk, BifocalBlock):
            role = roles.get(i, "std")
            emit_ids = _explore_needs_emit(roles, i, n_blks) if role == "explore" else False
            h, seed_state, reuse_ids = _run_routed_block(blk, h, role, emit_ids, seed_state, reuse_ids)
        if group.mid_conv is not None and i + 1 == group.mid_idx:
            hn = h.permute(0, 3, 1, 2)
            hc = _RMSConditionOp.apply(h).permute(0, 3, 1, 2) if rms_cond else hn
            h = (hn + group.mid_conv(hc)).permute(0, 2, 3, 1)
    hn = h.permute(0, 3, 1, 2)
    hc = _RMSConditionOp.apply(h).permute(0, 3, 1, 2) if rms_cond else hn
    return (hn + group.conv(hc)).permute(0, 2, 3, 1)


def _run_g5_blocks(
    blocks: list[BifocalBlock], x: Tensor, capture_idxs: set[int], g5_roles: Mapping[int, str],
) -> tuple[Tensor, dict[int, Tensor]]:
    n_blks = len(blocks)
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    cap: dict[int, Tensor] = {}
    h = x
    for i, blk in enumerate(blocks):
        role = g5_roles.get(i, "std")
        emit_ids = _explore_needs_emit(g5_roles, i, n_blks) if role == "explore" else False
        h, seed_state, reuse_ids = _run_routed_block(blk, h, role, emit_ids, seed_state, reuse_ids)
        if i in capture_idxs:
            cap[i] = h
    return h, cap


def _run_regional_atd(mod: RegionalFlashATD, x: Tensor) -> Tensor:
    return _RegionalATDOp.apply(x, mod.exp_dk_hat, mod.exp_dv, mod.exp_gate, mod.exp_s_pool, mod.exp_s_read)


def _attach_iet_tables(blk: BifocalBlock) -> None:
    """Attach resolution-independent intra-tile Fourier tables and 2D frequencies [2, 4, 2]."""
    assert isinstance(blk, BifocalBlock) and blk.far_pos is not None
    pq_loc, pk_loc, *_ = _fourier_local_and_axis(blk.far_pos, 1, 1)
    freq = blk.far_pos.frequency.float().contiguous().detach()
    blk.register_buffer("exp_iet_pq_loc", pq_loc.half().contiguous().detach(), persistent=False)
    blk.register_buffer("exp_iet_pk_loc", pk_loc.float().contiguous().detach(), persistent=False)
    blk.register_buffer("exp_iet_freq", freq, persistent=False)



def _contour_trt_fwd(self: FlashRelay, rgb: Tensor) -> Tensor:
    feat = (rgb - self.mean).half()

    raw_full_nhwc = self.stem_full(feat).permute(0, 2, 3, 1)
    full_nhwc, pack0_nhwc, pack1_nhwc = _StemPackRawOp.apply(feat, raw_full_nhwc)
    first = self.stem_pack(pack0_nhwc.permute(0, 3, 1, 2))
    state = first.permute(0, 2, 3, 1)
    s_state = self.stem_pack(pack1_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    for g_idx, group in enumerate(self.groups):
        assert isinstance(group, FlashRelayGroup)
        if group.iet_roles:
            state = _group_fwd_routed(group, state)
        else:
            state = _group_fwd_dense(group, state)
        if g_idx == 0:
            s_state = _run_phase_crossing(self.cross_g0, s_state, state)
        elif g_idx == 2:
            s_state = _run_phase_crossing(self.cross_g2, s_state, state)
            state = _ReverseProjAddOp.apply(
                s_state, self.rev_proj_g2.weight, self.rev_proj_g2.bias, state, 1
            )
        elif g_idx == 4:
            h_s = _NormGemmOp.apply(
                s_state,
                self.side_norm_g4.weight,
                self.side_norm_g4.bias,
                self.side_ffn_g4.fc1.weight,
                self.side_ffn_g4.fc1.bias,
                256,
                1,
            )
            s_state = _SpatialFFNAddOp.apply(
                h_s,
                self.side_ffn_g4.exp_ln_w,
                self.side_ffn_g4.exp_ln_b,
                self.side_ffn_g4.exp_dw_w,
                self.side_ffn_g4.exp_dw_b,
                self.side_ffn_g4.exp_fc2_wt,
                self.side_ffn_g4.fc2.bias,
                s_state,
            )
            s_state = _run_phase_crossing(self.cross_g4, s_state, state)
            state = _ReverseProjAddOp.apply(
                s_state, self.rev_proj_g4.weight, self.rev_proj_g4.bias, state, 1
            )
            state = _run_regional_atd(self.atd_g4, state)

    sn = state.permute(0, 3, 1, 2)
    sc = _RMSConditionOp.apply(state).permute(0, 3, 1, 2)
    y_state = (sn + self.mid_conv_g5(sc)).permute(0, 2, 3, 1)
    dy = self.chart_d(y_state)
    z0 = _ChartBridgeOp.apply(dy, full_nhwc, self.chart_e.weight)

    base_g5 = [blk for blk in self.g5_blocks if isinstance(blk, BifocalBlock)]
    alpha_u = float(self.exp_alpha_u)
    h13, cap = _run_g5_blocks(base_g5, z0, {3, 7, 11}, self.g5_roles)
    x5_prime = _MultiTapReadoutOp.apply(
        y_state,
        z0,
        cap[3],
        cap[7],
        cap[11],
        self.exp_multitap_w,
        h13,
        alpha_u,
    )

    xn5 = x5_prime.permute(0, 3, 1, 2)
    xc5 = _RMSConditionOp.apply(x5_prime).permute(0, 3, 1, 2)
    g_state = (xn5 + self.conv_g5(xc5)).permute(0, 2, 3, 1)

    body = self.conv_after(_RMSConditionOp.apply(g_state).permute(0, 3, 1, 2)) + first
    body, _ = _run_g5_blocks(list(self.refine), body.permute(0, 2, 3, 1), set(), {})
    source = _ExtendOp.apply(_RMSConditionOp.apply(body))
    lift = _nhwc_conv(source, self.lift_w, self.lift_b)
    lanes = _WeaveOp.apply(lift, full_nhwc, rgb)
    mix = self.finish.mix(lanes.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    read = _CodesOp.apply(lanes, mix)
    controls = _nhwc_conv(read, self.read_w, self.read_b)
    return _OutputOp.apply(rgb, controls)


@torch.no_grad()
def install_trt_export(model: FlashRelay) -> tuple[FlashRelay, dict[str, int]]:
    """Fold training wrappers, materialize FP16 TRT buffers, and attach the Contour TRT forward."""
    model.eval().requires_grad_(False)
    model = model.prepare_for_export()
    total_blks = hq_cnt = w8_cnt = w32_cnt = 0
    for m in model.modules():
        if isinstance(m, BifocalBlock):
            total_blks += 1
            if m.n_far == 0:
                w8_cnt += 1
            else:
                w32_cnt += 1
            pqn, pkn = m.near_pos.factors_rect(8, 8)
            m.register_buffer("exp_pqn", pqn.half().contiguous().detach(), persistent=False)
            m.register_buffer("exp_pkn", pkn.half().contiguous().detach(), persistent=False)
            if m.n_far > 0 and m.far_pos is not None:
                pqf, pkf = m.far_pos.factors_rect(32, 32)
                m.register_buffer("exp_pqf", pqf.half().contiguous().detach(), persistent=False)
                m.register_buffer("exp_pkf", pkf.half().contiguous().detach(), persistent=False)
            else:
                m.register_buffer(
                    "exp_pqf",
                    torch.zeros((1, 1, 8), dtype=torch.float16, device=pqn.device),
                    persistent=False,
                )
                m.register_buffer(
                    "exp_pkf",
                    torch.zeros((1, 1, 8), dtype=torch.float16, device=pqn.device),
                    persistent=False,
                )
            if not getattr(m, "qk_norm", False):
                raise ValueError("Packed kernels require QK normalization throughout")
            m.exp_half_qk = 1
            hq_cnt += 1
            m.register_buffer("exp_proj_wt", m.proj.weight.t().half().contiguous().detach(), persistent=False)
            if m.smooth_q_gate is not None:
                m.register_buffer(
                    "exp_sq_w", m.smooth_q_gate.weight.detach().squeeze(0).half().contiguous(), persistent=False
                )
                assert m.smooth_q_gate.bias is not None
                m.register_buffer("exp_sq_b", m.smooth_q_gate.bias.detach().half().contiguous(), persistent=False)
            m.ffn.register_buffer("exp_ln_w", m.ffn.norm_g.weight.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_ln_b", m.ffn.norm_g.bias.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer(
                "exp_dw_w", m.ffn.dw.weight.squeeze(1).permute(1, 2, 0).float().contiguous().detach(), persistent=False
            )
            m.ffn.register_buffer("exp_dw_b", m.ffn.dw.bias.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_fc2_wt", m.ffn.fc2.weight.t().half().contiguous().detach(), persistent=False)
        elif isinstance(m, PhaseCrossing):
            w = m.proj_x.weight.detach().half()
            b_ = m.proj_x.bias.detach().half()
            m.register_buffer("exp_w_ph", torch.stack([w[ph::4] for ph in range(4)], dim=0).contiguous(), persistent=False)
            m.register_buffer("exp_b_ph", torch.stack([b_[ph::4] for ph in range(4)], dim=0).contiguous(), persistent=False)

    sf = model.side_ffn_g4
    sf.register_buffer("exp_ln_w", sf.norm_g.weight.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_ln_b", sf.norm_g.bias.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_dw_w", sf.dw.weight.squeeze(1).permute(1, 2, 0).float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_dw_b", sf.dw.bias.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_fc2_wt", sf.fc2.weight.t().half().contiguous().detach(), persistent=False)

    w0 = (0.5 * model.synth_0.weight.detach()).half().contiguous()
    w1 = (0.5 * model.synth_1.weight.detach()).half().contiguous()
    w13 = (0.25 * model.g5_proj13.weight.detach()).half().contiguous()
    model.register_buffer("exp_multitap_w", torch.stack([w0, w1, w13], dim=0).contiguous(), persistent=False)
    model.exp_alpha_u = float(1.0 + 0.5 * torch.tanh(model.cell2_theta.detach().float()).item())

    iet_cnt = 0
    for grp in model.groups:
        assert isinstance(grp, FlashRelayGroup)
        for idx in grp.iet_roles:
            blk = grp.blocks[idx]
            assert isinstance(blk, BifocalBlock)
            _attach_iet_tables(blk)
            iet_cnt += 1
    for idx in model.g5_roles:
        blk = model.g5_blocks[idx]
        assert isinstance(blk, BifocalBlock)
        _attach_iet_tables(blk)
        iet_cnt += 1

    atd = model.atd_g4
    dk_hat, dv, s_pool, s_read, g_eff = atd.effective_params()
    atd.register_buffer("exp_dk_hat", dk_hat.half().contiguous().detach(), persistent=False)
    atd.register_buffer("exp_dv", dv.float().contiguous().detach(), persistent=False)
    atd.register_buffer("exp_gate", g_eff.float().contiguous().detach(), persistent=False)
    atd.register_buffer("exp_s_pool", s_pool.float().contiguous().detach(), persistent=False)
    atd.register_buffer("exp_s_read", s_read.float().contiguous().detach(), persistent=False)

    for name, (w, b) in (
        ("lift", model.finish.context.kernel()),
        ("read", model.finish.kernels()),
    ):
        if name == "lift":
            # PyTorch pixel_shuffle reads 4*c+p; CUDA reads contiguous phase 32*p+c.
            order = torch.arange(128, device=w.device).view(32, 4).T.reshape(-1)
            w, b = w[order], b[order]
        model.register_buffer(name + "_w", w.half().contiguous(), persistent=False)
        model.register_buffer(name + "_b", b.half().contiguous(), persistent=False)

    model.forward = MethodType(_contour_trt_fwd, model)
    for name, p in model.named_parameters():
        if p.is_floating_point():
            p.data = p.data.half()
    for name, p in [*model.named_parameters(), *model.named_buffers()]:
        if p.is_floating_point() and not torch.isfinite(p).all().item():
            raise UserError(f"Model parameter or buffer {name!r} overflowed to non-finite values in FP16.")
    if (total_blks, hq_cnt, iet_cnt) != (48, 48, 9):
        raise ValueError(f"Expected 48 normalized blocks and 9 routed blocks, got {(total_blks, hq_cnt, iet_cnt)}")
    return model, {
        "blocks": total_blks,
        "w8": w8_cnt,
        "w32": w32_cnt,
        "half_qk": hq_cnt,
        "iet": iet_cnt,
        "atd": 1,
    }


def _untie_constants(g: onnx.GraphProto) -> None:
    """Undo ONNX constant deduplication before mutating packed weights."""
    values = {p.name: p for p in g.initializer}
    killed: set[str] = set()
    keep = []
    for n in g.node:
        if n.op_type == "Identity" and n.input[0] in values:
            name = n.output[0]
            buf = g.initializer.add()
            buf.CopyFrom(values[n.input[0]])
            buf.name = name
            values[name] = buf
            killed.add(name)
        else:
            keep.append(n)
    if killed:
        del g.node[:]
        g.node.extend(keep)
        left = [v for v in g.value_info if v.name not in killed]
        del g.value_info[:]
        g.value_info.extend(left)


def _rewrite_stem_pad(model: onnx.ModelProto) -> None:
    g = model.graph
    nodes = list(g.node)
    init_map = {t.name: t for t in g.initializer}
    cmap: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n.input:
            cmap.setdefault(inp, []).append(idx)

    def _downstream_convs(start_names: tuple[str, ...]) -> list[onnx.NodeProto]:
        convs: list[onnx.NodeProto] = []
        queue = list(start_names)
        visited: set[str] = set()
        while queue:
            tname = queue.pop(0)
            if tname in visited:
                continue
            visited.add(tname)
            for cidx in cmap.get(tname, ()):
                cnode = nodes[cidx]
                if cnode.op_type == "Conv":
                    convs.append(cnode)
                elif cnode.op_type in ("Transpose", "Cast", "Identity"):
                    queue.extend(cnode.output)
        return convs

    id_map = {
        n.output[0]: n.input[0]
        for n in nodes
        if n.op_type == "Identity" and len(n.input) >= 1 and len(n.output) >= 1
    }

    def _resolve_init(name: str) -> str:
        while name in id_map:
            name = id_map[name]
        return name

    stem_rewritten = 0
    padded_w: set[str] = set()
    for n in nodes:
        if n.op_type == "FR_StemPackRaw" and len(n.output) == 3:
            n.op_type = "FR_StemPack"
            stem_rewritten += 1
            p0_name, p1_name = n.output[1], n.output[2]
            for cnode in _downstream_convs((p0_name, p1_name)):
                if len(cnode.input) >= 2:
                    wname = _resolve_init(cnode.input[1])
                    if wname in init_map and wname not in padded_w:
                        w_arr = nh.to_array(init_map[wname])
                        if w_arr.ndim == 4 and w_arr.shape[1] == 76:
                            w80 = np.zeros(
                                (w_arr.shape[0], 80, w_arr.shape[2], w_arr.shape[3]),
                                dtype=w_arr.dtype,
                            )
                            w80[:, :76, :, :] = w_arr
                            init_map[wname].CopyFrom(nh.from_array(w80, name=wname))
                            padded_w.add(wname)
            for vi in g.value_info:
                if vi.name in (p0_name, p1_name):
                    dims = vi.type.tensor_type.shape.dim
                    if len(dims) == 4 and dims[3].dim_value == 76:
                        dims[3].dim_value = 80

    if stem_rewritten != 1 or not padded_w:
        raise ValueError("Did not lower stem or find PU2 weights")

_PACKED_GEMM_SITES = {
    "FR_NormGemm":      ((3, 0),),
    "FR_ProjFuse":      ((1, 0), (6, 0)),
    "FR_SpatialFFNAdd": ((5, 1),),
    "FR_SpatialFFNSub": ((5, 1),),
}

_PACKED_OP_NAME = {
    "FR_NormGemm":      "FR_NormGemmPacked",
    "FR_ProjFuse":      "FR_ProjFusePacked",
    "FR_SpatialFFNAdd": "FR_SpatialFFNAddPacked",
    "FR_SpatialFFNSub": "FR_SpatialFFNSubPacked",
}


def _mma_perm32_idx(n: int) -> np.ndarray:
    assert n % 32 == 0
    return np.arange(n).reshape(-1, 4, 4, 2).transpose(0, 2, 1, 3).reshape(-1)


def _pack_mma_cols32(w: np.ndarray, axis: int) -> np.ndarray:
    assert w.dtype == np.float16 and w.shape[axis] % 32 == 0, f"Bad weight: {w.shape} {w.dtype}"
    return np.take(w, _mma_perm32_idx(w.shape[axis]), axis=axis).copy(order="C")


def _get_int_attr(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    return default


def _qknorm_col_perm448() -> np.ndarray:
    """Offline 448-col permutation for fused bounded Q/K norm: 8x[24 Q/K + 8 Gate] + 128 V + 64 Gate."""
    idx: list[int] = []
    for h in range(8):
        idx.extend(range(h * 24, (h + 1) * 24))
        idx.extend(range(320 + h * 8, 320 + (h + 1) * 8))
    idx.extend(range(192, 320))
    idx.extend(range(384, 448))
    return np.asarray(idx, dtype=np.int64)


def _pack_gemm_weights(model: onnx.ModelProto, pack_qk: bool = True, pack_v: bool = True) -> dict[str, int]:
    g = model.graph
    tensors = {p.name: p for p in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    tensors[n.output[0]] = a.t

    id_map = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}

    def resolve(nm: str) -> str:
        while nm in id_map:
            nm = id_map[nm]
        return nm

    consumers: dict[str, list[onnx.NodeProto]] = {}
    for n in g.node:
        if n.op_type == "Identity":
            continue
        for x in n.input:
            consumers.setdefault(resolve(x), []).append(n)
    uses = Counter(resolve(x) for n in g.node if n.op_type != "Identity" for x in n.input)

    elig_ng_ids: set[int] = set()
    elig_cons_ids: set[int] = set()
    elig_qkn: dict[int, bool] = {}
    for n in g.node:
        if n.op_type != "FR_NormGemm":
            continue
        if _get_int_attr(n, "n_out", 448) != 448 or _get_int_attr(n, "do_gelu", 0) != 0:
            continue
        cs = consumers.get(n.output[0], [])
        if len(cs) != 1:
            continue
        cnode = cs[0]
        sq_node: onnx.NodeProto | None = None
        if cnode.op_type == "FR_SmoothQuery":
            sq_cs = consumers.get(cnode.output[0], [])
            if len(sq_cs) != 1:
                continue
            sq_node = cnode
            cnode = sq_cs[0]
        if cnode.op_type == "FR_BifocalAttn":
            if _get_int_attr(cnode, "far_ws", 32) == 32:
                elig_ng_ids.add(id(n))
                elig_cons_ids.add(id(cnode))
                elig_qkn[id(n)] = bool(_get_int_attr(n, "qk_norm", 0))
                if sq_node is not None and pack_qk:
                    _set_int_attr(sq_node, "pack_qk", 1)
        elif cnode.op_type == "FR_TileRoutedAttn":
            elig_ng_ids.add(id(n))
            elig_cons_ids.add(id(cnode))
            elig_qkn[id(n)] = bool(_get_int_attr(n, "qk_norm", 0))

    p128 = _mma_perm32_idx(128)
    p_qkn = _qknorm_col_perm448()
    v_bias_targets: dict[tuple[str, bool], list[onnx.NodeProto]] = {}
    for n in g.node:
        if id(n) in elig_ng_ids:
            qkn = elig_qkn.get(id(n), False)
            if pack_v or qkn:
                v_bias_targets.setdefault((resolve(n.input[4]), qkn), []).append(n)

    permuted_biases = cloned_biases = 0
    orig_biases: dict[str, np.ndarray] = {}
    for (rb, qkn), ng_nodes in v_bias_targets.items():
        all_cons = consumers.get(rb, [])
        if rb not in orig_biases:
            orig_biases[rb] = nh.to_array(tensors[rb]).copy()
        b_arr = orig_biases[rb]
        assert b_arr.shape == (448,) and b_arr.dtype == np.float16
        if qkn:
            b_perm = b_arr[p_qkn].copy()
            if pack_v:
                b_perm[256:384] = b_perm[256:384][p128]
        else:
            b_perm = b_arr.copy()
            if pack_v:
                b_perm[192:320] = b_arr[192:320][p128]
        if len(all_cons) == len(ng_nodes):
            tensors[rb].CopyFrom(nh.from_array(b_perm, name=tensors[rb].name))
            permuted_biases += 1
        else:
            clone_name = f"{rb}__packed_v_q{int(qkn)}_bias"
            g.initializer.append(nh.from_array(b_perm, name=clone_name))
            for ng in ng_nodes:
                ng.input[4] = clone_name
            cloned_biases += 1

    packed_w = packed_qk_pairs = packed_v_pairs = 0
    packed_cache: dict[tuple[str, int, bool, bool], str] = {}
    orig_arrays: dict[str, np.ndarray] = {}
    for n in g.node:
        if n.op_type in _PACKED_GEMM_SITES:
            is_elig = id(n) in elig_ng_ids
            pack_v_flag = bool(is_elig and pack_v)
            qkn_flag = bool(is_elig and elig_qkn.get(id(n), False))
            for slot, axis in _PACKED_GEMM_SITES[n.op_type]:
                name = resolve(n.input[slot])
                if name not in tensors:
                    raise RuntimeError(f"Expected constant weight tensor {name!r} for {n.op_type}.")
                cache_key = (name, axis, pack_v_flag, qkn_flag)
                if cache_key in packed_cache:
                    n.input[slot] = packed_cache[cache_key]
                    continue
                if name not in orig_arrays:
                    orig_arrays[name] = nh.to_array(tensors[name]).copy()
                w = orig_arrays[name]
                if w.ndim != 2 or w.shape[1 - axis] != 128 or w.dtype != np.float16 or w.shape[axis] % 32 != 0:
                    raise RuntimeError(f"Unexpected weight shape/dtype for {name!r}: {w.shape} {w.dtype}")
                if qkn_flag:
                    if axis != 0 or w.shape[0] != 448:
                        raise RuntimeError(f"Unexpected QK-norm weight shape for {name!r}: {w.shape}")
                    w_qkn = w[p_qkn]
                    w_out = _pack_mma_cols32(w_qkn, axis)
                    if pack_v_flag:
                        w_out[256:384] = w_qkn[256:384]
                    w_out = w_out.copy(order="C")
                elif pack_v_flag:
                    if axis != 0 or w.shape[0] != 448:
                        raise RuntimeError(f"Unexpected packed-V weight shape for {name!r}: {w.shape}")
                    w_out = _pack_mma_cols32(w, axis)
                    w_out[192:320] = w[192:320]
                    w_out = w_out.copy(order="C")
                else:
                    w_out = _pack_mma_cols32(w, axis)

                if uses[name] == 1:
                    p = tensors[name]
                    p.CopyFrom(nh.from_array(w_out, name=p.name))
                    packed_cache[cache_key] = n.input[slot]
                else:
                    clone_name = f"{name}__packed_a{axis}_v{int(pack_v_flag)}_q{int(qkn_flag)}"
                    g.initializer.append(nh.from_array(w_out, name=clone_name))
                    n.input[slot] = clone_name
                    packed_cache[cache_key] = clone_name
                packed_w += 1
            if is_elig and pack_qk:
                n.op_type = "FR_NormGemmAttn"
                packed_qk_pairs += 1
            else:
                n.op_type = _PACKED_OP_NAME[n.op_type]
            if is_elig and pack_v:
                packed_v_pairs += 1
        elif id(n) in elig_cons_ids:
            if n.op_type == "FR_BifocalAttn":
                n.op_type = "FR_BifocalAttnFast" if (pack_qk and pack_v) else ("FR_BifocalAttnQK" if pack_qk else n.op_type)
            elif n.op_type == "FR_TileRoutedAttn":
                n.op_type = "FR_TileRoutedAttnFast" if (pack_qk and pack_v) else ("FR_TileRoutedAttnQK" if pack_qk else n.op_type)

    return {
        "packed_weights": packed_w,
        "eligible_pairs": len(elig_ng_ids),
        "packed_qk_pairs": packed_qk_pairs,
        "packed_v_pairs": packed_v_pairs,
        "permuted_biases": permuted_biases,
        "cloned_biases": cloned_biases,
    }


_HWC8_PLUGIN_OPS = frozenset(
    {
        "FR_StemPack",
        "FR_NormGemmAttn",
        "FR_NormGemmPacked",
        "FR_BifocalAttn",
        "FR_BifocalAttnQK",
        "FR_BifocalAttnV",
        "FR_BifocalAttnFast",
        "FR_TileRoutedAttn",
        "FR_TileRoutedAttnQK",
        "FR_TileRoutedAttnV",
        "FR_TileRoutedAttnFast",
        "FR_FusedFFNAdd",
        "FR_FusedFFNSub",
        "FR_SpatialFFNAddPacked",
        "FR_SpatialFFNSubPacked",
        "FR_PhaseCrossing",
        "FR_RMSCondition",
        "FR_SmoothQuery",
        "FR_ReverseProjAdd",
        "FR_RegionalATD",
        "FR_ChartBridge",
        "FR_MultiTapReadout",
        "FR_TailPackInputs",
        "FR_TailFuseAndHaar",
        "FR_DetailHeadPack",
        "FR_DetailHeadGate",
        "FR_BicubicOutput",
    }
)


def _set_int_attr(node: onnx.NodeProto, name: str, value: int) -> None:
    for a in node.attribute:
        if a.name == name:
            a.i = int(value)
            return
    node.attribute.append(oh.make_attribute(name, int(value)))


def _fuse_ffn_graph(model: onnx.ModelProto) -> dict[str, int]:
    """Fuse FR_ProjFusePacked + FR_SpatialFFN{Add,Sub}Packed into FR_FusedFFN{Add,Sub}."""
    g = model.graph
    nodes = list(g.node)
    consumers: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n.input:
            consumers.setdefault(inp, []).append(idx)

    skip: set[int] = set()
    fused_add = fused_sub = 0
    for idx, n in enumerate(nodes):
        if idx in skip:
            continue
        if n.op_type == "FR_ProjFusePacked" and len(n.output) == 2:
            if _get_int_attr(n, "n_out", 256) == 256 and _get_int_attr(n, "do_gelu", 1) == 1:
                h_out, z_out = n.output[0], n.output[1]
                c_h = consumers.get(h_out, [])
                c_z = consumers.get(z_out, [])
                if len(c_h) == 1 and len(c_z) == 1 and c_h[0] == c_z[0]:
                    ff_idx = c_h[0]
                    fn = nodes[ff_idx]
                    if (
                        fn.op_type in ("FR_SpatialFFNAddPacked", "FR_SpatialFFNSubPacked")
                        and fn.input[0] == h_out
                        and fn.input[7] == z_out
                    ):
                        is_sub = fn.op_type == "FR_SpatialFFNSubPacked"
                        inps = list(n.input[:8]) + list(fn.input[1:7]) + ([fn.input[8]] if is_sub else [])
                        op = "FR_FusedFFNSub" if is_sub else "FR_FusedFFNAdd"
                        nodes[ff_idx] = oh.make_node(op, inps, list(fn.output), name=f"{n.name}__fused_ffn")
                        skip.add(idx)
                        if is_sub:
                            fused_sub += 1
                        else:
                            fused_add += 1

    new_nodes = [n for idx, n in enumerate(nodes) if idx not in skip]
    del g.node[:]
    g.node.extend(new_nodes)
    return {"fused_ffn_add": fused_add, "fused_ffn_sub": fused_sub}


def _fuse_transformer_blocks(model: onnx.ModelProto) -> dict[str, int]:
    """Fuse FR_NormGemmAttn + FR_BifocalAttnFast + FR_FusedFFN{Add,Sub} into FR_TransformerBlock{Add,Sub}."""
    g = model.graph
    nodes = list(g.node)
    consumers: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n.input:
            consumers.setdefault(inp, []).append(idx)

    skip: set[int] = set()
    sb_add = sb_sub = sb_iet = 0
    for idx, n in enumerate(nodes):
        if idx in skip or n.op_type != "FR_NormGemmAttn":
            continue
        qkvg = n.output[0]
        c_q = consumers.get(qkvg, [])
        if len(c_q) != 1:
            continue
        bi_idx = c_q[0]
        bi = nodes[bi_idx]
        if bi.op_type == "FR_TileRoutedAttnFast" and bi.input[0] == qkvg:
            near_shift = _get_int_attr(bi, "near_shift", 0)
            mode = _get_int_attr(bi, "mode", 0)
            emit_ids = _get_int_attr(bi, "emit_ids", 1)
            hwc8 = _get_int_attr(bi, "hwc8", 0)
            half_qk = _get_int_attr(bi, "half_qk", 1)
            qk_norm = _get_int_attr(n, "qk_norm", 0)
            inps = list(n.input[:5]) + list(bi.input[1:])
            iet_attrs: dict[str, int] = dict(
                near_shift=near_shift,
                mode=mode,
                emit_ids=emit_ids,
                pack_qk=1,
                v_perm=1,
                hwc8=hwc8,
                half_qk=half_qk,
            )
            if qk_norm:
                iet_attrs["qk_norm"] = 1
            nodes[bi_idx] = oh.make_node(
                "FR_TileRoutedBlock",
                inps,
                list(bi.output),
                name=f"{n.name}__routed_block",
                **iet_attrs,
            )
            skip.add(idx)
            sb_iet += 1
            continue
        sq_idx: int | None = None
        sq_head = -1
        sq_inps: list[str] = []
        if bi.op_type == "FR_SmoothQuery" and bi.input[0] == qkvg:
            c_sq = consumers.get(bi.output[0], [])
            if len(c_sq) != 1:
                continue
            sq_idx = bi_idx
            sq_head = _get_int_attr(bi, "head_idx", 2)
            sq_inps = [bi.input[4], bi.input[5]]
            bi_idx = c_sq[0]
            bi = nodes[bi_idx]
            if bi.op_type != "FR_BifocalAttnFast" or bi.input[0] != nodes[sq_idx].output[0]:
                continue
        elif bi.op_type != "FR_BifocalAttnFast" or bi.input[0] != qkvg:
            continue
        o_out = bi.output[0]
        c_o = consumers.get(o_out, [])
        if len(c_o) != 1:
            continue
        ff_idx = c_o[0]
        ff = nodes[ff_idx]
        if (
            ff.op_type not in ("FR_FusedFFNAdd", "FR_FusedFFNSub")
            or ff.input[0] != o_out
            or ff.input[3] != n.input[0]
        ):
            continue

        is_sub = ff.op_type == "FR_FusedFFNSub"
        n_near = _get_int_attr(bi, "n_near", 4 if len(bi.input) == 3 else 2)
        near_shift = _get_int_attr(bi, "near_shift", 0)
        far_shift = _get_int_attr(bi, "far_shift", 0)
        half_qk = _get_int_attr(bi, "half_qk", 1)
        hwc8 = _get_int_attr(bi, "hwc8", 0)
        qk_norm = _get_int_attr(n, "qk_norm", 0)

        inps = list(n.input[:5]) + list(bi.input[1:])
        inps += [ff.input[1], ff.input[2]] + list(ff.input[4:14])
        if is_sub:
            inps.append(ff.input[14])
        if sq_head >= 0:
            inps.extend(sq_inps)

        op = "FR_TransformerBlockSub" if is_sub else "FR_TransformerBlockAdd"
        sb_attrs: dict[str, int] = dict(
            n_near=n_near,
            near_shift=near_shift,
            far_shift=far_shift,
            half_qk=half_qk,
            pack_qk=1,
            v_perm=1,
            hwc8=hwc8,
            rev=0,
        )
        if qk_norm:
            sb_attrs["qk_norm"] = 1
        if sq_head >= 0:
            sb_attrs["smooth_q_head"] = sq_head
        nodes[ff_idx] = oh.make_node(
            op,
            inps,
            list(ff.output),
            name=f"{n.name}__block",
            **sb_attrs,
        )
        skip.add(idx)
        skip.add(bi_idx)
        if sq_idx is not None:
            skip.add(sq_idx)
        if is_sub:
            sb_sub += 1
        else:
            sb_add += 1

    new_nodes = [n for idx, n in enumerate(nodes) if idx not in skip]

    # Tag alternating ping-pong band traversal (`rev=0/1`) along sequential fused block chains
    out_rev: dict[str, int] = {}
    rev_count = 0
    for n in new_nodes:
        if n.op_type in ("FR_TransformerBlockAdd", "FR_TransformerBlockSub"):
            prev_rev = out_rev.get(n.input[0])
            rv = (1 - prev_rev) if prev_rev is not None else 0
            _set_int_attr(n, "rev", rv)
            out_rev[n.output[0]] = rv
            if rv:
                rev_count += 1

    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    return {
        "fused_blocks_add": sb_add,
        "fused_blocks_sub": sb_sub,
        "fused_routed_blocks": sb_iet,
        "pingpong_rev": rev_count,
    }


_RMS_FUSE_PRODUCERS = frozenset(
    {
        "FR_TransformerBlockAdd",
        "FR_FusedFFNAdd",
        "FR_MultiTapReadout",
        "FR_RegionalATD",
    }
)


def _fuse_rms_condition_graph(model: onnx.ModelProto) -> dict[str, int]:
    """Fuse eligible producer -> FR_RMSCondition edges into dual-output `out_rms=1` producers."""
    g = model.graph
    nodes = list(g.node)
    prod_of: dict[str, int] = {}
    for idx, n in enumerate(nodes):
        if len(n.output) == 1:
            prod_of[n.output[0]] = idx

    drop: set[int] = set()
    fused_counts: dict[str, int] = {}
    for idx, n in enumerate(nodes):
        if n.op_type != "FR_RMSCondition" or len(n.input) != 1 or len(n.output) != 1:
            continue
        pidx = prod_of.get(n.input[0])
        if pidx is None:
            continue
        pnode = nodes[pidx]
        if pnode.op_type not in _RMS_FUSE_PRODUCERS or len(pnode.output) != 1:
            continue
        if _get_int_attr(pnode, "hwc8", 0) != _get_int_attr(n, "hwc8", 0):
            continue
        _set_int_attr(pnode, "out_rms", 1)
        pnode.output.append(n.output[0])
        drop.add(idx)
        fused_counts[pnode.op_type] = fused_counts.get(pnode.op_type, 0) + 1

    if drop:
        kept = [n for idx, n in enumerate(nodes) if idx not in drop]
        del g.node[:]
        g.node.extend(kept)
        del g.value_info[:]
    return {"rms_fused": len(drop), "rms_fused_by_op": fused_counts}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()



def check_contour_attention(g: onnx.GraphProto, *, packed: bool) -> None:
    dense = ("FR_TransformerBlockAdd", "FR_TransformerBlockSub")
    routed = "FR_TileRoutedBlock"
    ffn = "FR_FusedFFNAdd"
    allowed = {
        "FR_StemPack",
        "FR_PhaseCrossing",
        ffn,
        "FR_ReverseProjAdd",
        "FR_NormGemmPacked",
        "FR_SpatialFFNAddPacked",
        "FR_RegionalATD",
        "FR_ChartBridge",
        "FR_MultiTapReadout",
        "FR_RMSCondition",
        "FR_ContourExtend",
        "FR_ContourWeave",
        "FR_ContourCodes",
        "FR_ContourOutput",
        *dense,
        routed,
    }
    counts = collections.Counter(n.op_type for n in g.node)
    if (counts[dense[0]], counts[dense[1]], counts[routed]) != (39, 0, 9):
        raise ValueError("Expected exactly 39 Add, 0 Sub and 9 routed blocks")
    for op in ("FR_ContourExtend", "FR_ContourWeave", "FR_ContourCodes", "FR_ContourOutput"):
        if counts[op] != 1:
            raise ValueError("Expected native exit: " + op)
    seen: dict[str, list[str]] = collections.defaultdict(list)
    for n in g.node:
        for source in n.input:
            seen[source].append(n.op_type)
    ends = [n for n in g.node if n.op_type in (dense[0], ffn)]
    stops = [n for n in g.node if n.op_type == "FR_RMSCondition"]
    if len(stops) != 1 or [seen[n.output[0]] for n in stops] != [["Transpose"]]:
        raise ValueError("Missing pre-conv_after RMS conditioning")
    expected = [ends[i] for i in (2, 6, 12, 15, 19, 25, 32)]
    expected += [n for n in g.node if n.op_type in ("FR_RegionalATD", "FR_MultiTapReadout")]
    expected.append(ends[47])
    observed = [n for n in g.node if any(a.name == "out_rms" and a.i == 1 for a in n.attribute)]
    if (
        len(expected) != 10
        or observed != expected
        or any(
            len(n.output) != 2
            or seen[n.output[1]] != (["FR_ContourExtend"] if n is expected[-1] else ["Transpose"])
            for n in expected
        )
    ):
        raise ValueError("Missing or misplaced fused conditioning")
    want_ffn_inputs = 18 if packed else 14
    if sum(n.op_type == ffn and len(n.input) == want_ffn_inputs for n in g.node) != 9:
        raise ValueError("Missing or unpacked routed FFNs")
    for n in g.node:
        if n.op_type.startswith("FR") and (n.domain or n.op_type not in allowed):
            raise ValueError("Unsupported plugin: " + n.op_type)
        if n.op_type not in (*dense, routed):
            continue
        attrs = {a.name: a for a in n.attribute}
        if len(attrs) != len(n.attribute):
            raise ValueError("Duplicate attributes: " + n.op_type)
        required: dict[str, tuple[int, ...]] = dict(
            half_qk=(1,), pack_qk=(1,), qk_norm=(1,), v_perm=(1,), hwc8=(0,)
        )
        if n.op_type in dense:
            required["n_near"] = (1, 2, 4)
        for name, values in required.items():
            a = attrs.get(name)
            if a is None or a.type != AttributeProto.INT or a.i not in values:
                raise ValueError(f"Unsupported {name} for {n.op_type}")


def _apply_late_packing(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    check_contour_attention(g, packed=False)
    init = {p.name: p for p in g.initializer}
    uses = collections.Counter(name for n in g.node for name in n.input)
    i = np.arange(448)
    holes = i[:256].reshape(8, 32)[:, 24:32].flatten()
    a = i.copy()
    a[holes] = i[256:320]
    a[256:320] = i[320:384]
    a[320:384] = holes
    if not np.array_equal(np.sort(a), i):
        raise ValueError("Unexpected QKV ordering or attention geometry in 48-block export")
    pending = []
    for n in g.node:
        if n.op_type not in ("FR_TransformerBlockAdd", "FR_TransformerBlockSub", "FR_TileRoutedBlock"):
            continue
        for j in (3, 4):
            k = n.input[j]
            if uses[k] != 1 or k not in init or init[k].data_type != TensorProto.FLOAT16:
                raise ValueError("Unexpected QKV ordering or attention geometry in 48-block export")
            x = nh.to_array(init[k])
            if not (x.shape == ((448, 128) if j == 3 else (448,))):
                raise ValueError("Unexpected QKV ordering or attention geometry in 48-block export")
            p = i.reshape(-1, 4, 4, 2).transpose(0, 2, 1, 3).reshape(-1) if j == 3 else i
            pending.append((init[k], nh.from_array(x[p[a[p]]].copy(), name=k)))
    routed = {n.output[0]: n for n in g.node if n.op_type == "FR_TileRoutedBlock"}
    out = {o.name for o in g.output}
    ffns = [n for n in g.node if n.op_type == "FR_FusedFFNAdd"]
    if len(ffns) != 9 or len(routed) != 9:
        raise ValueError("wrong routed count")
    for f in ffns:
        if len(f.input) != 14 or f.input[0] not in routed or f.input[0] in out or uses[f.input[0]] != 1:
            raise ValueError("bad projection geometry")
        n = routed[f.input[0]]
        if n.input[0] != f.input[3]:
            raise ValueError("skip must be exact layer input")
        for name in n.input[1:3]:
            if name not in init or list(init[name].dims) != [128] or init[name].data_type != TensorProto.FLOAT16:
                raise ValueError("bad gate scale or bias")
        if any(a_.name not in ("hwc8", "out_rms") or (a_.name == "hwc8" and a_.i != 0) for a_ in f.attribute):
            raise ValueError("bad projection attrs")
    for f in ffns:
        n = routed[f.input[0]]
        f.input.extend(n.input[1:5])
    for tensor, new in pending:
        tensor.CopyFrom(new)
    if (
        sum(n.op_type == "FR_TileRoutedBlock" for n in g.node) != 9
        or sum(n.op_type == "FR_FusedFFNAdd" and len(n.input) == 18 for n in g.node) != 9
    ):
        raise ValueError("Incomplete late routing")
    check_contour_attention(g, packed=True)
    return m


def _guard_tensor(t: onnx.TensorProto) -> list[Any]:
    if t.external_data or t.data_location == onnx.TensorProto.EXTERNAL:
        raise ValueError("Not a single-file export")
    if t.data_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
        raise ValueError("Unsupported parameter format")
    value = nh.to_array(t)
    if not np.isfinite(value).all():
        raise ValueError("Non-finite weight: " + t.name)
    return ["const", int(t.data_type), list(t.dims)]


def _guard_io(t: onnx.ValueInfoProto) -> tuple[str, int, list[int]]:
    v = t.type.tensor_type
    return (t.name, v.elem_type, [s.dim_value for s in v.shape.dim])


def contour_wiring_fingerprint(m: onnx.ModelProto) -> dict[str, Any]:
    g = m.graph
    if g.sparse_initializer or m.functions or m.training_info or len(g.input) != 1 or len(g.output) != 1:
        raise ValueError("Expected a single-input/output frozen graph")
    sources: dict[str, Any] = {g.input[0].name: ["input"]}

    def add(k: str, v: Any) -> None:
        if not k or k in sources:
            raise ValueError("Duplicate or empty producer: " + k)
        sources[k] = v

    for w in g.initializer:
        add(w.name, _guard_tensor(w))
    program = []
    gain: float | None = None
    for n in g.node:
        if n.domain or n.overload:
            raise ValueError("Unexpected domain or overload: " + n.name)
        if n.op_type == "Constant":
            if (
                n.input
                or len(n.output) != 1
                or len(n.attribute) != 1
                or n.attribute[0].name != "value"
                or n.attribute[0].type != AttributeProto.TENSOR
            ):
                raise ValueError("Unexpected constant node")
            add(n.output[0], _guard_tensor(n.attribute[0].t))
            continue
        attr: dict[str, Any] = {}
        for a in n.attribute:
            if a.name in attr or a.ref_attr_name:
                raise ValueError("Duplicate or deferred attribute")
            if n.op_type == "FR_MultiTapReadout" and a.name == "alpha_u":
                if gain is not None or a.type != AttributeProto.FLOAT or not 0.5 <= a.f <= 1.5:
                    raise ValueError("Bad learned readout coefficient")
                gain = a.f
                attr[a.name] = "derived"
            else:
                if a.type not in (
                    AttributeProto.FLOAT,
                    AttributeProto.INT,
                    AttributeProto.STRING,
                    AttributeProto.INTS,
                ):
                    raise ValueError("Unexpected attribute " + a.name)
                attr[a.name] = a.SerializeToString(deterministic=True).hex()
        args = [sources[k] if k else ["empty"] for k in n.input]
        for j, k in enumerate(n.output):
            add(k, ["port", len(program), j])
        program.append([n.op_type, attr, args, len(n.output)])
    if gain is None:
        raise ValueError("Missing readout coefficient")
    desc = dict(
        inputs=_guard_io(g.input[0]),
        output=_guard_io(g.output[0]),
        src=sources[g.output[0].name],
        opsets=sorted((v.domain, v.version) for v in m.opset_import),
        program=program,
    )
    h = hashlib.sha256(json.dumps(desc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(wiring=h, alpha_u=gain)


def verify_contour_wiring(m: onnx.ModelProto, alpha: float) -> dict[str, Any]:
    info = contour_wiring_fingerprint(m)
    if info["wiring"] != WIRING_PIN:
        raise ValueError(f"Unrecognized Contour wiring/attributes {info['wiring']}; expected {WIRING_PIN}")
    if info["alpha_u"] != float(np.float32(alpha)):
        raise ValueError("Readout coefficient does not match cell2_theta")
    return info


def export_onnx(
    checkpoint: Path,
    *,
    scale: int = 2,
    size: tuple[int, int] | None = STATIC_SIZE,
    state_key: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export raw unfused FlashRelay checkpoint to static 576x576 TensorRT-only ONNX bytes + manifest."""
    if scale != 2:
        raise UserError("FlashRelay currently supports scale 2 only.")
    if size is None:
        size = STATIC_SIZE
    if size != STATIC_SIZE:
        raise UserError(f"FlashRelay TensorRT plugins require fixed 576x576 input, got {size[1]}x{size[0]}.")
    check_indexing("--size", size)

    state, _ = read_state(checkpoint, state_key)
    family, _ = detect_family(state)
    if family != "flashrelay_denoise":
        raise UserError(f"Expected a flashrelay_denoise checkpoint, got {family}.")
    try:
        with torch.device("cpu"):
            model: FlashRelay = arch.FlashRelayDenoise.from_state_dict(state, scale=scale)
    except (RuntimeError, ValueError) as error:
        lines = [ln for ln in str(error).strip().splitlines() if ln.strip()]
        detail = "\n  ".join(lines[:8]) if lines else "state dict mismatch"
        raise UserError(f"Checkpoint weights do not match FlashRelayDenoise:\n  {detail}") from error

    model, graph_stats = install_trt_export(model)
    dummy = torch.zeros((1, 3, size[0], size[1]), dtype=torch.float32)

    with tempfile.TemporaryDirectory(prefix="flashrelay-onnx-") as tmp:
        raw_path = Path(tmp, "raw.onnx")
        with torch.inference_mode():
            torch.onnx.export(
                model,
                dummy,
                str(raw_path),
                input_names=[INPUT_NAME],
                output_names=[OUTPUT_NAME],
                opset_version=20,
                do_constant_folding=True,
                dynamo=False,
            )
        proto = onnx.load(str(raw_path))

    _untie_constants(proto.graph)
    _rewrite_stem_pad(proto)
    pack_stats = _pack_gemm_weights(proto, pack_qk=True, pack_v=True)
    pack_stats.update(_fuse_ffn_graph(proto))
    pack_stats.update(_fuse_transformer_blocks(proto))
    pack_stats.update(_fuse_rms_condition_graph(proto))
    pack_stats["activation_layout"] = "nhwc_linear"
    _apply_late_packing(proto)

    for node in proto.graph.node:
        if (
            node.op_type in ("FR_ContourOutput", "FR_ContourWeave")
            and node.input[0 if node.op_type == "FR_ContourOutput" else 2] != INPUT_NAME
        ):
            raise RuntimeError("Unrounded FP32 input not wired directly to native contour exit")

    structure = verify_contour_wiring(proto, model.exp_alpha_u)

    spec: dict[str, Any] = {
        "model": "flashrelay_denoise",
        "scale": scale,
        "dynamic": False,
        "height": size[0],
        "width": size[1],
        "alignment": ALIGNMENT,
        "input_name": INPUT_NAME,
        "output_name": OUTPUT_NAME,
    }
    manifest: dict[str, Any] = {
        "format": "flashrelay-trt",
        "family": "flashrelay_denoise",
        "schema": _SCHEMA_DENOISE,
        "backend_revision": BACKEND_REVISION,
        "specialization": spec,
        "structure": structure,
        "checkpoint_sha256": _file_sha256(checkpoint),
        "graph": graph_stats,
        "packing": pack_stats,
        "ops": dict(Counter(n.op_type for n in proto.graph.node)),
    }
    entry = proto.metadata_props.add()
    entry.key = MANIFEST_KEY
    entry.value = json.dumps(manifest, separators=(",", ":"))
    return proto.SerializeToString(), manifest


def read_manifest(onnx_bytes: bytes) -> dict[str, Any]:
    """Read and strictly validate the FlashRelay ONNX manifest, attention packing, and wiring."""
    try:
        proto = onnx.load_from_string(onnx_bytes)
    except Exception as error:
        raise UserError(f"ONNX file could not be read: {error}") from error
    for prop in proto.metadata_props:
        if prop.key == MANIFEST_KEY:
            try:
                manifest = json.loads(prop.value)
            except json.JSONDecodeError as error:
                raise UserError(f"ONNX manifest is corrupted: {error}") from error
            if not isinstance(manifest, dict) or manifest.get("format") != "flashrelay-trt":
                raise UserError("Unsupported FlashRelay ONNX manifest format.")
            sha = manifest.get("checkpoint_sha256")
            if not (isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdefABCDEF" for c in sha)):
                raise UserError("ONNX manifest is missing a valid checkpoint_sha256 digest.")
            spec = manifest.get("specialization")
            if (
                not isinstance(spec, dict)
                or manifest.get("family") != "flashrelay_denoise"
                or manifest.get("schema") != _SCHEMA_DENOISE
                or spec.get("model") != "flashrelay_denoise"
                or spec.get("scale") != 2
                or spec.get("dynamic") is not False
                or (spec.get("height"), spec.get("width")) != STATIC_SIZE
            ):
                raise UserError("ONNX manifest does not match static 576x576 flashrelay_denoise 2x.")
            structure = manifest.get("structure")
            if not isinstance(structure, dict) or "alpha_u" not in structure:
                raise UserError("ONNX manifest is missing Contour wiring metadata.")
            try:
                check_contour_attention(proto.graph, packed=True)
                actual_structure = verify_contour_wiring(proto, float(structure["alpha_u"]))
            except ValueError as error:
                raise UserError(f"ONNX graph integrity check failed: {error}") from error
            if actual_structure != structure:
                raise UserError("ONNX graph structure does not match manifest.")
            return manifest
    raise UserError("This .onnx file was not written by flashrelay-convert.")
