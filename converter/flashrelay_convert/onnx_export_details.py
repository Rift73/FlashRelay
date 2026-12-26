"""Export a raw FP32 FlashRelay checkpoint to a fused 576x576 TensorRT-only ONNX graph.

Applies the full verified conversion pipeline automatically on CPU:
  1. Loads canonical FP32 `[312, 0, 0]` weights, folds SlowGain x4, bounded LayerNorms,
     spectral caps, ATD gains, Q/K/Gate weight norms, and luma/color readout kernels.
  2. Verifies FP16 tail range and QK-logit bounds, attaches static plugin buffers, and
     traces the static 576x576 TensorRT plugin graph (opset 20).
  3. Rewrites stem packing and output ABI, applies offline MMA weight packing, FFN /
     transformer-block / RMS-condition fusions, late-gated 39+9 block packing, and
     chroma-anchored transport insertion.
  4. Applies inference-only hi/lo FP16 split on the centered RGB stem input, runs all
     twelve ordered fusion passes (heads, residual convs, dual-origin mix, phase bar,
     stem read, side unpack, Winograd luma, tail RMS, gate split, inverse-scale side
     outputs, chart bridge GEMM, and exit projection), verifies exact topology and
     `alpha_u` parity, and embeds a JSON manifest in `metadata_props`.
"""

from __future__ import annotations

import collections
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import math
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
    FlashRelayDetails as FlashRelay,
    FlashRelayGroup,
    FoldedFlashRelayDetails as FoldedFlashRelay,
    PhaseCrossing,
    RegionalFlashATD,
    SideTappedPhaseHead,
    _SCHEMA_DETAILS as _SCHEMA_ID,
    _fourier_local_and_axis,
)

MANIFEST_KEY = "flashrelay.tensorrt.export"
BACKEND_REVISION = "flashrelay-576-fused-v1"
INPUT_NAME = f"input_aligned_{ALIGNMENT}"
OUTPUT_NAME = "output"
STATIC_SIZE = (576, 576)
SPLIT_TOPOLOGY_PIN = "a736101b5f4d4f21eee7b0236432d84c1cec141e8efad6dc3828a891e6c58bd0"
PACKED_TOPOLOGY_PIN = "7d0b7e80c1f7b595690ec5cb93f3a059e41ae5a751ecad10709cf06481b3146a"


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
# 1. Symbolic TensorRT Plugin Autograd Stubs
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


class _DetailHeadGateOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ab: Tensor, t_act: Tensor, ln_w: Tensor, ln_b: Tensor, dw_w: Tensor, dw_b: Tensor) -> Tensor:
        return torch.empty(ab.shape[0], ab.shape[1], ab.shape[2], 80, device=ab.device, dtype=ab.dtype)

    @staticmethod
    def symbolic(g, ab, t_act, ln_w, ln_b, dw_w, dw_b):
        sz = _sizes4(ab)
        return g.op("FR_DetailHeadGate", ab, t_act, ln_w, ln_b, dw_w, dw_b).setType(
            ab.type().with_sizes([sz[0], sz[1], sz[2], 80])
        )


class _TailPackInputsOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, body_up: Tensor, side_up: Tensor, full: Tensor) -> Tensor:
        return torch.empty(2, full.shape[1], full.shape[2], 48, device=full.device, dtype=body_up.dtype)

    @staticmethod
    def symbolic(g, body_up, side_up, full):
        sz = _sizes4(full)
        return g.op("FR_TailPackInputs", body_up, side_up, full).setType(
            body_up.type().with_sizes([2, sz[1], sz[2], 48])
        )


class _TailFuseAndHaarV3Op(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        raw_t: Tensor,
        full: Tensor,
        sp0: Tensor,
        sp1: Tensor,
        g_state: Tensor,
        origin_bias: Tensor,
        tail_scale: float = 1.0,
        tail_linear_blend: float = 0.25,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return (
            torch.empty(1, full.shape[1], full.shape[2], 32, device=full.device, dtype=full.dtype),
            torch.empty(1, full.shape[1], full.shape[2], 16, device=full.device, dtype=full.dtype),
            torch.empty_like(g_state),
        )

    @staticmethod
    def symbolic(g, raw_t, full, sp0, sp1, g_state, origin_bias, tail_scale=1.0, tail_linear_blend=0.25):
        sz = _sizes4(full)
        attrs: dict[str, Any] = {
            "has_bias_i": 1,
            "tail_linear_blend_f": float(tail_linear_blend),
        }
        ts = float(tail_scale)
        if ts != 1.0:
            attrs["tail_scale_f"] = ts
        t, p, s = g.op(
            "FR_TailFuseAndHaar", raw_t, full, sp0, sp1, g_state, origin_bias, outputs=3, **attrs
        )
        t.setType(full.type().with_sizes([1, sz[1], sz[2], 32]))
        p.setType(full.type().with_sizes([1, sz[1], sz[2], 16]))
        s.setType(g_state.type())
        return t, p, s


class _DetailHeadPackOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t_act: Tensor, dv_pu: Tensor, full: Tensor, p_bar: Tensor, scale: float) -> Tensor:
        return torch.empty(1, full.shape[1], full.shape[2], 64, device=full.device, dtype=full.dtype)

    @staticmethod
    def symbolic(g, t_act, dv_pu, full, p_bar, scale):
        sz = _sizes4(full)
        return g.op("FR_DetailHeadPack", t_act, dv_pu, full, p_bar, scale_f=float(scale)).setType(
            full.type().with_sizes([1, sz[1], sz[2], 64])
        )


class _BicubicAddRawOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_lr: Tensor, res16_nhwc: Tensor) -> Tensor:
        return torch.empty(
            x_lr.shape[0], x_lr.shape[1], x_lr.shape[2] * 2, x_lr.shape[3] * 2,
            device=x_lr.device, dtype=torch.float32,
        )

    @staticmethod
    def symbolic(g, x_lr, res16_nhwc):
        sz = _sizes4(x_lr)
        return g.op("FR_BicubicAddRaw", x_lr, res16_nhwc).setType(
            x_lr.type().with_sizes([sz[0], sz[1], _double_dim(sz[2]), _double_dim(sz[3])])
        )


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
# 2. Graph Binding, Tail Conditioning, & Buffer Materialization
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


def _run_feedback_pair(blk1: BifocalBlock, blk2: BifocalBlock, src: Tensor) -> Tensor:
    x1, _ = _run_dense_blocks([blk1], src)
    qn2 = 1 if getattr(blk2, "qk_norm", False) else 0
    qkvg2 = _NormGemmOp.apply(x1, blk2.norm1.weight, blk2.norm1.bias, blk2.qkvg.weight, blk2.qkvg.bias, 448, 0, qn2)
    a2 = _run_bifocal_attn(blk2, qkvg2)
    h2, z2 = _ProjFuseOp.apply(a2, blk2.proj.weight, blk2.proj.bias, x1, blk2.norm2.weight, blk2.norm2.bias, blk2.ffn.fc1.weight, blk2.ffn.fc1.bias, 256, 1)
    return _SpatialFFNSubOp.apply(h2, blk2.ffn.exp_ln_w, blk2.ffn.exp_ln_b, blk2.ffn.exp_dw_w, blk2.ffn.exp_dw_b, blk2.ffn.exp_fc2_wt, blk2.ffn.fc2.bias, z2, src)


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


def _flashrelay_trt_fwd(self: FoldedFlashRelay, x: Tensor) -> Tensor:
    feat = (x.float() - self.mean.float()).half()

    raw_full_nhwc = self.stem_full(feat).permute(0, 2, 3, 1)
    full_nhwc, pack0_nhwc, pack1_nhwc = _StemPackRawOp.apply(feat, raw_full_nhwc)
    first = self.stem_pack(pack0_nhwc.permute(0, 3, 1, 2))
    state = first.permute(0, 2, 3, 1)
    s_state = self.stem_pack(pack1_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    x_g2: Tensor | None = None
    s_g2: Tensor | None = None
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
            s_g2 = s_state
            state = _ReverseProjAddOp.apply(s_state, self.rev_proj_g2.weight, self.rev_proj_g2.bias, state, 1)
            x_g2 = state
        elif g_idx == 4:
            h_s = _NormGemmOp.apply(
                s_state, self.side_norm_g4.weight, self.side_norm_g4.bias,
                self.side_ffn_g4.fc1.weight, self.side_ffn_g4.fc1.bias, 256, 1,
            )
            s_state = _SpatialFFNAddOp.apply(
                h_s, self.side_ffn_g4.exp_ln_w, self.side_ffn_g4.exp_ln_b,
                self.side_ffn_g4.exp_dw_w, self.side_ffn_g4.exp_dw_b,
                self.side_ffn_g4.exp_fc2_wt, self.side_ffn_g4.fc2.bias, s_state,
            )
            s_state = _run_phase_crossing(self.cross_g4, s_state, state)
            state = _ReverseProjAddOp.apply(s_state, self.rev_proj_g4.weight, self.rev_proj_g4.bias, state, 1)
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
        y_state, z0, cap[3], cap[7], cap[11], self.exp_multitap_w, h13, alpha_u,
    )

    xn5 = x5_prime.permute(0, 3, 1, 2)
    xc5 = _RMSConditionOp.apply(x5_prime).permute(0, 3, 1, 2)
    g_state = (xn5 + self.conv_g5(xc5)).permute(0, 2, 3, 1)
    s_state = _run_phase_crossing(self.cross_g5, s_state, g_state)

    assert x_g2 is not None and s_g2 is not None
    tail_scale = float(getattr(self, "exp_tail_scale", 1.0))
    g_in = _RMSConditionOp.apply(g_state)
    s_in = _RMSConditionOp.apply(s_state)
    body = self.conv_after(g_in.permute(0, 3, 1, 2)) + first
    side_up_nhwc = self.side_unpack(s_in)
    body_in = _RMSConditionOp.apply(body.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    body_up_nhwc = self.tail_unpack(body_in).permute(0, 2, 3, 1)
    ph = self.phase_head
    sp0_nhwc = ph.side_tap(x_g2.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    cat01_nhwc = _TailPackInputsOp.apply(body_up_nhwc, side_up_nhwc, full_nhwc)
    raw_t01_nhwc = self.tail_mix(cat01_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    sp1_nhwc = ph.side_tap(s_g2.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    t_act_nhwc, p_bar_nhwc, src_b = _TailFuseAndHaarV3Op.apply(
        raw_t01_nhwc, full_nhwc, sp0_nhwc, sp1_nhwc, g_state,
        self.exp_tail_origin_bias, tail_scale, float(self.tail_linear_blend),
    )
    ds = _run_feedback_pair(self.priv_block, self.priv_block_2, src_b)
    dv_pu = F.linear(ds, self.exp_v_perm)
    in_conv_nhwc = _DetailHeadPackOp.apply(t_act_nhwc, dv_pu, full_nhwc, p_bar_nhwc, 0.125)

    ab_nhwc = ph.in_conv(in_conv_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    cat80_nhwc = _DetailHeadGateOp.apply(ab_nhwc, t_act_nhwc, ph.exp_ln_w, ph.exp_ln_b, ph.exp_dw_w, ph.exp_dw_b)
    res16_nhwc = F.conv2d(
        cat80_nhwc.permute(0, 3, 1, 2), self.exp_merged16_w, self.exp_merged16_b, padding=1
    ).permute(0, 2, 3, 1)
    return _BicubicAddRawOp.apply(x.float(), res16_nhwc.half()).to(x.dtype)


def _attach_iet_tables(blk: BifocalBlock) -> None:
    assert isinstance(blk, BifocalBlock) and blk.far_pos is not None
    pq_loc, pk_loc, *_ = _fourier_local_and_axis(blk.far_pos, 1, 1)
    freq = blk.far_pos.frequency.float().contiguous().detach()
    blk.register_buffer("exp_iet_pq_loc", pq_loc.half().contiguous().detach(), persistent=False)
    blk.register_buffer("exp_iet_pk_loc", pk_loc.float().contiguous().detach(), persistent=False)
    blk.register_buffer("exp_iet_freq", freq, persistent=False)


def _condition_tail_range(model: FoldedFlashRelay) -> dict[str, Any]:
    """Verify the folded FP32 tail activations fit safely inside FP16 range."""
    peaks = {"body": 0.0, "up": 0.0, "tm": 0.0, "tact": 0.0}
    first_ref: list[Tensor | None] = [None]
    tm_call = [0]
    handles = []

    def _rec_stem_pack(_mod: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        if first_ref[0] is None:
            first_ref[0] = out.detach().float()

    def _rec_body(_mod: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        out_f = out.detach().float()
        peaks["body"] = max(peaks["body"], float(out_f.abs().max().item()))
        if first_ref[0] is not None and first_ref[0].shape == out_f.shape:
            body_f = out_f + first_ref[0]
            peaks["body"] = max(peaks["body"], float(body_f.abs().max().item()))

    def _rec_up(_mod: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        peaks["up"] = max(peaks["up"], float(out.detach().float().abs().max().item()))

    def _rec_tm(_mod: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        t = out.detach().float()
        peaks["tm"] = max(peaks["tm"], float(t.abs().max().item()))
        idx = tm_call[0]
        tm_call[0] = idx + 1
        tob = model.tail_origin_bias
        t_post = t + tob[idx].detach().float().view(1, 32, 1, 1) if idx < int(tob.shape[0]) else t
        tlb = float(model.tail_linear_blend)
        act = (1.0 - tlb) * F.gelu(t_post) + tlb * t_post if tlb != 0.0 else F.gelu(t_post)
        peaks["tact"] = max(peaks["tact"], float(act.abs().max().item()))

    handles.append(model.stem_pack.register_forward_hook(_rec_stem_pack))
    handles.append(model.conv_after.register_forward_hook(_rec_body))
    handles.append(model.tail_unpack.register_forward_hook(_rec_up))
    handles.append(model.side_unpack.register_forward_hook(_rec_up))
    handles.append(model.tail_mix.register_forward_hook(_rec_tm))

    try:
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, 64, dtype=torch.float32),
            torch.linspace(0.0, 1.0, 64, dtype=torch.float32),
            indexing="ij",
        )
        p0 = torch.stack(
            (
                0.5 + 0.35 * torch.sin(6.0 * yy) * torch.cos(5.0 * xx),
                0.45 + 0.35 * torch.cos(8.0 * xx + 3.0 * yy),
                0.5 + 0.30 * (xx - yy),
            ),
            dim=0,
        ).clamp(0.0, 1.0)
        p1 = torch.where(xx < 0.5, torch.zeros_like(xx), torch.ones_like(xx)).unsqueeze(0).repeat(3, 1, 1)
        iy = torch.arange(64).view(64, 1)
        ix = torch.arange(64).view(1, 64)
        p2 = (((ix // 4 + iy // 4) & 1).float()).unsqueeze(0).repeat(3, 1, 1)
        probe = torch.stack((p0, p1, p2), dim=0)
        with torch.inference_mode():
            model.eval()
            model(probe)
    finally:
        for h in handles:
            h.remove()

    if not all(math.isfinite(v) for v in peaks.values()):
        raise UserError(f"Non-finite tail activations detected during export calibration: {peaks}.")
    if peaks["tact"] > 60000.0 or peaks["body"] > 16000.0 or peaks["up"] > 16000.0 or peaks["tm"] > 16000.0:
        raise UserError(
            f"Checkpoint tail activation peaks ({peaks}) exceed the safe FP16 TensorRT range."
        )
    model.exp_fp32_tail = False
    model.exp_tail_scale = 1.0
    return {"fp32_tail": False, "tail_precision": "fp16", "tail_scale": 1.0, "peaks": peaks}


def install_trt_export(model: FoldedFlashRelay, allow_half_qk: bool = True) -> dict[str, int]:
    """Attach precomputed FP16/FP32 plugin buffers and bind the TensorRT trace forward."""
    if type(model) is not FoldedFlashRelay or model._flashrelay_schema.tolist() != [_SCHEMA_ID, 1, 1]:
        raise ValueError(f"Expected a folded FlashRelay [{_SCHEMA_ID}, 1, 1] model.")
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
                m.register_buffer("exp_pqf", torch.zeros((1, 1, 8), dtype=torch.float16, device=pqn.device), persistent=False)
                m.register_buffer("exp_pkf", torch.zeros((1, 1, 8), dtype=torch.float16, device=pqn.device), persistent=False)
            if not getattr(m, "qk_norm", False):
                raise ValueError("All FlashRelay blocks must use bounded Q/K normalization.")
            hq = 1 if allow_half_qk else 0
            m.exp_half_qk = hq
            hq_cnt += hq
            m.register_buffer("exp_proj_wt", m.proj.weight.t().half().contiguous().detach(), persistent=False)
            if m.smooth_q_gate is not None:
                m.register_buffer("exp_sq_w", m.smooth_q_gate.weight.detach().squeeze(0).half().contiguous(), persistent=False)
                assert m.smooth_q_gate.bias is not None
                m.register_buffer("exp_sq_b", m.smooth_q_gate.bias.detach().half().contiguous(), persistent=False)
            m.ffn.register_buffer("exp_ln_w", m.ffn.norm_g.weight.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_ln_b", m.ffn.norm_g.bias.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_dw_w", m.ffn.dw.weight.squeeze(1).permute(1, 2, 0).float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_dw_b", m.ffn.dw.bias.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_fc2_wt", m.ffn.fc2.weight.t().half().contiguous().detach(), persistent=False)
        elif isinstance(m, PhaseCrossing):
            w = m.proj_x.weight.detach().half()
            b_ = m.proj_x.bias.detach().half()
            m.register_buffer("exp_w_ph", torch.stack([w[ph::4] for ph in range(4)], dim=0).contiguous(), persistent=False)
            m.register_buffer("exp_b_ph", torch.stack([b_[ph::4] for ph in range(4)], dim=0).contiguous(), persistent=False)
        elif isinstance(m, SideTappedPhaseHead):
            w_dw, b_dw = model.gate_w, model.gate_b
            m.register_buffer("exp_ln_w", m.gate_norm.weight.float().contiguous().detach(), persistent=False)
            m.register_buffer("exp_ln_b", m.gate_norm.bias.float().contiguous().detach(), persistent=False)
            m.register_buffer("exp_dw_w", w_dw.squeeze(1).permute(1, 2, 0).float().contiguous().detach(), persistent=False)
            m.register_buffer("exp_dw_b", b_dw.float().contiguous().detach(), persistent=False)

    sf = model.side_ffn_g4
    sf.register_buffer("exp_ln_w", sf.norm_g.weight.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_ln_b", sf.norm_g.bias.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_dw_w", sf.dw.weight.squeeze(1).permute(1, 2, 0).float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_dw_b", sf.dw.bias.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_fc2_wt", sf.fc2.weight.t().half().contiguous().detach(), persistent=False)

    if tuple(model.luma_w.shape) != (4, 80, 3, 3):
        raise ValueError(f"Expected merged luma kernel (4, 80, 3, 3), got {tuple(model.luma_w.shape)}")
    w16 = torch.zeros((8, 80, 3, 3), dtype=torch.float16)
    b16 = torch.zeros(8, dtype=torch.float16)
    w16[:4] = model.luma_w.detach()
    model.register_buffer("exp_merged16_w", w16, persistent=False)
    model.register_buffer("exp_merged16_b", b16, persistent=False)
    model.register_buffer("exp_tail_origin_bias", model.tail_origin_bias.detach().float().contiguous(), persistent=False)

    w0 = (0.5 * model.synth_0.weight.detach()).half().contiguous()
    w1 = (0.5 * model.synth_1.weight.detach()).half().contiguous()
    w13 = (0.25 * model.g5_proj13.weight.detach()).half().contiguous()
    model.register_buffer("exp_multitap_w", torch.stack([w0, w1, w13], dim=0).contiguous(), persistent=False)
    perm_v = torch.tensor([ch * 4 + uv for uv in range(4) for ch in range(32)], dtype=torch.long, device=w0.device)
    model.register_buffer("exp_v_perm", model.priv_proj.weight.detach().half()[perm_v].contiguous(), persistent=False)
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

    model.forward = MethodType(_flashrelay_trt_fwd, model)
    return {
        "blocks": total_blks,
        "w8": w8_cnt,
        "w32": w32_cnt,
        "half_qk": hq_cnt,
        "iet": iet_cnt,
        "atd": 1,
    }


# ---------------------------------------------------------------------------
# 3. Base ONNX Graph Rewrites (Stem/Output, Packing, Fusion, Late Routing, Ink)
# ---------------------------------------------------------------------------


def _get_int_attr(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    return default


def _set_int_attr(node: onnx.NodeProto, name: str, value: int) -> None:
    for a in node.attribute:
        if a.name == name:
            a.i = int(value)
            return
    node.attribute.append(oh.make_attribute(name, int(value)))


def _attrs(n: onnx.NodeProto) -> dict[str, Any]:
    return {i.name: oh.get_attribute_value(i) for i in n.attribute}


def _rewrite_stem_and_output(model: onnx.ModelProto) -> None:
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

    id_map = {n.output[0]: n.input[0] for n in nodes if n.op_type == "Identity" and len(n.input) >= 1 and len(n.output) >= 1}

    def _resolve_init(name: str) -> str:
        while name in id_map:
            name = id_map[name]
        return name

    stem_rewritten = 0
    for n in nodes:
        if n.op_type == "FR_StemPackRaw" and len(n.output) == 3:
            n.op_type = "FR_StemPack"
            stem_rewritten += 1
            p0_name, p1_name = n.output[1], n.output[2]
            padded_w: set[str] = set()
            for cnode in _downstream_convs((p0_name, p1_name)):
                if len(cnode.input) >= 2:
                    wname = _resolve_init(cnode.input[1])
                    if wname in init_map and wname not in padded_w:
                        w_arr = nh.to_array(init_map[wname])
                        if w_arr.ndim == 4 and w_arr.shape[1] == 76:
                            w80 = np.zeros((w_arr.shape[0], 80, w_arr.shape[2], w_arr.shape[3]), dtype=w_arr.dtype)
                            w80[:, :76, :, :] = w_arr
                            init_map[wname].CopyFrom(nh.from_array(w80, name=wname))
                            padded_w.add(wname)
            for vi in g.value_info:
                if vi.name in (p0_name, p1_name):
                    dims = vi.type.tensor_type.shape.dim
                    if len(dims) == 4 and dims[3].dim_value == 76:
                        dims[3].dim_value = 80

    out_names = {o.name for o in g.output}
    in_names = {i.name for i in g.input}
    drop: set[int] = set()
    tail_rewritten = 0
    for idx, n in enumerate(nodes):
        if n.op_type == "FR_BicubicAddRaw" and len(n.output) == 1:
            y0 = n.output[0]
            c1 = cmap.get(y0, [])
            tail_fused = False
            if y0 in out_names:
                n.op_type = "FR_BicubicOutput"
                tail_fused = True
            elif len(c1) == 1 and nodes[c1[0]].op_type == "Cast":
                y1 = nodes[c1[0]].output[0]
                c2 = cmap.get(y1, [])
                if len(c2) == 1 and nodes[c2[0]].op_type == "Cast" and nodes[c2[0]].output[0] in out_names:
                    n.op_type = "FR_BicubicOutput"
                    n.output[0] = nodes[c2[0]].output[0]
                    drop.add(c1[0])
                    drop.add(c2[0])
                    tail_fused = True
                elif y1 in out_names:
                    n.op_type = "FR_BicubicOutput"
                    n.output[0] = y1
                    drop.add(c1[0])
                    tail_fused = True
            if tail_fused:
                tail_rewritten += 1
                prod = {nd.output[0]: nd for nd in nodes if len(nd.output) == 1}
                cur = n.input[0]
                while cur not in in_names:
                    pnd = prod.get(cur)
                    if pnd is not None and pnd.op_type in ("Cast", "Identity"):
                        cur = pnd.input[0]
                    else:
                        break
                if cur in in_names:
                    n.input[0] = cur
    if drop:
        kept = [nd for i, nd in enumerate(nodes) if i not in drop]
        del g.node[:]
        g.node.extend(kept)

    remaining_tmp = [nd.op_type for nd in g.node if nd.op_type in ("FR_StemPackRaw", "FR_BicubicAddRaw")]
    if remaining_tmp or stem_rewritten != 1 or tail_rewritten != 1:
        raise RuntimeError(
            f"ONNX stem/tail rewrite postcondition failed "
            f"(stem={stem_rewritten}, tail={tail_rewritten}, remaining={remaining_tmp})."
        )
    tail_nodes = [nd for nd in g.node if nd.op_type == "FR_BicubicOutput"]
    if len(tail_nodes) != 1 or tail_nodes[0].input[0] not in in_names or tail_nodes[0].output[0] not in out_names:
        raise RuntimeError("ONNX tail rewrite failed to wire FR_BicubicOutput directly to FP32 graph I/O.")
    (src,) = g.input
    (dest,) = g.output
    shape = [d.dim_value for d in src.type.tensor_type.shape.dim]
    if len(shape) != 4 or min(shape) <= 0 or shape[1] != 3:
        raise ValueError("Expected static RGB input")
    dims = dest.type.tensor_type.shape.dim
    if len(dims) != 4:
        raise ValueError("Expected 4D plugin output")
    for dim, expected in zip(dims, (*shape[:2], shape[2] * 2, shape[3] * 2)):
        if dim.HasField("dim_value") and dim.dim_value != expected:
            raise ValueError("Plugin output inconsistent with 2x input")
        dim.dim_value = expected


_PACKED_GEMM_SITES = {
    "FR_NormGemm": ((3, 0),),
    "FR_ProjFuse": ((1, 0), (6, 0)),
    "FR_SpatialFFNAdd": ((5, 1),),
    "FR_SpatialFFNSub": ((5, 1),),
}

_PACKED_OP_NAME = {
    "FR_NormGemm": "FR_NormGemmPacked",
    "FR_ProjFuse": "FR_ProjFusePacked",
    "FR_SpatialFFNAdd": "FR_SpatialFFNAddPacked",
    "FR_SpatialFFNSub": "FR_SpatialFFNSubPacked",
}


def _mma_perm32_idx(n: int) -> np.ndarray:
    assert n % 32 == 0
    return np.arange(n).reshape(-1, 4, 4, 2).transpose(0, 2, 1, 3).reshape(-1)


def _pack_mma_cols32(w: np.ndarray, axis: int) -> np.ndarray:
    assert w.dtype == np.float16 and w.shape[axis] % 32 == 0
    return np.take(w, _mma_perm32_idx(w.shape[axis]), axis=axis).copy(order="C")


def _qknorm_col_perm448() -> np.ndarray:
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


def _fuse_ffn_graph(model: onnx.ModelProto) -> dict[str, int]:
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


def _check_attention(g: onnx.GraphProto, *, packed: bool) -> None:
    prefix = "FR4V_" if packed else "FR_"
    dense = (prefix + "TransformerBlockAdd", prefix + "TransformerBlockSub")
    routed = "FR_TileRoutedBlock"
    allowed = {
        "FR_StemPack",
        "FR_PhaseCrossing",
        "FR_FusedFFNAdd",
        "FR_ReverseProjAdd",
        "FR_NormGemmPacked",
        "FR_SpatialFFNAddPacked",
        "FR_RegionalATD",
        "FR_ChartBridge",
        "FR_MultiTapReadout",
        "FR_RMSCondition",
        "FR_TailPackInputs",
        "FR_TailFuseAndHaar",
        "FR_DetailHeadPack",
        "FR_DetailHeadGate",
        "FR4V_PairOutput" if packed else "FR_BicubicOutput",
        *dense,
        routed,
    }
    counts = collections.Counter(n.op_type for n in g.node)
    if (counts[dense[0]], counts[dense[1]], counts[routed]) != (38, 1, 9):
        raise ValueError("Expected exactly 38 Add, 1 Sub and 9 routed blocks")
    for n in g.node:
        if n.op_type.startswith("FR") and (n.domain or n.op_type not in allowed):
            raise ValueError("Unsupported plugin: " + n.op_type)
        if n.op_type not in (*dense, routed):
            continue
        attrs = {a.name: a for a in n.attribute}
        if len(attrs) != len(n.attribute):
            raise ValueError("Duplicate attributes: " + n.op_type)
        required = dict(half_qk=(1,), pack_qk=(1,), qk_norm=(1,), v_perm=(1,), hwc8=(0,))
        if n.op_type in dense:
            required["n_near"] = (1, 2, 4)
        for name, values in required.items():
            a = attrs.get(name)
            if a is None or a.type != AttributeProto.INT or a.i not in values:
                raise ValueError(f"Unsupported {name} for {n.op_type}")


def _apply_late_packing(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    _check_attention(g, packed=False)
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
            if x.shape != ((448, 128) if j == 3 else (448,)):
                raise ValueError("Unexpected QKV ordering or attention geometry in 48-block export")
            p = i.reshape(-1, 4, 4, 2).transpose(0, 2, 1, 3).reshape(-1) if j == 3 else i
            pending.append((init[k], nh.from_array(x[p[a[p]]].copy(), name=k)))
    routed = {n.output[0]: n for n in g.node if n.op_type == "FR_TileRoutedBlock"}
    out = {o.name for o in g.output}
    ffns = [n for n in g.node if n.op_type == "FR_FusedFFNAdd"]
    if len(ffns) != 9 or len(routed) != 9:
        raise ValueError("Wrong routed block count")
    for f in ffns:
        if len(f.input) != 14 or f.input[0] not in routed or f.input[0] in out or uses[f.input[0]] != 1:
            raise ValueError("Bad projection geometry")
        n = routed[f.input[0]]
        if n.input[0] != f.input[3]:
            raise ValueError("Skip must be exact layer input")
        for name in n.input[1:3]:
            if name not in init or list(init[name].dims) != [128] or init[name].data_type != TensorProto.FLOAT16:
                raise ValueError("Bad gate scale or bias")
        if any(a.name not in ("hwc8", "out_rms") or (a.name == "hwc8" and a.i != 0) for a in f.attribute):
            raise ValueError("Bad projection attrs")
    for f in ffns:
        n = routed[f.input[0]]
        f.input.extend(n.input[1:5])
        f.op_type = "FR4R_FusedFFNAdd"
        n.op_type = "FR4R_TileRoutedBlock"
    for tensor, new in pending:
        tensor.CopyFrom(new)
    for node in g.node:
        if node.op_type in ("FR_TransformerBlockAdd", "FR_TransformerBlockSub"):
            node.op_type = node.op_type.replace("FR_", "FR4V_", 1)
    if (
        sum(n.op_type == "FR4R_TileRoutedBlock" for n in g.node) != 9
        or sum(n.op_type == "FR4R_FusedFFNAdd" and len(n.input) == 18 for n in g.node) != 9
    ):
        raise ValueError("Incomplete late routing")
    return m


def _insert_ink(proto: onnx.ModelProto, model: FoldedFlashRelay) -> None:
    g = proto.graph
    (fused,) = [n for n in g.node if n.op_type == "FR_TailFuseAndHaar"]
    (output,) = [n for n in g.node if n.op_type == "FR_BicubicOutput"]
    if len(fused.input) != 6 or len(output.input) != 2 or len(g.input) != 1:
        raise ValueError("Bad tail structure")
    lr, dy = output.input
    if lr != g.input[0].name or len(g.output) != 1 or g.output[0].name != output.output[0]:
        raise ValueError("Unexpected FP32 boundary")
    raw, full, bias = (fused.input[i] for i in (0, 1, 5))
    ink, ib = model.ink.weight, model.ink.bias
    if tuple(ink.shape) != (67, 64, 3, 3) or tuple(ib.shape) != (67,):
        raise ValueError("67 native color transport commands expected")
    w = np.zeros((72, 64, 3, 3), np.float16)
    b = np.zeros(72, np.float16)
    w[:3] = ink[:3].detach().numpy()
    b[:3] = ib[:3].detach().numpy()
    w[8:] = ink[3:].detach().numpy()
    b[8:] = ib[3:].detach().numpy()
    if not (np.isfinite(w).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite FP16 color transport kernel")
    g.initializer.extend([nh.from_array(w, "ink.weight"), nh.from_array(b, "ink.bias")])
    replacements = [
        oh.make_node("FR312_SpindleSource", [lr, raw, full, bias], ["ink.src"], name="InkInput"),
        oh.make_node("Transpose", ["ink.src"], ["ink.chw"], perm=[0, 3, 1, 2], name="InkToCHW"),
        oh.make_node(
            "Conv",
            ["ink.chw", "ink.weight", "ink.bias"],
            ["ink.conv"],
            name="InkRead",
            kernel_shape=[3, 3],
            pads=[0] * 4,
            strides=[1, 1],
        ),
        oh.make_node("Transpose", ["ink.conv"], ["ink.cmd"], perm=[0, 2, 3, 1], name="InkToHWC"),
        oh.make_node("FR312_SpindleOutput", [lr, dy, "ink.cmd"], list(output.output), name="NativeProject"),
    ]
    new = []
    for n in g.node:
        if n.op_type == "FR_BicubicOutput":
            new.extend(replacements)
        else:
            new.append(n)
    del g.node[:]
    g.node.extend(new)


def _validate_raw_graph(proto: onnx.ModelProto) -> dict[str, int]:
    g = proto.graph
    (i,) = g.input
    (o,) = g.output
    for item, size in ((i, 576), (o, 1152)):
        t = item.type.tensor_type
        if t.elem_type != TensorProto.FLOAT or [v.dim_value for v in t.shape.dim] != [1, 3, size, size]:
            raise ValueError(f"Unexpected graph I/O spec: {item}")
    seen = {i.name} | {v.name for v in g.initializer}
    for n in g.node:
        if not all(a in seen for a in n.input if a):
            raise ValueError("Invalid input to " + n.name)
        for a in n.output:
            if a in seen:
                raise ValueError("Duplicate tensor " + a)
            seen.add(a)
    if o.name not in seen:
        raise ValueError("Missing output tensor")
    return dict(Counter(n.op_type for n in g.node))


# ---------------------------------------------------------------------------
# 4. Centered RGB Stem Precision Split & Ordered 12-Pass Fused Transform
# ---------------------------------------------------------------------------


def _split_centered_rgb(raw: bytes) -> bytes:
    """Decompose centered RGB input into hi/lo FP16 pairs before stem_full."""
    doc = onnx.load_from_string(raw)
    n = doc.graph.node
    if [v.op_type for v in n[:7]] != ["Cast", "Constant", "Sub", "Cast", "Conv", "Transpose", "FR_StemPack"]:
        raise RuntimeError("Unexpected stem topology before RGB precision split")
    _a, _b, c, hi, m, swap, pack = n[:7]
    if (
        hi.input[0] != c.output[0]
        or hi.attribute[0].i != TensorProto.FLOAT16
        or m.name != "/stem_full/Conv"
        or list(m.input) != [hi.output[0], "stem_full.weight", "stem_full.bias"]
        or pack.input[0] != hi.output[0]
        or swap.input[0] != m.output[0]
        or any(v.name == m.output[0] for v in doc.graph.value_info)
    ):
        raise RuntimeError("Stem node contract failed during RGB precision split")
    (w,) = [v for v in doc.graph.initializer if v.name == m.input[1]]
    mat = nh.to_array(w)
    if mat.shape != (16, 3, 3, 3) or mat.dtype != np.float16:
        raise RuntimeError(f"Unexpected stem_full.weight shape/dtype: {mat.shape} {mat.dtype}")
    edges = [
        oh.make_node("Cast", [hi.output[0]], ["center_back"], name="CenterToFloat", to=TensorProto.FLOAT),
        oh.make_node("Sub", [c.output[0], "center_back"], ["center_err"], name="CenterRemainder"),
        oh.make_node("Cast", ["center_err"], ["center_lo"], name="RemainderToHalf", to=TensorProto.FLOAT16),
        oh.make_node("Concat", [hi.output[0], "center_lo"], ["center_split"], name="CenteredRGB", axis=1),
    ]
    m.input[0] = "center_split"
    w.CopyFrom(nh.from_array(np.concatenate([mat, mat], 1), name=w.name))
    for j, node in enumerate(edges):
        n.insert(j + 4, node)
    return doc.SerializeToString()


def _win_weights(w: np.ndarray) -> np.ndarray:
    g = np.array([[1.0, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]])
    return np.einsum("ia,ocab,jb->ijoc", g, w.astype(np.float64), g).astype(np.float16)


def _fuse_heads(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    todo = {
        "/FR_DetailHeadPack": ("FR312_DetailRead", 96, 1, "phase_head.in_conv."),
        "InkInput": ("FR312_InkRead", 72, 0, "ink."),
    }
    old = list(g.node)
    new = []
    idx = 0
    weights = {v.name: v for v in g.initializer}
    while idx < len(old):
        a = old[idx]
        if a.name not in todo:
            new.append(a)
            idx += 1
            continue
        typ, channels, pad, prefix = todo.pop(a.name)
        pack, b, c, e = old[idx : idx + 4]
        assert len(pack.input) == 4 and pack.op_type == ("FR_DetailHeadPack" if pad else "FR312_SpindleSource")
        assert _attrs(pack) == ({"scale": 0.125} if pad else {})
        assert b.op_type == e.op_type == "Transpose" and c.op_type == "Conv"
        assert _attrs(b) == {"perm": [0, 3, 1, 2]} and _attrs(e) == {"perm": [0, 2, 3, 1]}
        assert list(b.input) == list(pack.output) and c.input[0] == b.output[0] and list(e.input) == list(c.output)
        assert all(sum(list(node.input).count(x.output[0]) for node in old) == 1 for x in [pack, b, c])
        ca = _attrs(c)
        assert ca.pop("kernel_shape") == [3, 3] and ca.pop("pads") == [pad] * 4
        assert ca.pop("strides") == [1, 1] and ca.pop("dilations", [1, 1]) == [1, 1] and ca.pop("group", 1) == 1 and not ca
        wn, bn = c.input[1:]
        assert [wn, bn] == [prefix + "weight", prefix + "bias"]
        w = nh.to_array(weights[wn])
        bias = nh.to_array(weights[bn])
        assert w.dtype == bias.dtype == np.float16 and w.shape == (channels, 64, 3, 3) and bias.shape == (channels,)
        assert sum(wn in node.input for node in old) == 1
        blocks = w.reshape(channels, 2, 32, 3, 3).transpose(1, 3, 4, 0, 2).reshape(18, channels, 32)
        weights[wn].CopyFrom(nh.from_array(np.ascontiguousarray(blocks), name=wn))
        new.append(oh.make_node(typ, [*pack.input, wn, bn], list(e.output), name=typ))
        idx += 4
    assert not todo
    del g.node[:]
    g.node.extend(new)
    return m


def _fuse_residual(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    init = {x.name: x for x in g.initializer}
    old = list(g.node)
    producer = {p: n for n in old for p in n.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in old:
        for v in node.input:
            consumers.setdefault(v, []).append(node)

    def nhwc(v: str) -> str:
        p = producer[v]
        if p.op_type == "Transpose" and _attrs(p) == {"perm": [0, 3, 1, 2]}:
            return p.input[0]
        (t,) = [
            node for node in consumers[v] if node.op_type == "Transpose" and _attrs(node) == {"perm": [0, 2, 3, 1]}
        ]
        return t.output[0]

    i = hits = 0
    new = []
    while i < len(old):
        conv = old[i]
        if (
            conv.op_type != "Conv"
            or conv.input[1] not in init
            or list(init[conv.input[1]].dims) != [128, 128, 3, 3]
            or old[i + 1].op_type != "Add"
        ):
            new.append(conv)
            i += 1
            continue
        add = old[i + 1]
        feat, wn, bn = conv.input
        assert conv.output[0] in add.input and len(consumers[conv.output[0]]) == 1
        (skip,) = [v for v in add.input if v != conv.output[0]]
        assert not _attrs(add)
        ca = _attrs(conv)
        assert ca.pop("pads") == [1, 1, 1, 1] and ca.pop("kernel_shape") == [3, 3]
        assert ca.pop("strides") == [1, 1] and ca.pop("dilations", [1, 1]) == [1, 1] and ca.pop("group", 1) == 1 and not ca
        assert len(consumers[wn]) == 1
        w, b = nh.to_array(init[wn]), nh.to_array(init[bn])
        assert w.dtype == b.dtype == np.float16 and b.shape == (128,)
        w = w.reshape(128, 4, 32, 3, 3).transpose(1, 3, 4, 0, 2).reshape(36, 128, 32)
        init[wn].CopyFrom(nh.from_array(np.ascontiguousarray(w), name=wn))
        v = conv.name + "/nhwc"
        new.append(oh.make_node("FR312_Residual128", [nhwc(feat), nhwc(skip), wn, bn], [v], name=conv.name + "/NativeSum"))
        new.append(oh.make_node("Transpose", [v], list(add.output), perm=[0, 3, 1, 2], name=conv.name + "/RetainNCHW"))
        hits += 1
        i += 2
    assert hits == 14
    used = {x for n in new for x in n.input}
    live = [n for n in new if n.op_type != "Transpose" or n.output[0] in used]
    del g.node[:]
    g.node.extend(live)
    return m


def _fuse_mix(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    init = {x.name: x for x in g.initializer}
    old = list(g.node)
    nodes = {n.name: n for n in old}

    def feeds(a: str, b: str) -> None:
        assert [n.name for n in old if nodes[a].output[0] in n.input] == [b], (a, b)

    a, bt, cc, ct = ("/FR_TailPackInputs", "/Transpose_50", "/tail_mix/Conv", "/Transpose_51")
    for left, right in [
        ("/side_unpack/MatMul", "/side_unpack/Add"),
        ("/side_unpack/Add", a),
        ("/tail_unpack/Conv", "/Transpose_47"),
        ("/Transpose_47", a),
        (a, bt),
        (bt, cc),
        (cc, ct),
    ]:
        feeds(left, right)

    def swap(key: str, shape: tuple[int, ...], fn: Any) -> None:
        v = init[key]
        t = nh.to_array(v)
        assert t.shape == shape and t.dtype == np.float16 and sum(key in n.input for n in old) == 1
        v.CopyFrom(nh.from_array(np.ascontiguousarray(fn(t)), name=key))

    src = nodes[a]
    assert list(src.input) == ["/Transpose_47_output_0", "/side_unpack/Add_output_0", "/FR_StemPackRaw_output_0"]
    assert not src.attribute and src.op_type == "FR_TailPackInputs"
    side_mm_w = list(nodes["/side_unpack/MatMul"].input)[1]
    assert list(nodes["/tail_unpack/Conv"].input)[1:] == ["tail_unpack.weight", "tail_unpack.bias"]
    p = np.arange(128).reshape(2, 2, 2, 4, 4).transpose(4, 0, 2, 1, 3).reshape(-1)
    assert np.array_equal(np.sort(p), np.arange(128))
    swap("tail_unpack.weight", (128, 128, 3, 3), lambda w: w[p])
    swap(side_mm_w, (128, 128), lambda w: w[:, p])
    for key in ["tail_unpack.bias", "side_unpack.bias"]:
        swap(key, (128,), lambda w: w[p])

    def rearrange(w: np.ndarray) -> np.ndarray:
        v = np.pad(w.transpose(0, 2, 3, 1).reshape(32, 432), ((0, 0), (0, 16)))
        return v.reshape(32, 14, 4, 2, 4).transpose(1, 3, 0, 2, 4).reshape(28, 32, 16)

    swap("tail_mix.weight", (32, 48, 3, 3), rearrange)
    assert _attrs(nodes[bt]) == {"perm": [0, 3, 1, 2]} and _attrs(nodes[ct]) == {"perm": [0, 2, 3, 1]}
    assert _attrs(nodes[cc]) == {"pads": [1] * 4, "kernel_shape": [3, 3], "dilations": [1, 1], "strides": [1, 1], "group": 1}
    assert list(nodes[cc].input[1:]) == ["tail_mix.weight", "tail_mix.bias"]
    mix = oh.make_node("FR312_Mix48", [*src.input, "tail_mix.weight", "tail_mix.bias"], list(nodes[ct].output), name="FR312_Mix48")
    new = [mix if n.name == a else n for n in old if n.name not in {bt, cc, ct}]
    del g.node[:]
    g.node.extend(new)
    return m


def _fuse_bar(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    init = {x.name: x for x in g.initializer}
    old = list(g.node)
    nodes = {n.name: n for n in old}

    def check(x: str) -> list[str]:
        return [n.name for n in old if x in n.input]

    assert not g.value_info
    x0, x1 = "/FR_ReverseProjAdd_output_0", "/Transpose_25_output_0"
    for n, src, perm in [
        ("48", x0, [0, 3, 1, 2]),
        ("25", "/Add_6_output_0", [0, 2, 3, 1]),
        ("49", "/side_tap/Conv_output_0", [0, 2, 3, 1]),
        ("52", "/side_tap_1/Conv_output_0", [0, 2, 3, 1]),
    ]:
        t = nodes["/Transpose_" + n]
        assert t.op_type == "Transpose" and list(t.input) == [src] and _attrs(t) == {"perm": perm}
    wkey, bkey = "phase_head.side_tap.weight", "phase_head.side_tap.bias"
    taps = ["/side_tap/Conv", "/side_tap_1/Conv"]
    assert check(wkey) == check(bkey) == taps
    for n, src in zip(taps, ["/Transpose_48_output_0", "/Add_6_output_0"]):
        assert list(nodes[n].input) == [src, wkey, bkey]
        assert _attrs(nodes[n]) == {"pads": [1] * 4, "kernel_shape": [3, 3], "dilations": [1, 1], "strides": [1, 1], "group": 1}
    w, b = nh.to_array(init[wkey]), nh.to_array(init[bkey])
    assert w.shape == (64, 128, 3, 3) and b.shape == (64,) and w.dtype == b.dtype == np.float16
    p = np.arange(64).reshape(16, 4).T.flatten()
    wf = w[p].reshape(64, 4, 32, 3, 3).transpose(1, 3, 4, 0, 2).reshape(36, 64, 32)
    for k, v in [(wkey, wf), (bkey, b[p])]:
        init[k].CopyFrom(nh.from_array(np.ascontiguousarray(v), name=k))
    h = nodes["/FR_TailFuseAndHaar"]
    mix = nodes["FR312_Mix48"]
    ink = nodes["FR312_InkRead"]
    raw, full, sp0, sp1, priv, orig = h.input
    (bias,) = [nd for nd in old if nd.op_type == "Constant" and list(nd.output) == [orig]]
    act, bar, src = h.output
    assert _attrs(h) == {"has_bias": 1, "tail_linear_blend": 0.25}
    assert [raw, full, sp0, sp1, priv] == [
        "/Transpose_51_output_0",
        "/FR_StemPackRaw_output_0",
        "/Transpose_49_output_0",
        "/Transpose_52_output_0",
        "/Transpose_40_output_0",
    ]
    assert list(mix.output) == [raw] and ink.input[1] == raw and ink.input[3] == orig
    assert check(raw) == [h.name, ink.name]

    def make(k: str, inputs: list[str], outputs: list[str]) -> onnx.NodeProto:
        return oh.make_node(k, inputs, outputs, name=k)

    newops = [
        bias,
        make("FR312_MixAct", [*mix.input, orig], ["spindle.primary", act]),
        make("FR312_PhaseBar", [x0, x1, wkey, bkey], [bar]),
        make("FR312_Haar32", [act, full, bar, priv], [src]),
    ]
    ink.input[1] = "spindle.primary"
    ink.op_type = ink.name = "FR312_InkPrimary"
    remove = {mix.name, bias.name, *taps, "/Transpose_48", "/Transpose_49", "/Transpose_52"}
    assert all(
        check(nodes[n].output[0]) and set(check(nodes[n].output[0])) <= remove | {h.name}
        for n in remove - {bias.name}
    )
    new = []
    for n in old:
        if n.name == h.name:
            new.extend(newops)
        elif n.name not in remove:
            new.append(n)
    del g.node[:]
    g.node.extend(new)
    return m


def _fuse_stem(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    nodes = {x.name: x for x in g.node}
    init = {x.name: x for x in g.initializer}
    assert not g.value_info

    old = nodes["/FR_StemPackRaw"]
    center, raw = old.input
    full = old.output[0]
    assert [center, raw] == ["/Cast_1_output_0", "/Transpose_output_0"]
    assert full == "/FR_StemPackRaw_output_0"
    assert old.op_type == "FR_StemPack" and not old.attribute
    wk, bk = "stem_pack.weight", "stem_pack.bias"
    w = nh.to_array(init[wk])
    b = nh.to_array(init[bk])
    assert b.shape == (128,) and b.dtype == np.float16 and np.all(b != 0)
    assert w.shape == (128, 80, 3, 3) and not np.any(w[:, 76:]) and w.dtype == np.float16
    xy = w.transpose(2, 3, 0, 1).reshape(9, 128, 80)
    t = np.pad(xy[:, :, 64:], ((0, 1), (0, 0), (0, 0))).reshape(5, 2, 128, 16).transpose(0, 2, 1, 3).reshape(5, 128, 32)
    wf = np.ascontiguousarray(np.concatenate([xy[:, :, :32], xy[:, :, 32:64], t]))
    assert sum(wk in n.input for n in g.node) == 2
    init[wk].CopyFrom(nh.from_array(wf, name=wk))

    def make(k: str, inputs: list[str], o: str) -> onnx.NodeProto:
        return oh.make_node(k, inputs, [o], name=k)

    new = [make("FR312_StemGelu", [raw], full)]
    kill = {old.name}
    for i, (a, b_n, cn) in enumerate([("1", "2", "/stem_pack/Conv"), ("3", "4", "/stem_pack_1/Conv")]):
        t0, t1 = nodes["/Transpose_" + a], nodes["/Transpose_" + b_n]
        assert list(t0.input) == [old.output[i + 1]] and _attrs(t0) == {"perm": [0, 3, 1, 2]}
        assert list(nodes[cn].input) == [t0.output[0], wk, bk]
        assert _attrs(nodes[cn]) == {"pads": [1] * 4, "kernel_shape": [3, 3], "dilations": [1, 1], "strides": [1, 1], "group": 1}
        assert list(t1.input) == list(nodes[cn].output) and _attrs(t1) == {"perm": [0, 2, 3, 1]}
        for value, consumer in [(old.output[i + 1], t0.name), (t0.output[0], cn), (nodes[cn].output[0], t1.name)]:
            assert [n.name for n in g.node if value in n.input] == [consumer]
        kill.update({t0.name, cn, t1.name})
        new.append(make("FR312_StemRead" + str(i), [full, center, wk, bk], t1.output[0]))
    assert [n.name for n in g.node if new[2].output[0] in n.input] == ["/FR_PhaseCrossing"]
    buf = []
    for n in g.node:
        if n.name == old.name:
            buf.extend(new[:2])
        if n.name == "/FR_PhaseCrossing":
            buf.append(new[2])
        if n.name not in kill:
            buf.append(n)
    del g.node[:]
    g.node.extend(buf)
    return m


def _fuse_side(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    nodes = {x.name: x for x in g.node}
    init = {x.name: x for x in g.initializer}

    paths = [
        "/conv_s_3/Conv/NativeSum",
        "/conv_s_3/Conv/RetainNCHW",
        "/Transpose_43",
        "/FR_RMSCondition_10",
        "/side_unpack/MatMul",
        "/side_unpack/Add",
    ]
    ops = [nodes[k] for k in paths]
    wk = list(ops[-2].input)[1]
    bk = "side_unpack.bias"
    assert [n.op_type for n in ops] == ["FR312_Residual128", "Transpose", "Transpose", "FR_RMSCondition", "MatMul", "Add"]
    assert [_attrs(n) for n in ops] == [{}, dict(perm=[0, 3, 1, 2]), dict(perm=[0, 2, 3, 1]), {}, {}, {}]
    for n, consumer in zip(ops, paths[1:] + ["FR312_MixAct"]):
        assert len(n.output) == 1 and [k.name for k in g.node if n.output[0] in k.input] == [consumer]
        assert all(v.name != n.output[0] for v in g.output)
    assert list(ops[-2].input) == [ops[-3].output[0], wk] and list(ops[-1].input) == [bk, ops[-2].output[0]]
    assert list(ops[0].input[2:]) == ["cross_g5.conv_s.weight", "cross_g5.conv_s.bias"]
    assert sum(wk in n.input for n in g.node) == 1
    w, b = nh.to_array(init[wk]), nh.to_array(init[bk])
    assert w.dtype == b.dtype == np.float16 and w.shape == (128, 128) and b.shape == (128,)
    w = np.ascontiguousarray(w.reshape(8, 16, 128).transpose(0, 2, 1))
    init[wk].CopyFrom(nh.from_array(w, name=wk))
    tag = "FR312_SideUnpack"
    new = oh.make_node(tag, [*ops[0].input, wk, bk], ops[-1].output, name=tag)
    buf = [new if n.name == paths[0] else n for n in g.node if n.name not in paths[1:]]
    del g.node[:]
    g.node.extend(buf)
    return m


def _fuse_win(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    nodes = {x.name: x for x in g.node}

    inp, conv, out = nodes["/Transpose_55"], nodes["/Conv"], nodes["/Transpose_56"]
    assert _attrs(inp) == {"perm": [0, 3, 1, 2]} and _attrs(out) == {"perm": [0, 2, 3, 1]}
    assert _attrs(conv) == dict(pads=[1] * 4, dilations=[1, 1], kernel_shape=[3, 3], strides=[1, 1], group=1)
    assert conv.op_type == "Conv" and inp.op_type == out.op_type == "Transpose"
    wf = next(nd for nd in g.node if nd.op_type == "Constant" and list(nd.output) == [conv.input[1]])
    bf = next(nd for nd in g.node if nd.op_type == "Constant" and list(nd.output) == [conv.input[2]])
    w, b = nh.to_array(_attrs(wf)["value"]), nh.to_array(_attrs(bf)["value"])
    assert w.shape == (8, 80, 3, 3) and b.shape == (8,) and w.dtype == b.dtype == np.float16
    assert not np.any(b.view(np.uint16)) and not np.any(w[4:].view(np.uint16))
    assert list(conv.input) == [inp.output[0], wf.output[0], bf.output[0]]
    assert list(inp.input) == ["/FR_DetailHeadGate_output_0"]
    assert list(out.input) == list(conv.output)
    for n in (inp, wf, bf, conv):
        assert len(n.output) == 1 and [x.name for x in g.node if n.output[0] in x.input] == [out.name if n == conv else conv.name]
    packed = _win_weights(w)
    assert np.isfinite(packed).all()
    wn = "luma.wino"
    assert all(x.name != wn for x in g.initializer)
    g.initializer.append(nh.from_array(packed, name=wn))
    tag = "FR312_LumaRead"
    new = oh.make_node(tag, [inp.input[0], wn], out.output, name=tag)
    drop = {n.name for n in (inp, wf, bf, conv)}
    buf = [new if n.name == out.name else n for n in g.node if n.name not in drop]
    del g.node[:]
    g.node.extend(buf)
    return m


def _fuse_tail(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    nmap = {n.name: n for n in g.node}
    initializers = {x.name: x for x in g.initializer}

    path = [
        "/conv_after/Conv/NativeSum",
        "/conv_after/Conv/RetainNCHW",
        "/Transpose_45",
        "/FR_RMSCondition_11",
        "/Transpose_46",
        "/tail_unpack/Conv",
        "/Transpose_47",
    ]
    o = [nmap[k] for k in path]
    assert [n.op_type for n in o] == ["FR312_Residual128", "Transpose", "Transpose", "FR_RMSCondition", "Transpose", "Conv", "Transpose"]
    for n, c in zip(o, path[1:] + ["FR312_MixAct"]):
        assert [k.name for k in g.node if n.output[0] in k.input] == [c]
    for i, p in ((1, [0, 3, 1, 2]), (2, [0, 2, 3, 1]), (4, [0, 3, 1, 2]), (6, [0, 2, 3, 1])):
        assert _attrs(o[i]) == {"perm": p}
    assert _attrs(o[5]) == {"pads": [1] * 4, "kernel_shape": [3, 3], "dilations": [1, 1], "strides": [1, 1], "group": 1}
    assert all(not _attrs(o[i]) for i in (0, 3))
    assert list(o[5].input[1:]) == ["tail_unpack.weight", "tail_unpack.bias"]
    wk, bk = o[5].input[1:]
    w, b = nh.to_array(initializers[wk]), nh.to_array(initializers[bk])
    assert w.shape == (128, 128, 3, 3) and b.shape == (128,) and w.dtype == b.dtype == np.float16
    assert sum(wk in n.input for n in g.node) == 1
    w = w.reshape(128, 4, 32, 3, 3).transpose(1, 3, 4, 0, 2).reshape(36, 128, 32)
    initializers[wk].CopyFrom(nh.from_array(np.ascontiguousarray(w), name=wk))

    def mk(k: str, inp: list[str], y: str) -> onnx.NodeProto:
        return oh.make_node(k, inp, [y], name=k)

    new = {
        path[0]: mk("FR312_ResidualRms", list(o[0].input), o[3].output[0]),
        path[5]: mk("FR312_TailConv", [o[3].output[0], wk, bk], o[6].output[0]),
    }
    buf = [new.get(n.name, n) for n in g.node if n.name in new or n.name not in path]
    del g.node[:]
    g.node.extend(buf)
    return m


def _fuse_split(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    (gate,) = [n for n in g.node if n.op_type == "FR_DetailHeadGate"]
    (win,) = [n for n in g.node if n.op_type == "FR312_LumaRead"]
    assert not gate.attribute and not win.attribute
    assert len(gate.input) == 6 and len(gate.output) == 1 and list(win.input) == [gate.output[0], "luma.wino"]
    assert [n.name for n in g.node if gate.output[0] in n.input] == [win.name]
    assert gate.input[1] == "/FR_TailFuseAndHaar_output_0"
    assert not any(t.name == gate.output[0] for t in list(g.value_info) + list(g.output))
    win.input.insert(1, gate.input[1])
    del gate.input[1]
    gate.op_type = "FR315_Gate48"
    win.op_type = "FR315_Luma48"
    return m


def _fuse_scale(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    ren = {
        "FR4V_TransformerBlockAdd": "FR316_TransformerAdd",
        "FR4R_FusedFFNAdd": "FR316_FfnAdd",
        "FR_RegionalATD": "FR317_Area",
        "FR_MultiTapReadout": "FR317_MultiTap",
    }
    seen: Counter[tuple[str, int]] = collections.Counter()
    for i, n in enumerate(g.node):
        if n.op_type not in ren:
            continue
        name = n.op_type
        seen[name, len(n.output)] += 1
        n.op_type = ren[name]
        rr = [a.i for a in n.attribute if a.name == "out_rms"]
        if len(n.output) == 1:
            assert not rr
            continue
        assert len(n.output) == 2 and rr == [1]
        dst = g.node[i + 1]
        assert dst.op_type == "FR312_Residual128" and not dst.attribute
        assert list(dst.input[:2]) == [n.output[1], n.output[0]]
        for key in n.output:
            assert [x.name for x in g.node if key in x.input] == [dst.name]
        assert all(t.name != n.output[1] for t in list(g.value_info) + list(g.output))
        dst.op_type = "FR316_ScaleConv"
    assert seen == {
        ("FR4V_TransformerBlockAdd", 1): 33,
        ("FR4V_TransformerBlockAdd", 2): 5,
        ("FR4R_FusedFFNAdd", 1): 7,
        ("FR4R_FusedFFNAdd", 2): 2,
        ("FR_RegionalATD", 2): 1,
        ("FR_MultiTapReadout", 2): 1,
    }
    return m


def _fuse_chart(model: onnx.ModelProto) -> onnx.ModelProto:
    g = model.graph

    def uses(t: str) -> list[str]:
        return [n.name for n in g.node if t in n.input]

    (mm,) = [n for n in g.node if n.name == "/chart_d/MatMul"]
    (bridge,) = [n for n in g.node if n.op_type == "FR_ChartBridge"]
    assert mm.op_type == "MatMul" and not mm.attribute and len(mm.input) == 2 and len(mm.output) == 1
    assert list(bridge.input) == [mm.output[0], "/FR_StemPackRaw_output_0", "chart_e.weight"]
    assert [(a.name, a.i) for a in bridge.attribute] == [("dual", 0)] and len(bridge.output) == 1
    assert uses(mm.output[0]) == [bridge.name] and uses(mm.input[1]) == [mm.name]
    assert not {mm.output[0], mm.input[1]} & {i.name for i in [*g.output, *g.value_info, *g.input]}
    raw = {v.name: v for v in g.initializer}
    e_arr = nh.to_array(raw["chart_e.weight"])
    w = raw[mm.input[1]]
    w_arr = nh.to_array(w)
    assert w_arr.shape == (128, 128) and e_arr.shape == (32, 16) and w_arr.dtype == e_arr.dtype == np.float16
    fused = np.ascontiguousarray(w_arr.reshape(8, 16, 128).transpose(0, 2, 1))
    w.CopyFrom(nh.from_array(fused, mm.input[1]))
    bridge.op_type = "FR318_ChartGemm"
    bridge.input[:] = [mm.input[0], bridge.input[1], mm.input[1], bridge.input[2]]
    del bridge.attribute[:]
    g.node.remove(mm)
    return model


def _fuse_exit(m: onnx.ModelProto) -> onnx.ModelProto:
    g = m.graph
    (block,) = [n for n in g.node if n.op_type == "FR4V_TransformerBlockSub"]
    (mm,) = [n for n in g.node if n.name == "/MatMul"]
    val = next(n for n in g.node if n.op_type == "Constant" and list(n.output) == [mm.input[1]])

    def users(t: str) -> list[str]:
        return [n.name for n in g.node if t in n.input]

    assert mm.op_type == "MatMul" and val.op_type == "Constant"
    assert len(block.input) == 22 and len(block.output) == len(mm.output) == len(val.output) == 1
    assert {a.name: a.i for a in block.attribute} == dict(
        far_shift=16, half_qk=1, hwc8=0, n_near=2, near_shift=4, pack_qk=1, qk_norm=1, rev=1, v_perm=1,
    )
    assert list(mm.input) == [block.output[0], val.output[0]]
    assert users(mm.input[0]) == users(mm.input[1]) == [mm.name]
    assert users(mm.output[0]) == ["FR312_DetailRead"]
    assert not any(x.name == "exit.weight_p32" for x in g.initializer)
    w = nh.to_array(val.attribute[0].t)
    assert w.shape == (128, 128) and w.dtype == np.float16 and np.isfinite(w).all()
    p = np.ascontiguousarray(w.reshape(128, 4, 4, 4, 2).transpose(0, 1, 3, 2, 4)).reshape(128, 128)
    g.initializer.append(nh.from_array(p, "exit.weight_p32"))
    block.input.append("exit.weight_p32")
    block.op_type = "FR319_TransformerExit"
    block.output[0] = mm.output[0]
    g.node.remove(mm)
    g.node.remove(val)
    return m


def _apply_fused_transforms(payload: bytes) -> bytes:
    if not __debug__:
        raise RuntimeError("Graph topology verification requires normal Python (no -O).")
    m = onnx.load_from_string(payload)
    for step in (
        _fuse_heads,
        _fuse_residual,
        _fuse_mix,
        _fuse_bar,
        _fuse_stem,
        _fuse_side,
        _fuse_win,
        _fuse_tail,
        _fuse_split,
        _fuse_scale,
        _fuse_chart,
        _fuse_exit,
    ):
        m = step(m)
    return m.SerializeToString()


# ---------------------------------------------------------------------------
# 5. Structural Topology Fingerprinting & Public Export / Manifest API
# ---------------------------------------------------------------------------


def _topology_fingerprint(payload: bytes) -> tuple[str, float]:
    """Compute structural graph hash (ignoring tensor payloads, metadata, and learned alpha_u)."""
    m = onnx.load_from_string(payload)
    del m.metadata_props[:]

    def _validate_tensor(t: onnx.TensorProto) -> None:
        if t.data_location == onnx.TensorProto.EXTERNAL or not np.isfinite(nh.to_array(t)).all():
            raise ValueError("Expected finite embedded tensor: " + t.name)

    alphas: list[float] = []
    for n in m.graph.node:
        for a in n.attribute:
            if a.name == "alpha_u":
                if not np.isfinite(a.f):
                    raise ValueError("Non-finite alpha_u")
                alphas.append(float(a.f))
                a.f = 0.0
            if a.type == AttributeProto.TENSOR:
                _validate_tensor(a.t)
                if n.output[0] not in ("/Constant_output_0", "/Constant_468_output_0"):
                    a.t.raw_data = b""
    for t in m.graph.initializer:
        _validate_tensor(t)
        t.raw_data = b""
    if len(alphas) != 1:
        raise ValueError(f"Expected exactly one alpha_u attribute, found {len(alphas)}")
    return hashlib.sha256(m.SerializeToString()).hexdigest(), alphas[0]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_onnx(
    checkpoint: Path,
    *,
    scale: int = 2,
    size: tuple[int, int] | None = STATIC_SIZE,
    state_key: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export raw unfused FP32 FlashRelay checkpoint to static 576x576 TensorRT-only ONNX bytes + manifest."""
    if scale != 2:
        raise UserError("FlashRelay currently supports scale 2 only.")
    if size is None:
        size = STATIC_SIZE
    if size != STATIC_SIZE:
        raise UserError(f"FlashRelay TensorRT plugins require fixed 576x576 input, got {size[1]}x{size[0]}.")
    check_indexing("--size", size)

    state, _ = read_state(checkpoint, state_key)
    family, _ = detect_family(state)
    if family != "flashrelay_details":
        raise UserError(f"Expected a flashrelay_details checkpoint, got {family}.")
    theta_val = float(state["cell2_theta"].detach().float().item())
    expected_alpha = float(np.float32(1.0 + 0.5 * math.tanh(theta_val)))

    prev_threads = torch.get_num_threads()
    try:
        # Fold deterministically on 1 CPU thread so matmul reductions are thread-count independent.
        torch.set_num_threads(1)
        with torch.device("cpu"):
            raw_model = arch.FlashRelayDetails(scale=scale).eval().requires_grad_(False)
            raw_model.load_state_dict(state, strict=True)
            model = raw_model.prepare_for_export()
    except (RuntimeError, ValueError) as error:
        lines = [ln for ln in str(error).strip().splitlines() if ln.strip()]
        detail = "\n  ".join(lines[:8]) if lines else "state dict mismatch"
        raise UserError(f"Checkpoint weights do not match FlashRelay:\n  {detail}") from error
    finally:
        torch.set_num_threads(prev_threads)
    del state, raw_model

    tail_info = _condition_tail_range(model)
    graph_stats = install_trt_export(model, allow_half_qk=True)
    if graph_stats["blocks"] != 48 or graph_stats["half_qk"] != 48:
        raise RuntimeError(f"Unexpected block/QK count during export: {graph_stats}")

    for name, param in model.named_parameters():
        param.data = param.data.half()
        if not torch.isfinite(param).all():
            raise UserError(f"Non-finite FP16 parameter during export: {name}")
    for name, buf in model.named_buffers():
        if buf.is_floating_point() and not torch.isfinite(buf).all():
            raise UserError(f"Non-finite buffer during export: {name}")

    dummy = torch.zeros((1, 3, size[0], size[1]), dtype=torch.float32)
    with tempfile.TemporaryDirectory(prefix="flashrelay-onnx-") as tmp:
        raw_path = Path(tmp, "raw.onnx")
        with torch.inference_mode():
            torch.onnx.export(
                model.eval(),
                dummy,
                str(raw_path),
                input_names=[INPUT_NAME],
                output_names=[OUTPUT_NAME],
                opset_version=20,
                do_constant_folding=True,
                dynamo=False,
            )
        proto = onnx.load(str(raw_path))

    _rewrite_stem_and_output(proto)
    pack_stats = _pack_gemm_weights(proto, pack_qk=True, pack_v=True)
    pack_stats.update(_fuse_ffn_graph(proto))
    pack_stats.update(_fuse_transformer_blocks(proto))
    pack_stats.update(_fuse_rms_condition_graph(proto))
    _apply_late_packing(proto)
    _insert_ink(proto, model)
    _validate_raw_graph(proto)

    split_bytes = _split_centered_rgb(proto.SerializeToString())
    split_topo, split_alpha = _topology_fingerprint(split_bytes)
    if split_topo != SPLIT_TOPOLOGY_PIN:
        raise RuntimeError(f"Split-stem topology mismatch: got {split_topo}, expected {SPLIT_TOPOLOGY_PIN}")
    if split_alpha != expected_alpha:
        raise RuntimeError(f"Exported alpha_u ({split_alpha}) does not match cell2_theta ({expected_alpha})")

    packed_bytes = _apply_fused_transforms(split_bytes)
    packed_topo, packed_alpha = _topology_fingerprint(packed_bytes)
    if packed_topo != PACKED_TOPOLOGY_PIN:
        raise RuntimeError(f"Fused topology mismatch: got {packed_topo}, expected {PACKED_TOPOLOGY_PIN}")
    if packed_alpha != expected_alpha:
        raise RuntimeError(f"Fused alpha_u ({packed_alpha}) does not match cell2_theta ({expected_alpha})")

    final_proto = onnx.load_from_string(packed_bytes)
    spec: dict[str, Any] = {
        "model": "flashrelay_details",
        "scale": scale,
        "dynamic": False,
        "height": size[0],
        "width": size[1],
        "alignment": ALIGNMENT,
        "input_name": INPUT_NAME,
        "output_name": OUTPUT_NAME,
    }
    structure = {
        "topology": packed_topo,
        "split_topology": split_topo,
        "alpha_u": packed_alpha,
    }
    manifest: dict[str, Any] = {
        "format": "flashrelay-trt",
        "family": "flashrelay_details",
        "schema": _SCHEMA_ID,
        "backend_revision": BACKEND_REVISION,
        "specialization": spec,
        "structure": structure,
        "checkpoint_sha256": _file_sha256(checkpoint),
        "tail": tail_info,
        "graph": graph_stats,
        "packing": pack_stats,
        "ops": dict(Counter(n.op_type for n in final_proto.graph.node)),
    }
    entry = final_proto.metadata_props.add()
    entry.key = MANIFEST_KEY
    entry.value = json.dumps(manifest, separators=(",", ":"))
    return final_proto.SerializeToString(), manifest


def read_manifest(onnx_bytes: bytes) -> dict[str, Any]:
    """Read and strictly validate the FlashRelay ONNX manifest, fused topology, and alpha_u."""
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
            if manifest.get("schema") != _SCHEMA_ID or manifest.get("backend_revision") != BACKEND_REVISION:
                raise UserError(
                    f"ONNX file belongs to an older FlashRelay backend ({manifest.get('schema')}/"
                    f"{manifest.get('backend_revision')}); re-export from the checkpoint."
                )
            sha = manifest.get("checkpoint_sha256")
            if not (isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdefABCDEF" for c in sha)):
                raise UserError("ONNX manifest is missing a valid checkpoint_sha256 digest.")
            spec = manifest.get("specialization")
            if (
                not isinstance(spec, dict)
                or spec.get("model") not in ("flashrelay", "flashrelay_details")
                or spec.get("scale") != 2
                or spec.get("dynamic") is not False
                or (spec.get("height"), spec.get("width")) != STATIC_SIZE
            ):
                raise UserError("ONNX manifest does not match static 576x576 flashrelay_details 2x.")
            structure = manifest.get("structure")
            if not isinstance(structure, dict) or "alpha_u" not in structure or "topology" not in structure:
                raise UserError("ONNX manifest is missing graph topology metadata.")
            try:
                actual_topo, actual_alpha = _topology_fingerprint(onnx_bytes)
            except ValueError as error:
                raise UserError(f"ONNX graph integrity check failed: {error}") from error
            if actual_topo != PACKED_TOPOLOGY_PIN or actual_topo != structure["topology"]:
                raise UserError("ONNX graph topology does not match the verified fused FlashRelay layout.")
            if actual_alpha != float(np.float32(structure["alpha_u"])):
                raise UserError("ONNX graph alpha_u does not match manifest.")
            return manifest
    raise UserError("This .onnx file was not written by flashrelay-convert.")
