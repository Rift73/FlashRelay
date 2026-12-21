"""FlashRelay: dual-origin bifocal super-resolution Transformer with tile-routed context.

RGB input (B, 3, H, W) produces (B, 3, 2*H, 2*W) for scale=2. The model packs 2x2
input neighborhoods into two half-resolution PixelUnshuffle-2 (PU2) streams at origins
(0, 0) and (1, 1), combines W8+W32 bifocal attention with stationary 2D Fourier bias,
adds nine tile-routed Flash-IET blocks and one regional Flash-ATD block, and refines
high-frequency structure through a two-block exit tower and Haar phase head.

Model geometry:
    Width           128 channels (4 heads: d_qk=24 + 8 Fourier dims, d_v=32; FFN 128)
    Trunk (G0-G4)   33 blocks across 5 groups: depths (7, 6, 7, 6, 7)
    Synthesis (G5)  13 blocks with a 3-tap residual readout
    Exit tower      2 blocks feeding a luma/chroma-separated Haar sub-pixel detail head
    Total           48 active blocks (8.763M folded parameters; 8.765M legacy)

Training and export:
    Low-fan-in structural weights (3x3 depthwise convs, far Fourier amplitudes, and
    stem_full) use SlowGain x4 reparameterization during training (exact identity at
    step 0), paired with smooth positive gain bounds and Schatten-8 spectral caps.
    Before inference or export, call `prepare_for_export()` on an eval copy to fold
    all SlowGain factors, gain bounds, spectral caps, and weight norms losslessly
    into plain tensors (ONNX/TensorRT export additionally materializes the detail-head
    branches into static conv kernels). Keep the unfolded checkpoint for training.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
import math
from pathlib import Path
import re
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

_SDPA_OPS = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
)


def _selective_checkpoint_policy(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> CheckpointPolicy:
    del ctx, args, kwargs
    # Recompute SDPA forward inside backward so (Q, K_c, V_c, O, LSE) always
    # come from one numerically identical execution; saving forward O/LSE with
    # recomputed centered keys can overflow exp(S_recomp - LSE_saved) under compile.
    if op in _SDPA_OPS:
        return CheckpointPolicy.MUST_RECOMPUTE
    return CheckpointPolicy.PREFER_RECOMPUTE


_private_checkpoint_policy = _selective_checkpoint_policy


def _run_selective_ckpt(fn: Any, *args: Any, policy: Any = _selective_checkpoint_policy) -> Any:
    first = args[0]
    ctx_mgr: Any = nullcontext()
    if not torch.compiler.is_compiling() and torch.is_autocast_enabled(first.device.type):
        ctx_mgr = torch.autocast(
            first.device.type,
            dtype=torch.get_autocast_dtype(first.device.type),
            cache_enabled=False,
        )
    with ctx_mgr:
        return checkpoint(
            fn,
            *args,
            use_reentrant=False,
            context_fn=partial(create_selective_checkpoint_contexts, policy),
        )


def _load_cuda_accel() -> Any:
    """Import optional `traiNNer.ops.flashrelay_accel` if installed alongside FlashRelay."""
    try:
        from traiNNer.ops import flashrelay_accel

        return flashrelay_accel
    except Exception:
        pass
    here = Path(__file__).resolve().parent
    if (here / "traiNNer" / "ops" / "flashrelay_accel.py").is_file():
        here_str = str(here)
        if here_str not in sys.path:
            sys.path.insert(0, here_str)
        try:
            from traiNNer.ops import flashrelay_accel

            return flashrelay_accel
        except Exception:
            pass
    return None


_CUDA_ACCEL: Any = _load_cuda_accel()


def prewarm_device_tables(device: torch.device, max_th: int = 8, max_tw: int = 8) -> None:
    """Pre-populate static coordinate/offset tables on CUDA before CUDA Graph capture."""
    if _CUDA_ACCEL is not None and _CUDA_ACCEL.ensure_loaded(allow_jit=True):
        _CUDA_ACCEL.prewarm_device_tables(device, _SEED_OFFSETS, max_th=max_th, max_tw=max_tw)

_RGB_MEAN = (0.4488, 0.4371, 0.4040)
_AMP_BOUND = 2.0
_SQRT_2 = math.sqrt(2.0)
_SQRT_7_8 = math.sqrt(7.0 / 8.0)
_SQRT_1_8 = math.sqrt(1.0 / 8.0)
_SLOW_GAIN = 4.0
_LEGACY_GAIN_SPAN = 1.5
_RESIDUAL_SPECTRAL_CAP = 2.0
_TAIL_SPECTRAL_CAP = 4.0
_GAIN_LO = 0.1
_GAIN_HI = 2.5
_GAIN_SPAN = _GAIN_HI - _GAIN_LO
_GAIN_INV_SLOPE = 1.0 / 0.5625
_GAIN_BIAS = math.log(0.6)
_CHART_SPECTRAL_CAP = 8.0
_ATD_GATE_BOUND = 3.0
_ATD_TAU_MAX = 16.0
_ATD_TAU_INIT = math.log(4.0 / (_ATD_TAU_MAX - 4.0))
_TAIL_LINEAR_BLEND = 0.25
_SMOOTH_Q_SPECS: dict[tuple[int, int], int] = {(1, 2): 0}

# High-gain blocks protected in full FP32 during legacy low-precision training or migration.
_FP32_G0_BLOCKS: frozenset[int] = frozenset((0, 1, 2))
_FP32_G5_BLOCKS: frozenset[int] = frozenset((0,))

# Trunk groups G0-G4: per-block (n_near, near_shift, far_shift); 33 blocks total.
_TRUNK_SPECS: tuple[tuple[tuple[int, int, bool], ...], ...] = (
    ((4, 0, False), (2, 4, True), (2, 0, False), (2, 4, False), (2, 0, True), (2, 4, False), (2, 0, True)),
    ((2, 0, False), (2, 4, True), (2, 0, False), (2, 4, False), (2, 0, True), (2, 4, False)),
    ((2, 0, False), (2, 4, True), (2, 0, False), (2, 4, False), (2, 0, True), (2, 4, False), (2, 0, True)),
    ((2, 0, False), (2, 4, True), (2, 0, False), (2, 4, False), (2, 0, True), (2, 4, False)),
    ((2, 0, False), (2, 4, True), (1, 0, False), (1, 0, True), (2, 4, False), (1, 0, True), (2, 4, False)),
)
_TRUNK_MID_CONV = {0, 2}
_TRUNK_IET_ROLES: dict[int, dict[int, str]] = {
    2: {2: "seed", 3: "reuse", 5: "explore"},
    4: {4: "seed", 6: "explore"},
}

# Synthesis stage G5: 13 blocks with residual taps at indices 3, 7, 11, and 12.
_G5_SPEC: tuple[tuple[int, int, bool], ...] = (
    (2, 0, False), (2, 4, False), (1, 0, True), (1, 4, False),
    (2, 0, False), (2, 4, False), (1, 0, True), (1, 4, False),
    (2, 0, False), (2, 4, False), (2, 0, True), (1, 4, False),
    (2, 0, False),
)
_G5_IET_ROLES: dict[int, str] = {0: "seed", 1: "reuse", 4: "explore", 5: "reuse"}

# Fixed 16-neighbor seed pool for Flash-IET (8 immediate + 8 dilated tile probes).
_SEED_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
    (-2, 0),  (2, 0),  (0, -2), (0, 2),
    (-3, -3), (-3, 3), (3, -3), (3, 3),
)
_SEED_LOC_LAMBDA = 0.12
_EXPLORE_LOC_LAMBDA = 0.04


# ---------------------------------------------------------------------------
# 1. Input Padding and Dual-Origin Grid Packing
# ---------------------------------------------------------------------------


def _mirror_pad_bhwc(x: Tensor, top: int, bottom: int, left: int, right: int) -> Tensor:
    """Deterministic NHWC reflection padding."""
    h, w = x.shape[1], x.shape[2]
    if top > 0 or bottom > 0:
        parts: list[Tensor] = []
        if top > 0:
            parts.append(x[:, 1 : top + 1, :, :].flip(1) if h > top else x[:, :1, :, :].expand(-1, top, -1, -1))
        parts.append(x)
        if bottom > 0:
            parts.append(
                x[:, h - 1 - bottom : h - 1, :, :].flip(1)
                if h > bottom
                else x[:, -1:, :, :].expand(-1, bottom, -1, -1)
            )
        x = torch.cat(parts, dim=1)
    if left > 0 or right > 0:
        parts = []
        if left > 0:
            parts.append(x[:, :, 1 : left + 1, :].flip(2) if w > left else x[:, :, :1, :].expand(-1, -1, left, -1))
        parts.append(x)
        if right > 0:
            parts.append(
                x[:, :, w - 1 - right : w - 1, :].flip(2)
                if w > right
                else x[:, :, -1:, :].expand(-1, -1, right, -1)
            )
        x = torch.cat(parts, dim=2)
    return x


def _window_pad(size: int, ws: int, shift: int) -> tuple[int, int]:
    """Symmetric shift and tail padding so a spatial axis divides evenly by `ws`."""
    if shift == 0:
        return 0, (-size) % ws
    total = ((size + shift + ws - 1) // ws) * ws
    return shift, total - size - shift


def _pack_origin11_nchw(lr_nchw: Tensor) -> Tensor:
    """Shift an LR map by (+1, +1) with 1-px border reflection, then PixelUnshuffle(2)."""
    h, w = lr_nchw.shape[-2:]
    mode = "reflect" if (h > 1 and w > 1) else "replicate"
    shifted = F.pad(lr_nchw, (0, 1, 0, 1), mode=mode)[:, :, 1:, 1:]
    return F.pixel_unshuffle(shifted, 2)


def _unpack_origin11_fill(s_nchw: Tensor, fallback_lr: Tensor) -> Tensor:
    """Unpack origin-(1,1) tokens onto LR [1:, 1:], filling top row and left col from `fallback_lr`."""
    raw = F.pixel_shuffle(s_nchw, 2)
    h, w = raw.shape[-2:]
    top = fallback_lr[:, :, :1, :]
    body = torch.cat((fallback_lr[:, :, 1:, :1], raw[:, :, : h - 1, : w - 1]), dim=3)
    return torch.cat((top, body), dim=2)


def _unpack_origin11_zero(s_nchw: Tensor) -> Tensor:
    """Unpack origin-(1,1) tokens onto LR [1:, 1:], zero-padded on top row and left col."""
    raw = F.pixel_shuffle(s_nchw, 2)
    h, w = raw.shape[-2:]
    return F.pad(raw[:, :, : h - 1, : w - 1], (1, 0, 1, 0), mode="constant", value=0.0)


# ---------------------------------------------------------------------------
# 2. Normalization, Relative Fourier Bias, and Spatial-Gated FFN
# ---------------------------------------------------------------------------


def _ln_noaffine_fp32(x: Tensor) -> Tensor:
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x.float(), (x.shape[-1],), None, None, 1e-5)


def _rms_cond_nhwc(x: Tensor, alpha: Tensor | None = None) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + a * mean(x^2)) in FP32 (NHWC)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=-1, keepdim=True)
        if alpha is not None:
            m2 = m2 * alpha.to(device=xf.device, dtype=torch.float32)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _rms_cond_nchw(x: Tensor, alpha: Tensor | None = None) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + a * mean(x^2)) in FP32 (NCHW)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=1, keepdim=True)
        if alpha is not None:
            m2 = m2 * alpha.to(device=xf.device, dtype=torch.float32)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _qk_bound_norm(qkvg: Tensor, alpha: Tensor | None = None) -> Tensor:
    """Per-token, per-head bounded Q/K content normalization before Fourier concat and IET routing."""
    qk = qkvg[..., :192]
    vg = qkvg[..., 192:]
    with torch.amp.autocast(device_type=qkvg.device.type, enabled=False):
        qkf = qk.float().view(*qk.shape[:-1], 8, 24)
        m2 = qkf.square().mean(dim=-1, keepdim=True)
        if alpha is not None:
            a = alpha.to(device=qkf.device, dtype=torch.float32)
            inv = torch.sqrt(1.0 + a) * torch.rsqrt(1.0 + a * m2)
        else:
            inv = _SQRT_2 * torch.rsqrt(1.0 + m2)
        qk_hat = (qkf * inv).reshape_as(qk).to(qkvg.dtype)
    return torch.cat((qk_hat, vg), dim=-1)


def _pos_bound_gain(g: Tensor, hi: Tensor | None = None) -> Tensor:
    """Strictly positive smooth gain bound in (0.1, hi) with exact f(1)=1, f'(1)=1."""
    if hi is None:
        return _GAIN_LO + _GAIN_SPAN * torch.sigmoid((g - 1.0) * _GAIN_INV_SLOPE + _GAIN_BIAS)
    hi_f = hi.to(device=g.device, dtype=torch.float32)
    span = hi_f - _GAIN_LO
    p = (1.0 - _GAIN_LO) / span
    bias = torch.log(p / (1.0 - p))
    inv_slope = 1.0 / (span * p * (1.0 - p))
    return _GAIN_LO + span * torch.sigmoid((g - 1.0) * inv_slope + bias)


def _pos_bound_gain_inv(w_eff: Tensor, hi: float = _GAIN_HI) -> Tensor:
    """Exact closed-form inverse of `_pos_bound_gain` for `w_eff` in `(0.1, hi)`."""
    span = float(hi) - _GAIN_LO
    p = (1.0 - _GAIN_LO) / span
    bias = math.log(p / (1.0 - p))
    slope = span * p * (1.0 - p)
    u = ((w_eff.float() - _GAIN_LO) / span).clamp(1e-6, 1.0 - 1e-6)
    return 1.0 + slope * (torch.logit(u) - bias)


def _tail_act(x: Tensor, linear_blend: float | Tensor) -> Tensor:
    if isinstance(linear_blend, Tensor):
        lb = linear_blend.to(device=x.device, dtype=x.dtype)
        return (1.0 - lb) * F.gelu(x) + lb * x
    if linear_blend == 0.0:
        return F.gelu(x)
    return (1.0 - linear_blend) * F.gelu(x) + linear_blend * x


def _apply_smooth_q_w32(
    qkvg: Tensor,
    y: Tensor,
    gate_lin: nn.Linear,
    head_idx: int,
    gate_scale: Tensor | None = None,
) -> Tensor:
    """Blend one non-shifted W32 head's queries with its mirror-padded 32x32 window mean."""
    bsz, h, w, _ = qkvg.shape
    c0 = head_idx * 24
    c1 = c0 + 24
    q_h = qkvg[..., c0:c1]
    pb = (-h) % 32
    pr = (-w) % 32
    q_pad = _mirror_pad_bhwc(q_h, 0, pb, 0, pr) if (pb or pr) else q_h
    hp, wp = q_pad.shape[1], q_pad.shape[2]
    nh, nw = hp // 32, wp // 32
    with torch.amp.autocast(device_type=qkvg.device.type, enabled=False):
        q_bar = q_pad.float().view(bsz, nh, 32, nw, 32, 24).mean(dim=(2, 4))
        q_bar_full = (
            q_bar.unsqueeze(2)
            .unsqueeze(4)
            .expand(bsz, nh, 32, nw, 32, 24)
            .reshape(bsz, hp, wp, 24)[:, :h, :w, :]
        )
        lam = torch.sigmoid(
            F.linear(
                y.float(),
                gate_lin.weight.float(),
                gate_lin.bias.float() if gate_lin.bias is not None else None,
            )
        )
        if gate_scale is not None:
            lam = lam * gate_scale.to(device=lam.device, dtype=torch.float32)
        q_new = ((1.0 - lam) * q_h.float() + lam * q_bar_full).to(qkvg.dtype)
    return torch.cat((qkvg[..., :c0], q_new, qkvg[..., c1:]), dim=-1)


def _schatten8_conv_norm(w: Tensor) -> Tensor:
    """Overflow-proof Schatten-8 operator norm upper bound U(W) = sqrt(kh*kw) * ||W||_{S8}."""
    wf = w.float()
    k = math.sqrt(float(wf.shape[2] * wf.shape[3]))
    mat = wf.reshape(wf.shape[0], -1)
    scale = mat.abs().amax().clamp_min(1e-12)
    ms = mat / scale
    gram = ms @ ms.t()
    g2 = gram @ gram
    return (k * scale) * g2.square().sum().clamp_min(1e-30).pow(0.125)


def _schatten8_linear_norm(w: Tensor) -> Tensor:
    """Overflow-proof Schatten-8 norm ||W||_{S8} for 2D linear weights."""
    wf = w.float()
    scale = wf.abs().amax().clamp_min(1e-12)
    ms = wf / scale
    gram = (ms.t() @ ms) if ms.shape[0] > ms.shape[1] else (ms @ ms.t())
    g2 = gram @ gram
    return scale * g2.square().sum().clamp_min(1e-30).pow(0.125)


def _spectral_bound_weight(w_raw: Tensor, rho: float | Tensor) -> Tensor:
    """Smooth, overflow-proof Schatten-8 spectral cap ||Conv_W||_{2->2} <= rho (folded at export)."""
    with torch.amp.autocast(device_type=w_raw.device.type, enabled=False):
        wf = w_raw.float()
        u = _schatten8_conv_norm(wf)
        rho_f = rho.to(device=wf.device, dtype=torch.float32) if isinstance(rho, Tensor) else float(rho)
        r = u / rho_f
        m = torch.maximum(torch.ones_like(r), r)
        denom = m * ((1.0 / m).pow(8) + (r / m).pow(8)).pow(0.125)
        w_eff = wf / denom
    return w_eff.to(w_raw.dtype)


def _spectral_bound_linear_weight(w_raw: Tensor, rho: float | Tensor) -> Tensor:
    """Smooth, overflow-proof Schatten-8 spectral cap ||W||_2 <= rho for 2D linear weights."""
    with torch.amp.autocast(device_type=w_raw.device.type, enabled=False):
        wf = w_raw.float()
        u = _schatten8_linear_norm(wf)
        rho_f = rho.to(device=wf.device, dtype=torch.float32) if isinstance(rho, Tensor) else float(rho)
        r = u / rho_f
        m = torch.maximum(torch.ones_like(r), r)
        denom = m * ((1.0 / m).pow(8) + (r / m).pow(8)).pow(0.125)
        w_eff = wf / denom
    return w_eff.to(w_raw.dtype)


def _spectral_bound_weight_inv(w_eff: Tensor, rho: float) -> Tensor:
    """Exact closed-form inverse of `_spectral_bound_weight` for `U(w_eff) < rho`."""
    wf = w_eff.float()
    u = _schatten8_conv_norm(wf)
    r = (u / float(rho)).clamp(0.0, 0.999)
    return (wf / (1.0 - r.pow(8)).clamp_min(1e-12).pow(0.125)).to(w_eff.dtype)


def _spectral_bound_linear_weight_inv(w_eff: Tensor, rho: float) -> Tensor:
    """Exact closed-form inverse of `_spectral_bound_linear_weight` for `U(w_eff) < rho`."""
    wf = w_eff.float()
    u = _schatten8_linear_norm(wf)
    r = (u / float(rho)).clamp(0.0, 0.999)
    return (wf / (1.0 - r.pow(8)).clamp_min(1e-12).pow(0.125)).to(w_eff.dtype)


class LayerNorm32(nn.LayerNorm):
    """Channel LayerNorm computed in FP32 and returned in the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__(dim, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(
                x.float(),
                self.normalized_shape,
                self.weight.float() if self.weight is not None else None,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )
        return y.to(x.dtype)


class StationaryFourierPos2D(nn.Module):
    """Stationary 2D relative Fourier bias factorized into 8 query/key lanes."""

    def __init__(
        self,
        heads: int,
        wh: int,
        ww: int,
        rank: int = 8,
        content: int = 24,
        init_low_amp: float = 0.42,
    ) -> None:
        super().__init__()
        if rank != 8:
            raise ValueError(f"Expected Fourier rank 8, got {rank}")
        self.heads = heads
        self.wh = wh
        self.ww = ww
        self.rank = rank
        self.content = content

        wy = math.pi / max(wh, 2)
        wx = math.pi / max(ww, 2)
        diag = math.pi / 8.0
        freq = torch.zeros(heads, 4, 2)
        init_cos = torch.zeros(heads, 4)
        for h in range(heads):
            rot = (h - 0.5 * (heads - 1)) * (math.pi / (6.0 * max(heads, 2)))
            cr, sr = math.cos(rot), math.sin(rot)
            freq[h, 0, 0], freq[h, 0, 1] = wy * cr, wx * sr
            freq[h, 1, 0], freq[h, 1, 1] = -wy * sr, wx * cr
            freq[h, 2, 0], freq[h, 2, 1] = diag * (cr - sr), diag * (sr + cr)
            freq[h, 3, 0], freq[h, 3, 1] = diag * (cr + sr), diag * (sr - cr)
            init_cos[h, :2] = init_low_amp
            init_cos[h, 2:] = 0.20 * init_low_amp

        self.frequency = nn.Parameter(freq)
        self.amplitude_cos = nn.Parameter(init_cos)
        self.amplitude_sin = nn.Parameter(torch.zeros(heads, 4))

    def _eval(self, q_coords: Tensor, k_coords: Tensor) -> tuple[Tensor, Tensor]:
        device = self.frequency.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            freq = self.frequency.float()
            a = (_AMP_BOUND * torch.tanh(self.amplitude_cos.float() / _AMP_BOUND))[:, None, :]
            b = (_AMP_BOUND * torch.tanh(self.amplitude_sin.float() / _AMP_BOUND))[:, None, :]
            qc = q_coords.to(device=device, dtype=torch.float32)
            pq_ph = torch.einsum("nd,hcd->hnc", qc, freq)
            cq, sq = pq_ph.cos(), pq_ph.sin()
            sc = math.sqrt(self.content)
            pq = torch.cat((a * cq + b * sq, a * sq - b * cq), dim=-1) * sc

            kc = k_coords.to(device=device, dtype=torch.float32)
            pk_ph = torch.einsum("nd,hcd->hnc", kc, freq)
            pk = torch.cat((pk_ph.cos(), pk_ph.sin()), dim=-1)
        return pq, pk

    def factors_rect(self, wh: int | None = None, ww: int | None = None) -> tuple[Tensor, Tensor]:
        gh = self.wh if wh is None else wh
        gw = self.ww if ww is None else ww
        dev = self.frequency.device
        gy = torch.arange(gh, device=dev, dtype=torch.float32) - (gh - 1) * 0.5
        gx = torch.arange(gw, device=dev, dtype=torch.float32) - (gw - 1) * 0.5
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        coords = torch.stack((yy, xx), dim=-1).reshape(-1, 2)
        return self._eval(coords, coords)


class SpatialGatedFFN(nn.Module):
    """Spatial-gated feed-forward network with FP32 inner gate normalization and DW3x3."""

    def __init__(self, dim: int = 128, ffn_dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.fc1 = nn.Linear(dim, 2 * ffn_dim)
        self.norm_g = LayerNorm32(ffn_dim)
        self.dw = nn.Conv2d(ffn_dim, ffn_dim, 3, padding=1, groups=ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        a, g = F.gelu(self.fc1(x)).split((self.ffn_dim, self.ffn_dim), dim=-1)
        gn = self.norm_g(g).permute(0, 3, 1, 2)
        g = self.dw(gn).permute(0, 2, 3, 1)
        return self.fc2(a * g)


# ---------------------------------------------------------------------------
# 3. Bifocal Attention Block (W8 Near + W32 Far)
# ---------------------------------------------------------------------------


class BifocalBlock(nn.Module):
    """Split-head attention block combining W8 near heads and W32 (or Flash-IET) far heads."""

    def __init__(
        self,
        dim: int = 128,
        ffn_dim: int = 128,
        n_near: int = 2,
        near_shift: int = 0,
        far_shift: bool = False,
        far_window: int = 32,
        qk_norm: bool = False,
        bounded_wn: bool = False,
        pos_bound: bool = False,
        smooth_q_far_head: int | None = None,
    ) -> None:
        super().__init__()
        if dim != 128 or n_near not in (1, 2, 4):
            raise ValueError(f"Unsupported BifocalBlock geometry dim={dim}, n_near={n_near}")
        self.dim = dim
        self.n_near = n_near
        self.n_far = 4 - n_near
        self.qk_dim = 24
        self.v_dim = 32
        self.near_shift = near_shift
        self.far_shift = far_shift
        self.scale = 1.0 / math.sqrt(self.qk_dim)
        self.qk_norm = bool(qk_norm)
        self.bounded_wn = bool(bounded_wn)
        self.pos_bound = bool(pos_bound)
        self.wn_span = float(_LEGACY_GAIN_SPAN)
        if smooth_q_far_head is not None:
            sqh = int(smooth_q_far_head)
            if self.n_far <= 0 or self.far_shift or not (0 <= sqh < self.n_far):
                raise ValueError(
                    f"smooth_q_far_head={sqh} requires non-shifted far heads (n_far={self.n_far}, far_shift={self.far_shift})"
                )
            self.smooth_q_far_head: int | None = sqh
            self.smooth_q_gate: nn.Linear | None = nn.Linear(dim, 1)
        else:
            self.smooth_q_far_head = None
            self.smooth_q_gate = None

        self.norm1 = LayerNorm32(dim)
        self.qkvg = nn.Linear(dim, 448)
        self.wn_gain: nn.Parameter | None = nn.Parameter(torch.ones(320))
        self.proj = nn.Linear(dim, dim)

        self.near_pos = StationaryFourierPos2D(n_near, 8, 8, rank=8, content=24, init_low_amp=0.42)
        if self.n_far > 0:
            self.far_pos: StationaryFourierPos2D | None = StationaryFourierPos2D(
                self.n_far, far_window, far_window, rank=8, content=24, init_low_amp=0.08
            )
        else:
            self.far_pos = None

        self.norm2 = LayerNorm32(dim)
        self.ffn = SpatialGatedFFN(dim, ffn_dim)

    def effective_wn_gain(self) -> Tensor | None:
        if self.wn_gain is None:
            return None
        g = self.wn_gain.float()
        if self.bounded_wn:
            if self.pos_bound:
                return _pos_bound_gain(g, getattr(self, "_bridge_wn_hi", None))
            span = float(self.wn_span)
            return 1.0 + span * torch.tanh((g - 1.0) / span)
        wn_scale = float(getattr(self, "wn_scale", 1.0))
        return g * wn_scale if wn_scale != 1.0 else g

    def _project_qkvg(self, y: Tensor) -> Tensor:
        if self.wn_gain is None:
            qkvg = self.qkvg(y)
        else:
            w = self.qkvg.weight
            wf = w.float()
            g = self.effective_wn_gain()
            assert g is not None
            w_qk = wf[:192] * (g[:192] / torch.linalg.vector_norm(wf[:192], dim=1).clamp_min(1e-6)).unsqueeze(1)
            w_gate = wf[320:448] * (g[192:320] / torch.linalg.vector_norm(wf[320:448], dim=1).clamp_min(1e-6)).unsqueeze(1)
            w_eff = torch.cat((w_qk, wf[192:320], w_gate), dim=0).to(w.dtype)
            qkvg = F.linear(y, w_eff, self.qkvg.bias)
        return _qk_bound_norm(qkvg, getattr(self, "_bridge_qk_a", None)) if self.qk_norm else qkvg

    def attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if not self.training:
            return F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        # A shared key offset cancels in softmax. Large common K and V offsets
        # amplify roundoff in SDPA backward, even with finite outputs. Center
        # each head over its keys and restore the value mean after attention.
        dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
        k_mean = k.mean(dim=-2, keepdim=True, dtype=dtype)
        v_mean = v.mean(dim=-2, keepdim=True, dtype=dtype)
        centered = F.scaled_dot_product_attention(
            q, (k - k_mean).to(k.dtype), (v - v_mean).to(v.dtype), scale=self.scale
        )
        return (centered + v_mean).to(centered.dtype)

    def _attend_near(self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int) -> Tensor:
        bsz = q_c.shape[0]
        nn_h = self.n_near
        pt, pb = _window_pad(h, 8, self.near_shift)
        pl, pr = _window_pad(w, 8, self.near_shift)
        if pt or pb or pl or pr:
            packed = _mirror_pad_bhwc(torch.cat((q_c, k_c, v), dim=-1), pt, pb, pl, pr)
            q_c, k_c, v = packed.split((nn_h * 24, nn_h * 24, nn_h * 32), dim=-1)
        hp, wp = q_c.shape[1], q_c.shape[2]
        nh, nw = hp // 8, wp // 8
        nwin = bsz * nh * nw

        q_w = q_c.view(bsz, nh, 8, nw, 8, nn_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nn_h, 64, 24)
        k_w = k_c.view(bsz, nh, 8, nw, 8, nn_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nn_h, 64, 24)
        v_w = v.view(bsz, nh, 8, nw, 8, nn_h, 32).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nn_h, 64, 32)

        pq, pk = self.near_pos.factors_rect(8, 8)
        pq = pq.to(q_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        pk = pk.to(k_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        out = self.attention(
            torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w
        )
        out = out.view(bsz, nh, nw, nn_h, 8, 8, 32).permute(0, 1, 4, 2, 5, 3, 6).reshape(bsz, hp, wp, nn_h * 32)
        if pt or pb or pl or pr:
            out = out[:, pt : pt + h, pl : pl + w, :]
        return out

    def _attend_far(self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int) -> Tensor:
        bsz = q_c.shape[0]
        nf_h = self.n_far
        sh = 16 if self.far_shift else 0
        pt, pb = _window_pad(h, 32, sh)
        pl, pr = _window_pad(w, 32, sh)
        if pt or pb or pl or pr:
            packed = _mirror_pad_bhwc(torch.cat((q_c, k_c, v), dim=-1), pt, pb, pl, pr)
            q_c, k_c, v = packed.split((nf_h * 24, nf_h * 24, nf_h * 32), dim=-1)
        hp, wp = q_c.shape[1], q_c.shape[2]
        nh, nw = hp // 32, wp // 32
        nwin = bsz * nh * nw

        q_w = q_c.view(bsz, nh, 32, nw, 32, nf_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nf_h, 1024, 24)
        k_w = k_c.view(bsz, nh, 32, nw, 32, nf_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nf_h, 1024, 24)
        v_w = v.view(bsz, nh, 32, nw, 32, nf_h, 32).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nf_h, 1024, 32)

        assert self.far_pos is not None
        pq, pk = self.far_pos.factors_rect(32, 32)
        pq = pq.to(q_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        pk = pk.to(k_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        out = self.attention(
            torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w
        )
        out = out.view(bsz, nh, nw, nf_h, 32, 32, 32).permute(0, 1, 4, 2, 5, 3, 6).reshape(bsz, hp, wp, nf_h * 32)
        if pt or pb or pl or pr:
            out = out[:, pt : pt + h, pl : pl + w, :]
        return out

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[1], x.shape[2]
        y = self.norm1(x)
        qkvg = self._project_qkvg(y)
        if self.smooth_q_gate is not None and self.smooth_q_far_head is not None:
            qkvg = _apply_smooth_q_w32(
                qkvg,
                y,
                self.smooth_q_gate,
                self.n_near + self.smooth_q_far_head,
                getattr(self, "_bridge_sq_scale", None),
            )
        q_all, k_all, v_all, gate = qkvg.split((96, 96, 128, 128), dim=-1)
        if self.n_far == 0:
            o = self._attend_near(q_all, k_all, v_all, h, w)
        else:
            qn_d, qf_d = self.n_near * 24, self.n_far * 24
            vn_d, vf_d = self.n_near * 32, self.n_far * 32
            q_n, q_f = q_all.split((qn_d, qf_d), dim=-1)
            k_n, k_f = k_all.split((qn_d, qf_d), dim=-1)
            v_n, v_f = v_all.split((vn_d, vf_d), dim=-1)
            o_near = self._attend_near(q_n, k_n, v_n, h, w)
            o_far = self._attend_far(q_f, k_f, v_f, h, w)
            o = torch.cat((o_near, o_far), dim=-1)
        z = x + self.proj(o * torch.sigmoid(gate))
        return z + self.ffn(self.norm2(z))


# ---------------------------------------------------------------------------
# 4. Tile-Routed Sparse Attention (Flash-IET)
# ---------------------------------------------------------------------------


def _iet_pad_to_16(h: int, w: int) -> tuple[int, int, int, int]:
    return 0, (16 - (h % 16)) % 16, 0, (16 - (w % 16)) % 16


def _fourier_local_and_axis(
    far_pos: StationaryFourierPos2D, max_th: int, max_tw: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute intra-tile Fourier factors and per-axis tile-displacement rotation tables."""
    dev = far_pos.frequency.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        freq = far_pos.frequency.float()
        amp_bound = float(_AMP_BOUND)
        a_raw = far_pos.amplitude_cos.float()
        b_raw = far_pos.amplitude_sin.float()
        if isinstance(far_pos, GainFarFourierPos2D):
            g = float(far_pos.amp_gain)
            a_raw = a_raw * g
            b_raw = b_raw * g
        a = (amp_bound * torch.tanh(a_raw / amp_bound))[:, None, :]
        b = (amp_bound * torch.tanh(b_raw / amp_bound))[:, None, :]

        g16 = torch.arange(16, device=dev, dtype=torch.float32) - 7.5
        yy, xx = torch.meshgrid(g16, g16, indexing="ij")
        loc = torch.stack((yy, xx), dim=-1).reshape(256, 2)
        ph = torch.einsum("nd,hcd->hnc", loc, freq)
        cl, sl = ph.cos(), ph.sin()
        sc = math.sqrt(float(far_pos.content))
        pq_loc = torch.cat((a * cl + b * sl, a * sl - b * cl), dim=-1) * sc
        pk_loc = torch.cat((cl, sl), dim=-1)

        dy_vals = torch.arange(-(max_th - 1), max_th, device=dev, dtype=torch.float32) * 16.0
        dx_vals = torch.arange(-(max_tw - 1), max_tw, device=dev, dtype=torch.float32) * 16.0
        phy = dy_vals[None, :, None] * freq[:, None, :, 0]
        phx = dx_vals[None, :, None] * freq[:, None, :, 1]
        return pq_loc, pk_loc, phy.cos(), phy.sin(), phx.cos(), phx.sin()


def _rotate_pk_tiles(
    pk_loc: Tensor,
    cy: Tensor,
    sy: Tensor,
    cx: Tensor,
    sx: Tensor,
    tile_ids: Tensor,
    th: int,
    tw: int,
) -> Tensor:
    """Rotate intra-tile key Fourier factors by exact tile offset Delta = 16 * (t_k - t_q)."""
    _, nf, nt, _ = tile_ids.shape
    dev = tile_ids.device
    q_idx = torch.arange(nt, device=dev, dtype=torch.long)
    qy = (q_idx // tw).view(1, 1, nt, 1)
    qx = (q_idx % tw).view(1, 1, nt, 1)
    dy_idx = (tile_ids // tw - qy) + (th - 1)
    dx_idx = (tile_ids % tw - qx) + (tw - 1)

    h_idx = torch.arange(nf, device=dev, dtype=torch.long).view(1, nf, 1, 1)
    cy_t, sy_t = cy[h_idx, dy_idx], sy[h_idx, dy_idx]
    cx_t, sx_t = cx[h_idx, dx_idx], sx[h_idx, dx_idx]
    rc = (cy_t * cx_t - sy_t * sx_t).unsqueeze(-2)
    rs = (sy_t * cx_t + cy_t * sx_t).unsqueeze(-2)

    c_loc = pk_loc[..., :4].view(1, nf, 1, 1, 256, 4)
    s_loc = pk_loc[..., 4:].view(1, nf, 1, 1, 256, 4)
    return torch.cat((c_loc * rc - s_loc * rs, s_loc * rc + c_loc * rs), dim=-1)


@torch.no_grad()
def _pool_tile_descriptors(q_t: Tensor, k_t: Tensor) -> tuple[Tensor, Tensor]:
    dq = q_t.float().mean(dim=3)
    dk = k_t.float().mean(dim=3)
    dq = dq / dq.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dk = dk / dk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return dq, dk


@torch.no_grad()
def _fp32_lex_key(score: Tensor, tile_id: Tensor) -> Tensor:
    """Order-preserving int64 key for exact lexicographic `(score_fp32 DESC, tile_id ASC)`."""
    sf = (score.float() + 0.0).contiguous()
    bits = sf.view(torch.int32)
    ordered = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    return (ordered.to(torch.int64) << 31) - tile_id.to(torch.int64)


@torch.no_grad()
def _select_top3_lex(
    dq: Tensor,
    dk: Tensor,
    cand_ids: Tensor,
    tw: int,
    loc_lambda: float,
    *,
    exact_ties: bool = True,
) -> Tensor:
    """Deterministic top-3 donor tile selection with exact lexicographic tie-breaking plus self."""
    del exact_ties
    bsz, nf, nt, n_cand = cand_ids.shape
    dev = cand_ids.device
    valid = cand_ids >= 0
    safe_ids = cand_ids.clamp_min(0)

    eq_prev = safe_ids.unsqueeze(-1) == safe_ids.unsqueeze(-2)
    tri = torch.tril(torch.ones(n_cand, n_cand, device=dev, dtype=torch.bool), diagonal=-1)
    is_dup = (eq_prev & tri & valid.unsqueeze(-2)).any(dim=-1)
    q_self = torch.arange(nt, device=dev, dtype=torch.long).view(1, 1, nt, 1)
    valid = valid & (~is_dup) & (safe_ids != q_self)

    flat_dk = dk.reshape(bsz * nf, nt, 24)
    flat_ids = safe_ids.reshape(bsz * nf, nt * n_cand)
    cand_dk = torch.gather(flat_dk, 1, flat_ids.unsqueeze(-1).expand(-1, -1, 24)).reshape(
        bsz, nf, nt, n_cand, 24
    )

    dots = (dq.unsqueeze(3) * cand_dk).sum(dim=-1)
    qy, qx = (q_self // tw).float(), (q_self % tw).float()
    ky, kx = (safe_ids // tw).float(), (safe_ids % tw).float()
    dist = torch.sqrt((ky - qy).square() + (kx - qx).square() + 1e-12) * (1.0 / 16.0)
    score = (dots - loc_lambda * dist).float()
    key = _fp32_lex_key(score, safe_ids).masked_fill(~valid, -(1 << 62))

    top_idx = torch.topk(key, k=3, dim=-1, largest=True, sorted=True).indices
    chosen = torch.gather(safe_ids, -1, top_idx)
    chosen_valid = torch.gather(valid, -1, top_idx)
    chosen = torch.where(chosen_valid, chosen, q_self.expand_as(chosen))
    return torch.cat((q_self.expand(bsz, nf, nt, 1), chosen), dim=-1)


_SEED_OFFSETS_CACHE: dict[torch.device, Tensor] = {}


def _get_seed_offsets(dev: torch.device) -> Tensor:
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    t = _SEED_OFFSETS_CACHE.get(dev)
    if t is None:
        t = torch.tensor(_SEED_OFFSETS, device=dev, dtype=torch.long)
        _SEED_OFFSETS_CACHE[dev] = t
    return t


@torch.no_grad()
def _route_seed_tiles(
    dq: Tensor, dk: Tensor, th: int, tw: int, *, exact_ties: bool = False
) -> Tensor:
    bsz, nf, nt, _ = dq.shape
    dev = dq.device
    q_idx = torch.arange(nt, device=dev, dtype=torch.long)
    qy = (q_idx // tw).unsqueeze(-1)
    qx = (q_idx % tw).unsqueeze(-1)
    offs = _get_seed_offsets(dev)
    cy = qy + offs[:, 0].unsqueeze(0)
    cx = qx + offs[:, 1].unsqueeze(0)
    in_bounds = (cy >= 0) & (cy < th) & (cx >= 0) & (cx < tw)
    cids = torch.where(in_bounds, cy * tw + cx, cy.clamp(0, th - 1) * tw + cx.clamp(0, tw - 1))
    cand_ids = cids.view(1, 1, nt, 16).expand(bsz, nf, nt, 16)
    return _select_top3_lex(dq, dk, cand_ids, tw, _SEED_LOC_LAMBDA, exact_ties=exact_ties)


@torch.no_grad()
def _route_explore_tiles(
    dq: Tensor,
    dk: Tensor,
    seed_ids: Tensor,
    seed_mass: Tensor,
    tw: int,
    *,
    exact_ties: bool = True,
) -> Tensor:
    del exact_ties
    bsz, nf, nt, _ = dq.shape
    m_key = _fp32_lex_key(seed_mass[..., 1:4].float(), seed_ids[..., 1:4])
    top2_slot = torch.topk(m_key, k=2, dim=-1, largest=True, sorted=True).indices + 1
    n12 = torch.gather(seed_ids, -1, top2_slot)

    flat_seed = seed_ids.reshape(bsz * nf, nt, 4)
    n1_list = torch.gather(
        flat_seed, 1, n12[..., 0].reshape(bsz * nf, nt, 1).expand(-1, -1, 4)
    ).reshape(bsz, nf, nt, 4)
    n2_list = torch.gather(
        flat_seed, 1, n12[..., 1].reshape(bsz * nf, nt, 1).expand(-1, -1, 4)
    ).reshape(bsz, nf, nt, 4)
    cand_ids = torch.cat((seed_ids[..., 1:4], n1_list, n2_list), dim=-1)
    return _select_top3_lex(dq, dk, cand_ids, tw, _EXPLORE_LOC_LAMBDA, exact_ties=True)


@torch.no_grad()
def _compute_tile_masses(q_full: Tensor, k_full: Tensor, scale: float, chunk_tiles: int = 128) -> Tensor:
    m_tot = q_full.shape[0]
    dev = q_full.device
    masses = torch.empty((m_tot, 4), device=dev, dtype=torch.float32)
    for s in range(0, m_tot, chunk_tiles):
        e = min(s + chunk_tiles, m_tot)
        qc = q_full[s:e].float() * scale
        kc = k_full[s:e].float()
        lse = torch.empty((e - s, 4, 256), device=dev, dtype=torch.float32)
        for slot in range(4):
            lse[:, slot] = torch.logsumexp(torch.bmm(qc, kc[:, slot].transpose(1, 2)), dim=-1)
        masses[s:e] = torch.softmax(lse, dim=1).mean(dim=-1)
    return masses


def _attend_far_iet(
    blk: BifocalBlock,
    q_c: Tensor,
    k_c: Tensor,
    v: Tensor,
    h: int,
    w: int,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None = None,
    reuse_ids: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    bsz = q_c.shape[0]
    nf = blk.n_far
    pt, pb, pl, pr = _iet_pad_to_16(h, w)
    if pt or pb or pl or pr:
        packed = _mirror_pad_bhwc(torch.cat((q_c, k_c, v), dim=-1), pt, pb, pl, pr)
        q_c, k_c, v = packed.split((nf * 24, nf * 24, nf * 32), dim=-1)
    hp, wp = q_c.shape[1], q_c.shape[2]
    th, tw = hp // 16, wp // 16
    nt = th * tw

    q_t = q_c.view(bsz, th, 16, tw, 16, nf, 24).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 24)
    k_t = k_c.view(bsz, th, 16, tw, 16, nf, 24).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 24)
    v_t = v.view(bsz, th, 16, tw, 16, nf, 32).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 32)

    if role == "reuse":
        assert reuse_ids is not None
        tile_ids = reuse_ids
    else:
        dq, dk = _pool_tile_descriptors(q_t, k_t)
        if role == "seed":
            tile_ids = _route_seed_tiles(dq, dk, th, tw, exact_ties=blk.training)
        elif role == "explore":
            assert seed_state is not None
            tile_ids = _route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw, exact_ties=blk.training)
        else:
            raise ValueError(f"Unknown Flash-IET role: {role}")

    bn = bsz * nf
    flat_ids = tile_ids.reshape(bn, nt * 4)
    k_sel = torch.gather(
        k_t.reshape(bn, nt, 256 * 24), 1, flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24)
    ).reshape(bsz, nf, nt, 4, 256, 24)
    v_sel = torch.gather(
        v_t.reshape(bn, nt, 256 * 32), 1, flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 32)
    ).reshape(bsz, nf, nt, 4, 256, 32)

    assert blk.far_pos is not None
    pq_loc, pk_loc, cy, sy, cx, sx = _fourier_local_and_axis(blk.far_pos, th, tw)
    pq_exp = pq_loc.to(q_t.dtype).view(1, nf, 1, 256, 8).expand(bsz, nf, nt, 256, 8)
    pk_rot = _rotate_pk_tiles(pk_loc, cy, sy, cx, sx, tile_ids, th, tw).to(k_sel.dtype)

    q_full = torch.cat((q_t, pq_exp), dim=-1).reshape(bn * nt, 1, 256, 32)
    k_full = torch.cat((k_sel, pk_rot), dim=-1).reshape(bn * nt, 1, 1024, 32)
    v_full = v_sel.reshape(bn * nt, 1, 1024, 32)
    out = blk.attention(q_full, k_full, v_full)

    out_seed_state = seed_state
    if role == "seed":
        # Validation can inherit training AMP. Keep its route scores finite too.
        stable = blk.training or torch.is_autocast_enabled(q_full.device.type)
        with torch.autocast(device_type=q_full.device.type, enabled=False) if stable else nullcontext():
            keys = k_full.squeeze(1)
            if stable:
                # Use one offset across all four donors to preserve their relative scores.
                keys = keys.float()
                keys = keys - keys.mean(dim=1, keepdim=True)
            masses = _compute_tile_masses(
                q_full.squeeze(1), keys.view(bn * nt, 4, 256, 32), blk.scale
            ).reshape(bsz, nf, nt, 4)
        out_seed_state = (tile_ids, masses)

    out = out.view(bsz, nf, th, tw, 16, 16, 32).permute(0, 2, 4, 3, 5, 1, 6).reshape(bsz, hp, wp, nf * 32)
    if pt or pb or pl or pr:
        out = out[:, pt : pt + h, pl : pl + w, :]
    return out, out_seed_state, tile_ids


def _run_iet_block(
    blk: BifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    h, w = x.shape[1], x.shape[2]
    y = blk.norm1(x)
    qkvg = blk._project_qkvg(y)
    q_all, k_all, v_all, gate = qkvg.split((96, 96, 128, 128), dim=-1)
    qn_d, qf_d = blk.n_near * 24, blk.n_far * 24
    vn_d, vf_d = blk.n_near * 32, blk.n_far * 32
    q_n, q_f = q_all.split((qn_d, qf_d), dim=-1)
    k_n, k_f = k_all.split((qn_d, qf_d), dim=-1)
    v_n, v_f = v_all.split((vn_d, vf_d), dim=-1)
    o_near = blk._attend_near(q_n, k_n, v_n, h, w)
    o_far, out_seed_state, out_ids = _attend_far_iet(
        blk, q_f, k_f, v_f, h, w, role=role, seed_state=seed_state, reuse_ids=reuse_ids
    )
    z = x + blk.proj(torch.cat((o_near, o_far), dim=-1) * torch.sigmoid(gate))
    return z + blk.ffn(blk.norm2(z)), out_seed_state, out_ids


def _run_iet_block_reuse_only(blk: BifocalBlock, x: Tensor, tile_ids: Tensor) -> Tensor:
    out, _, _ = _run_iet_block(blk, x, "reuse", None, tile_ids)
    return out


@torch.no_grad()
def _route_iet_no_grad(
    blk: BifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
) -> tuple[tuple[Tensor, Tensor] | None, Tensor]:
    """Compute IET tile IDs (and seed donor masses) without running full block attention/FFN."""
    bsz, h, w, _ = x.shape
    nf = blk.n_far
    y = blk.norm1(x)
    qkvg = blk._project_qkvg(y)
    qn_d, qf_d = blk.n_near * 24, nf * 24
    q_c = qkvg[..., qn_d : qn_d + qf_d]
    k_c = qkvg[..., 96 + qn_d : 96 + qn_d + qf_d]

    pt, pb, pl, pr = _iet_pad_to_16(h, w)
    if pt or pb or pl or pr:
        packed = _mirror_pad_bhwc(torch.cat((q_c, k_c), dim=-1), pt, pb, pl, pr)
        q_c, k_c = packed.split((qf_d, qf_d), dim=-1)
    hp, wp = q_c.shape[1], q_c.shape[2]
    th, tw = hp // 16, wp // 16
    nt = th * tw

    q_t = q_c.view(bsz, th, 16, tw, 16, nf, 24).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 24)
    k_t = k_c.view(bsz, th, 16, tw, 16, nf, 24).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 24)
    dq, dk = _pool_tile_descriptors(q_t, k_t)

    if role == "seed":
        tile_ids = _route_seed_tiles(dq, dk, th, tw, exact_ties=blk.training)
        bn = bsz * nf
        flat_ids = tile_ids.reshape(bn, nt * 4)
        k_sel = torch.gather(
            k_t.reshape(bn, nt, 256 * 24), 1, flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24)
        ).reshape(bsz, nf, nt, 4, 256, 24)
        assert blk.far_pos is not None
        pq_loc, pk_loc, cy, sy, cx, sx = _fourier_local_and_axis(blk.far_pos, th, tw)
        pq_exp = pq_loc.to(q_t.dtype).view(1, nf, 1, 256, 8).expand(bsz, nf, nt, 256, 8)
        pk_rot = _rotate_pk_tiles(pk_loc, cy, sy, cx, sx, tile_ids, th, tw).to(k_sel.dtype)
        q_full = torch.cat((q_t, pq_exp), dim=-1).reshape(bn * nt, 256, 32)
        k_full = torch.cat((k_sel, pk_rot), dim=-1).reshape(bn * nt, 1024, 32)
        with torch.autocast(device_type=q_full.device.type, enabled=False):
            keys = k_full.float()
            keys = keys - keys.mean(dim=1, keepdim=True)
            masses = _compute_tile_masses(q_full.float(), keys.view(bn * nt, 4, 256, 32), blk.scale).reshape(
                bsz, nf, nt, 4
            )
        return (tile_ids, masses), tile_ids
    if role == "explore":
        assert seed_state is not None
        tile_ids = _route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw, exact_ties=blk.training)
        return seed_state, tile_ids
    raise ValueError(f"Unknown Flash-IET role: {role}")


def _run_iet_block_ckpt(
    blk: BifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    if role == "reuse":
        assert reuse_ids is not None
        return _run_selective_ckpt(partial(_run_iet_block_reuse_only, blk), x, reuse_ids), seed_state, reuse_ids
    out_seed_state, tile_ids = _route_iet_no_grad(blk, x, role, seed_state)
    out = _run_selective_ckpt(partial(_run_iet_block_reuse_only, blk), x, tile_ids)
    return out, out_seed_state, tile_ids


# ---------------------------------------------------------------------------
# 5. Residual Trunk Groups and Dual-Origin Crossing
# ---------------------------------------------------------------------------


class FlashRelayGroup(nn.Module):
    """Residual group combining dense bifocal blocks, Flash-IET chains, and 3x3 conv residuals."""

    def __init__(
        self,
        block_specs: Sequence[tuple[int, int, bool]],
        dim: int = 128,
        ffn_dim: int = 128,
        mid_conv: bool = False,
        iet_roles: Mapping[int, str] | None = None,
        qk_norm: bool = False,
        bounded_wn: bool = False,
        pos_bound: bool = False,
        rms_cond: bool = False,
        smooth_q_blocks: Mapping[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.iet_roles = {int(k): str(v) for k, v in (iet_roles or {}).items()}
        self.rms_cond = bool(rms_cond)
        sq_map = {int(k): int(v) for k, v in (smooth_q_blocks or {}).items()}
        blocks: list[BifocalBlock] = []
        for idx, (n_near, near_shift, far_shift) in enumerate(block_specs):
            far_window = 64 if idx in self.iet_roles else 32
            blocks.append(
                BifocalBlock(
                    dim=dim,
                    ffn_dim=ffn_dim,
                    n_near=n_near,
                    near_shift=near_shift,
                    far_shift=far_shift,
                    far_window=far_window,
                    qk_norm=qk_norm,
                    bounded_wn=bounded_wn,
                    pos_bound=pos_bound,
                    smooth_q_far_head=sq_map.get(idx),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.mid_idx = 3 if mid_conv else -1
        self.mid_conv: nn.Conv2d | None = nn.Conv2d(dim, dim, 3, padding=1) if mid_conv else None
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(
        self,
        x: Tensor,
        use_check: bool = False,
        *,
        fp32_blocks: frozenset[int] = frozenset(),
        fp32_conv: bool = False,
        lowp_dtype: torch.dtype | None = None,
    ) -> Tensor:
        seed_state: tuple[Tensor, Tensor] | None = None
        reuse_ids: Tensor | None = None
        for i, blk in enumerate(self.blocks):
            role = self.iet_roles.get(i, "std")
            if i in fp32_blocks:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    xf = x.float()
                    if role != "std" and isinstance(blk, BifocalBlock):
                        if use_check:
                            x, seed_state, cur_ids = _run_iet_block_ckpt(blk, xf, role, seed_state, reuse_ids)
                        else:
                            x, seed_state, cur_ids = _run_iet_block(blk, xf, role, seed_state, reuse_ids)
                        if role in ("seed", "explore"):
                            reuse_ids = cur_ids
                    else:
                        x = _run_selective_ckpt(blk, xf) if use_check else blk(xf)
            else:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                if role != "std" and isinstance(blk, BifocalBlock):
                    if use_check:
                        x, seed_state, cur_ids = _run_iet_block_ckpt(blk, x, role, seed_state, reuse_ids)
                    else:
                        x, seed_state, cur_ids = _run_iet_block(blk, x, role, seed_state, reuse_ids)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    x = _run_selective_ckpt(blk, x) if use_check else blk(x)
            if self.mid_conv is not None and i + 1 == self.mid_idx:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                xc = _rms_cond_nhwc(x, getattr(self, "_bridge_rms_a_mid", None)) if self.rms_cond else x
                x = x + self.mid_conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if fp32_conv:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x.float()
                xc = _rms_cond_nhwc(xf, getattr(self, "_bridge_rms_a_end", None)) if self.rms_cond else xf
                return xf + self.conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if lowp_dtype is not None and x.dtype != lowp_dtype:
            x = x.to(lowp_dtype)
        xc = _rms_cond_nhwc(x, getattr(self, "_bridge_rms_a_end", None)) if self.rms_cond else x
        return x + self.conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class PhaseCrossing(nn.Module):
    """Project (0,0) trunk features onto the (1,1) auxiliary grid and apply a 3x3 update."""

    def __init__(self, dim: int = 128, rms_cond: bool = False) -> None:
        super().__init__()
        self.rms_cond = bool(rms_cond)
        self.norm_x = LayerNorm32(dim)
        self.proj_x = nn.Linear(dim, dim)
        self.conv_s = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, s: Tensor, x_primary: Tensor) -> Tensor:
        j_nchw = self.proj_x(self.norm_x(x_primary)).permute(0, 3, 1, 2)
        j_lr = F.pixel_shuffle(j_nchw, 2)
        j_11 = _pack_origin11_nchw(j_lr).permute(0, 2, 3, 1)
        b_s = s + j_11
        g_s = F.gelu(b_s)
        if self.rms_cond:
            g_s = _rms_cond_nhwc(g_s, getattr(self, "_bridge_rms_a", None))
        return b_s + self.conv_s(g_s.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# 6. Regional Adaptive Token Dictionary (Flash-ATD)
# ---------------------------------------------------------------------------


class RegionalFlashATD(nn.Module):
    """Zero-sort 64-atom soft-clustering dictionary aggregated over 3x3 of 32x32 tiles."""

    def __init__(
        self,
        dim: int = 128,
        n_slots: int = 64,
        dict_gain: float = 1.0,
        tau_gain: float = 1.0,
        gate_gain: float = _SLOW_GAIN,
        tau_max: float = 8.0,
        gate_bound: float | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_slots = n_slots
        self.dict_gain = float(dict_gain)
        self.tau_gain = float(tau_gain)
        self.gate_gain = float(gate_gain)
        self.tau_max = float(tau_max)
        self.gate_bound: float | None = None if gate_bound is None else float(gate_bound)

        d_init = torch.randn(n_slots, dim)
        d_init = d_init / d_init.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("dict_key_init", d_init)
        self.dict_key_delta = nn.Parameter(torch.zeros(n_slots, dim))

        self.register_buffer("dict_val_init", torch.randn(n_slots, dim) * 0.02)
        self.dict_val_delta = nn.Parameter(torch.zeros(n_slots, dim))

        tau_init = 0.0 if self.tau_max <= 8.0 else math.log(4.0 / (self.tau_max - 4.0))
        self.tau_pool_raw = nn.Parameter(torch.full((1,), tau_init))
        self.tau_read_raw = nn.Parameter(torch.full((1,), tau_init))
        self.gate = nn.Parameter(torch.zeros(dim))

    def effective_params(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dk = self.dict_key_init.float() + self.dict_gain * self.dict_key_delta.float()
        dk_hat = dk / dk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dv = self.dict_val_init.float() + self.dict_gain * self.dict_val_delta.float()
        s_pool = self.tau_max * torch.sigmoid(self.tau_gain * self.tau_pool_raw.float())
        s_read = self.tau_max * torch.sigmoid(self.tau_gain * self.tau_read_raw.float())
        g_eff = self.gate.float() * self.gate_gain
        bridge_gb: Tensor | None = getattr(self, "_bridge_atd_gb", None)
        if bridge_gb is not None:
            gb_t = bridge_gb.to(device=g_eff.device, dtype=torch.float32)
            g_eff = gb_t * torch.tanh(g_eff / gb_t)
        elif self.gate_bound is not None:
            gb = float(self.gate_bound)
            g_eff = gb * torch.tanh(g_eff / gb)
        return dk_hat, dv, s_pool, s_read, g_eff

    @torch.no_grad()
    def fold_all_gains(self) -> None:
        if self.dict_gain != 1.0:
            self.dict_key_init.data.add_(self.dict_key_delta.data, alpha=self.dict_gain)
            self.dict_key_delta.data.zero_()
            self.dict_val_init.data.add_(self.dict_val_delta.data, alpha=self.dict_gain)
            self.dict_val_delta.data.zero_()
            self.dict_gain = 1.0
        if self.tau_gain != 1.0:
            self.tau_pool_raw.data.mul_(self.tau_gain)
            self.tau_read_raw.data.mul_(self.tau_gain)
            self.tau_gain = 1.0
        bridge_gb: Tensor | None = getattr(self, "_bridge_atd_gb", None)
        if self.gate_gain != 1.0 or self.gate_bound is not None or bridge_gb is not None:
            gf = self.gate.data.float() * self.gate_gain
            if bridge_gb is not None:
                gb_t = bridge_gb.to(device=gf.device, dtype=torch.float32)
                gf = gb_t * torch.tanh(gf / gb_t)
            elif self.gate_bound is not None:
                gb = float(self.gate_bound)
                gf = gb * torch.tanh(gf / gb)
            self.gate.data.copy_(gf.to(self.gate.dtype))
            self.gate_gain = 1.0
            self.gate_bound = None

    def forward(self, x: Tensor) -> Tensor:
        bsz, h, w, c = x.shape
        pb = (32 - (h % 32)) % 32
        pr = (32 - (w % 32)) % 32
        xp = _mirror_pad_bhwc(x, 0, pb, 0, pr) if (pb or pr) else x
        hp, wp = xp.shape[1], xp.shape[2]
        th, tw = hp // 32, wp // 32

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = xp.float()
            x_hat = xf / xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dk_hat, dv, s_pool, s_read, g_eff = self.effective_params()

            x_t = xf.view(bsz, th, 32, tw, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, th, tw, 1024, c)
            xh_t = x_hat.view(bsz, th, 32, tw, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, th, tw, 1024, c)

            cos_sim = torch.matmul(xh_t, dk_hat.t())
            w_pool = torch.exp(s_pool * (cos_sim - 1.0))
            num = torch.matmul(w_pool.transpose(-1, -2), x_t)
            den = w_pool.sum(dim=-2)

            num_2d = num.reshape(bsz, th, tw, self.n_slots * c).permute(0, 3, 1, 2)
            den_2d = den.permute(0, 3, 1, 2)
            num_reg = F.avg_pool2d(num_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
            den_reg = F.avg_pool2d(den_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
            num_reg = num_reg.permute(0, 2, 3, 1).reshape(bsz, th, tw, self.n_slots, c)
            den_reg = den_reg.permute(0, 2, 3, 1).unsqueeze(-1)
            atoms = num_reg / den_reg.clamp_min(1e-6) + dv.view(1, 1, 1, self.n_slots, c)

            w_read = torch.exp(s_read * (cos_sim - 1.0))
            w_read = w_read / w_read.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            y = x_t + torch.matmul(w_read, atoms) * g_eff.view(1, 1, 1, 1, c)
            y = y.view(bsz, th, tw, 32, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, hp, wp, c)
            if pb or pr:
                y = y[:, :h, :w, :]
        return y.to(x.dtype)


# ---------------------------------------------------------------------------
# 7. Haar Sub-Pixel Detail Head
# ---------------------------------------------------------------------------


class SideTappedPhaseHead(nn.Module):
    """Sub-pixel detail head combining dual-origin side taps and exit-tower features.

    Partitions the 48 hidden channels into three algebraically foldable branches:
      - 32 luma Haar AC channels with learned 3x3 depthwise gate
      - 8 binomial-smoothed zero-luma chroma DC channels with binomial-smoothed gate
      - 8 smooth-gated zero-luma chroma Haar AC channels with binomial-smoothed gate
    All three branches fold algebraically into one (48, 1, 3, 3) gate and one
    (12, 48, 3, 3) output conv at export. Also supports legacy unsplit checkpoints.
    """

    def __init__(
        self,
        dim: int = 128,
        tail_mid_ch: int = 32,
        stem_ch: int = 16,
        hid: int = 48,
        split_chroma: bool = False,
    ) -> None:
        super().__init__()
        self.hid = hid
        self.split_chroma = bool(split_chroma)
        self.side_tap = nn.Conv2d(dim, 64, 3, padding=1)
        self.in_conv = nn.Conv2d(tail_mid_ch + stem_ch + 16, 2 * hid, 3, padding=1)
        self.gate_norm = LayerNorm32(hid)
        if self.split_chroma:
            if hid != 48:
                raise ValueError(f"split_chroma SideTappedPhaseHead expects hid=48, got {hid}")
            self.gate_dw_luma = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.gate_smooth_scale = nn.Parameter(torch.ones(16))
            self.gate_smooth_bias = nn.Parameter(torch.zeros(16))
            self.out_y = nn.Conv2d(32, 3, 3, padding=1)
            self.out_cdc = nn.Conv2d(8, 2, 1, bias=True)
            self.out_cac = nn.Conv2d(8, 6, 3, padding=1)
            binom = torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
            ) * (1.0 / 16.0)
            haar_inv = torch.tensor(
                [[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]],
                dtype=torch.float32,
            ) * 0.5
            chroma_basis = torch.tensor(
                [[1.0, 0.0], [-0.299 / 0.587, -0.114 / 0.587], [0.0, 1.0]],
                dtype=torch.float32,
            )
            self._binom_k: Tensor
            self._haar_inv: Tensor
            self._chroma_basis: Tensor
            self.register_buffer("_binom_k", binom.view(1, 1, 3, 3), persistent=False)
            self.register_buffer("_haar_inv", haar_inv, persistent=False)
            self.register_buffer("_chroma_basis", chroma_basis, persistent=False)
        else:
            self.gate_dw = nn.Conv2d(hid, hid, 3, padding=1, groups=hid)
            self.out_conv = nn.Conv2d(hid, 9, 3, padding=1)

    def tap_origin0(self, x_bhwc: Tensor) -> Tensor:
        return F.pixel_shuffle(self.side_tap(x_bhwc.permute(0, 3, 1, 2)), 2)

    def tap_origin11_fill(self, s_bhwc: Tensor, p0_lr: Tensor) -> Tensor:
        return _unpack_origin11_fill(self.side_tap(s_bhwc.permute(0, 3, 1, 2)), p0_lr)

    def effective_gate_dw(self) -> tuple[Tensor, Tensor]:
        if not self.split_chroma:
            g = float(getattr(self.gate_dw, "dw_gain", 1.0))
            w = self.gate_dw.weight * g if g != 1.0 else self.gate_dw.weight
            assert self.gate_dw.bias is not None
            return w, self.gate_dw.bias
        g = float(getattr(self.gate_dw_luma, "dw_gain", 1.0))
        w_luma = self.gate_dw_luma.weight.float() * g if g != 1.0 else self.gate_dw_luma.weight.float()
        w_smooth = self.gate_smooth_scale.float().view(16, 1, 1, 1) * self._binom_k.to(
            device=self.gate_smooth_scale.device, dtype=torch.float32
        )
        assert self.gate_dw_luma.bias is not None
        w_dw = torch.cat((w_luma, w_smooth), dim=0)
        b_dw = torch.cat((self.gate_dw_luma.bias.float(), self.gate_smooth_bias.float()), dim=0)
        res_scale = getattr(self, "_bridge_res_scale", None)
        if res_scale is not None:
            rs = res_scale.to(device=w_dw.device, dtype=torch.float32)
            w_dw = w_dw + rs * self._bridge_dw_w.to(device=w_dw.device, dtype=torch.float32)
            b_dw = b_dw + rs * self._bridge_dw_b.to(device=b_dw.device, dtype=torch.float32)
        return w_dw, b_dw

    def effective_haar_out(self) -> tuple[Tensor, Tensor]:
        if not self.split_chroma:
            w9 = self.out_conv.weight.float().view(3, 3, self.hid, 3, 3)
            assert self.out_conv.bias is not None
            b9 = self.out_conv.bias.float().view(3, 3)
            wH, wV, wD = w9[:, 0], w9[:, 1], w9[:, 2]
            bH, bV, bD = b9[:, 0], b9[:, 1], b9[:, 2]
            w12 = 0.5 * torch.stack(
                (wH + wV + wD, -wH + wV - wD, wH - wV - wD, -wH - wV + wD), dim=1
            ).reshape(12, self.hid, 3, 3)
            b12 = 0.5 * torch.stack(
                (bH + bV + bD, -bH + bV - bD, bH - bV - bD, -bH - bV + bD), dim=1
            ).reshape(12)
            return w12, b12
        dev = self.out_y.weight.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_inv = self._haar_inv.to(device=dev, dtype=torch.float32)
            b_mat = self._chroma_basis.to(device=dev, dtype=torch.float32)
            k_bin = self._binom_k.to(device=dev, dtype=torch.float32)

            wy = self.out_y.weight.float()
            assert self.out_y.bias is not None
            by = self.out_y.bias.float()
            w_y_rgb = torch.einsum("pb,bikj->pikj", h_inv, wy).unsqueeze(0).expand(3, 4, 32, 3, 3)
            b_y_rgb = (h_inv @ by).unsqueeze(0).expand(3, 4)

            wdc = self.out_cdc.weight.float() * k_bin
            assert self.out_cdc.bias is not None
            bdc = self.out_cdc.bias.float()
            w_cdc_rgb = torch.einsum("cj,jikx->cikx", b_mat, wdc).unsqueeze(1).expand(3, 4, 8, 3, 3)
            b_cdc_rgb = (b_mat @ bdc).unsqueeze(1).expand(3, 4)

            wac = self.out_cac.weight.float().view(2, 3, 8, 3, 3)
            assert self.out_cac.bias is not None
            bac = self.out_cac.bias.float().view(2, 3)
            w_cac_rgb = torch.einsum("cj,pb,jbikx->cpikx", b_mat, h_inv, wac)
            b_cac_rgb = torch.einsum("cj,pb,jb->cp", b_mat, h_inv, bac)

            w12 = torch.cat((w_y_rgb, w_cdc_rgb, w_cac_rgb), dim=2).reshape(12, 48, 3, 3)
            b12 = (b_y_rgb + b_cdc_rgb + b_cac_rgb).reshape(12)
            res_scale = getattr(self, "_bridge_res_scale", None)
            if res_scale is not None:
                rs = res_scale.to(device=w12.device, dtype=torch.float32)
                w12 = w12 + rs * self._bridge_out_w.to(device=w12.device, dtype=torch.float32)
                b12 = b12 + rs * self._bridge_out_b.to(device=b12.device, dtype=torch.float32)
        return w12, b12

    def forward(self, t_act: Tensor, f_stem: Tensor, p_lr: Tensor) -> Tensor:
        ab = self.in_conv(torch.cat((t_act, f_stem, p_lr), dim=1))
        a, b = ab.split((self.hid, self.hid), dim=1)
        b_ln = self.gate_norm(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if not self.split_chroma:
            v = F.gelu(a) * torch.sigmoid(self.gate_dw(b_ln))
            d = self.out_conv(v)
            bsz, _, h, w = d.shape
            d = d.view(bsz, 3, 3, h, w)
            dh, dv, dd = d[:, :, 0], d[:, :, 1], d[:, :, 2]
            p00 = 0.5 * (dh + dv + dd)
            p01 = 0.5 * (-dh + dv - dd)
            p10 = 0.5 * (dh - dv - dd)
            p11 = 0.5 * (-dh - dv + dd)
            return torch.stack((p00, p01, p10, p11), dim=2).reshape(bsz, 12, h, w)
        w_dw, b_dw = self.effective_gate_dw()
        v = F.gelu(a) * torch.sigmoid(
            F.conv2d(b_ln, w_dw.to(b_ln.dtype), b_dw.to(b_ln.dtype), padding=1, groups=self.hid)
        )
        w12, b12 = self.effective_haar_out()
        return F.conv2d(v, w12.to(v.dtype), b12.to(v.dtype), padding=1)


# ---------------------------------------------------------------------------
# 8. Inference-Folded SlowGain Conditioning
# ---------------------------------------------------------------------------


class GainDWConv2d(nn.Conv2d):
    dw_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(input, self.weight * self.dw_gain, self.bias, self.stride, self.padding, self.dilation, self.groups)


class GainConv2d(nn.Conv2d):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(input, self.weight * self.w_gain, self.bias, self.stride, self.padding, self.dilation, self.groups)


class GainLinear(nn.Linear):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight * self.w_gain, self.bias)


class GainLayerNorm32(LayerNorm32):
    w_gain: float = _SLOW_GAIN

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(
                x.float(),
                self.normalized_shape,
                (self.weight.float() * self.w_gain) if self.weight is not None else None,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )
        return y.to(x.dtype)


class BoundedLayerNorm32(LayerNorm32):
    """Smoothly bounded LayerNorm scale (folded into plain LayerNorm32 on export)."""

    w_span: float = _LEGACY_GAIN_SPAN
    pos_bound: bool = False

    def effective_weight(self) -> Tensor | None:
        if self.weight is None:
            return None
        wf = self.weight.float()
        if bool(getattr(self, "pos_bound", False)):
            return _pos_bound_gain(wf)
        span = float(self.w_span)
        return 1.0 + span * torch.tanh((wf - 1.0) / span)

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w_eff = self.effective_weight()
            y = F.layer_norm(
                x.float(),
                self.normalized_shape,
                w_eff,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )
        return y.to(x.dtype)


class SpectralConv2d(nn.Conv2d):
    """Training-only Schatten-8 spectral-bounded Conv2d (folded losslessly into nn.Conv2d on export)."""

    spectral_rho: float = _RESIDUAL_SPECTRAL_CAP

    def effective_weight(self) -> Tensor:
        rho: float | Tensor = getattr(self, "_bridge_rho", None)
        if rho is None:
            rho = float(self.spectral_rho)
        return _spectral_bound_weight(self.weight, rho)

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input, self.effective_weight(), self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class SpectralLinear(nn.Linear):
    """Training-only Schatten-8 spectral-bounded Linear (folded losslessly into nn.Linear on export)."""

    spectral_rho: float = _CHART_SPECTRAL_CAP

    def effective_weight(self) -> Tensor:
        rho: float | Tensor = getattr(self, "_bridge_rho", None)
        if rho is None:
            rho = float(self.spectral_rho)
        return _spectral_bound_linear_weight(self.weight, rho)

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.effective_weight(), self.bias)


class GainBifocalBlock(BifocalBlock):
    wn_scale: float = _SLOW_GAIN


class GainFarFourierPos2D(StationaryFourierPos2D):
    amp_gain: float = _SLOW_GAIN

    def _eval(self, q_coords: Tensor, k_coords: Tensor) -> tuple[Tensor, Tensor]:
        device = self.frequency.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            freq = self.frequency.float()
            a = (_AMP_BOUND * torch.tanh((self.amplitude_cos.float() * self.amp_gain) / _AMP_BOUND))[:, None, :]
            b = (_AMP_BOUND * torch.tanh((self.amplitude_sin.float() * self.amp_gain) / _AMP_BOUND))[:, None, :]
            qc = q_coords.to(device=device, dtype=torch.float32)
            pq_ph = torch.einsum("nd,hcd->hnc", qc, freq)
            cq, sq = pq_ph.cos(), pq_ph.sin()
            sc = math.sqrt(self.content)
            pq = torch.cat((a * cq + b * sq, a * sq - b * cq), dim=-1) * sc

            kc = k_coords.to(device=device, dtype=torch.float32)
            pk_ph = torch.einsum("nd,hcd->hnc", kc, freq)
            pk = torch.cat((pk_ph.cos(), pk_ph.sin()), dim=-1)
        return pq, pk


def _strip_conditioning_classes(model: nn.Module) -> None:
    """Restore all dynamic wrapper subclasses to plain base modules without mutating weights."""
    for mod in model.modules():
        if isinstance(mod, (GainDWConv2d, GainConv2d, SpectralConv2d)):
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("dw_gain", None)
            mod.__dict__.pop("w_gain", None)
            mod.__dict__.pop("spectral_rho", None)
        elif isinstance(mod, (GainLinear, SpectralLinear)):
            mod.__class__ = nn.Linear
            mod.__dict__.pop("w_gain", None)
            mod.__dict__.pop("spectral_rho", None)
        elif isinstance(mod, (GainLayerNorm32, BoundedLayerNorm32)):
            mod.__class__ = LayerNorm32
            mod.__dict__.pop("w_gain", None)
            mod.__dict__.pop("w_span", None)
            mod.__dict__.pop("pos_bound", None)
        elif isinstance(mod, GainBifocalBlock):
            mod.__class__ = BifocalBlock
            mod.__dict__.pop("wn_scale", None)
        elif isinstance(mod, GainFarFourierPos2D):
            mod.__class__ = StationaryFourierPos2D
            mod.__dict__.pop("amp_gain", None)


def _apply_slow_gains(model: nn.Module, gain: float = _SLOW_GAIN, *, scale_weights: bool = True) -> dict[str, int]:
    """Reparameterize the five low-fan-in structural weight classes by power-of-two `gain`."""
    counts = {"dw3x3": 0, "wn_gain": 0, "ln_weight": 0, "far_pos_amp": 0, "boundary": 0}
    for mod in model.modules():
        if (
            isinstance(mod, nn.Conv2d)
            and not isinstance(mod, GainDWConv2d)
            and mod.kernel_size == (3, 3)
            and mod.groups == mod.in_channels
            and mod.in_channels > 1
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainDWConv2d
            mod.dw_gain = float(gain)
            counts["dw3x3"] += 1
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(mod, BifocalBlock) and not isinstance(mod, GainBifocalBlock):
            if mod.wn_gain is not None:
                if scale_weights:
                    with torch.no_grad():
                        mod.wn_gain.data.div_(gain)
                mod.__class__ = GainBifocalBlock
                mod.wn_scale = float(gain)
                counts["wn_gain"] += 1
            if mod.far_pos is not None and not isinstance(mod.far_pos, GainFarFourierPos2D):
                if scale_weights:
                    with torch.no_grad():
                        mod.far_pos.amplitude_cos.data.div_(gain)
                        mod.far_pos.amplitude_sin.data.div_(gain)
                mod.far_pos.__class__ = GainFarFourierPos2D
                mod.far_pos.amp_gain = float(gain)
                counts["far_pos_amp"] += 1
        elif isinstance(mod, LayerNorm32) and not isinstance(mod, GainLayerNorm32) and mod.weight is not None:
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainLayerNorm32
            mod.w_gain = float(gain)
            counts["ln_weight"] += 1
        elif leaf in ("stem_full", "tail_mix") and isinstance(mod, nn.Conv2d) and not isinstance(mod, GainConv2d):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainConv2d
            mod.w_gain = float(gain)
            counts["boundary"] += 1
        elif leaf == "chart_e" and isinstance(mod, nn.Linear) and not isinstance(mod, GainLinear):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainLinear
            mod.w_gain = float(gain)
            counts["boundary"] += 1
    return counts


def _apply_bounded_conditioning(
    model: nn.Module, gain: float = _SLOW_GAIN, *, pos_bound: bool = False, scale_weights: bool = True
) -> dict[str, int]:
    """Apply bounded conditioning: safe SlowGain classes + bounded LN + Schatten-8 spectral caps."""
    counts = {
        "dw3x3": 0,
        "far_pos_amp": 0,
        "boundary": 0,
        "bounded_ln": 0,
        "spectral_conv": 0,
        "spectral_linear": 0,
    }
    for mod in model.modules():
        if (
            isinstance(mod, nn.Conv2d)
            and not isinstance(mod, (GainDWConv2d, SpectralConv2d))
            and mod.kernel_size == (3, 3)
            and mod.groups == mod.in_channels
            and mod.in_channels > 1
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainDWConv2d
            mod.dw_gain = float(gain)
            counts["dw3x3"] += 1
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(mod, BifocalBlock):
            if mod.far_pos is not None and not isinstance(mod.far_pos, GainFarFourierPos2D):
                if scale_weights:
                    with torch.no_grad():
                        mod.far_pos.amplitude_cos.data.div_(gain)
                        mod.far_pos.amplitude_sin.data.div_(gain)
                mod.far_pos.__class__ = GainFarFourierPos2D
                mod.far_pos.amp_gain = float(gain)
                counts["far_pos_amp"] += 1
        elif isinstance(mod, LayerNorm32) and not isinstance(mod, (GainLayerNorm32, BoundedLayerNorm32)) and mod.weight is not None:
            mod.__class__ = BoundedLayerNorm32
            mod.w_span = float(_LEGACY_GAIN_SPAN)
            mod.pos_bound = bool(pos_bound)
            counts["bounded_ln"] += 1
        elif leaf == "stem_full" and isinstance(mod, nn.Conv2d) and not isinstance(mod, GainConv2d):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainConv2d
            mod.w_gain = float(gain)
            counts["boundary"] += 1
        elif leaf == "chart_e" and isinstance(mod, nn.Linear) and not isinstance(mod, (GainLinear, SpectralLinear)):
            if pos_bound:
                mod.__class__ = SpectralLinear
                mod.spectral_rho = float(_CHART_SPECTRAL_CAP)
                counts["spectral_linear"] += 1
            else:
                if scale_weights:
                    with torch.no_grad():
                        mod.weight.data.div_(gain)
                mod.__class__ = GainLinear
                mod.w_gain = float(gain)
                counts["boundary"] += 1
        elif (
            isinstance(mod, nn.Conv2d)
            and not isinstance(mod, (GainDWConv2d, GainConv2d, SpectralConv2d))
            and leaf in ("mid_conv", "conv", "conv_s", "mid_conv_g5", "conv_g5", "conv_after", "tail_unpack", "tail_mix")
        ):
            rho = _TAIL_SPECTRAL_CAP if leaf in ("conv_after", "tail_unpack", "tail_mix") else _RESIDUAL_SPECTRAL_CAP
            mod.__class__ = SpectralConv2d
            mod.spectral_rho = float(rho)
            counts["spectral_conv"] += 1
    return counts


def _fold_slow_gain_wrappers(model: nn.Module) -> None:
    """Fold SlowGain, bounded LayerNorm, and spectral Conv2d/Linear wrapper classes into plain modules."""
    for mod in model.modules():
        if isinstance(mod, GainDWConv2d):
            g = float(getattr(mod, "dw_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.weight.data.mul_(g)
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("dw_gain", None)
        elif isinstance(mod, SpectralConv2d):
            with torch.no_grad():
                mod.weight.data.copy_(mod.effective_weight())
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("spectral_rho", None)
        elif isinstance(mod, SpectralLinear):
            with torch.no_grad():
                mod.weight.data.copy_(mod.effective_weight())
            mod.__class__ = nn.Linear
            mod.__dict__.pop("spectral_rho", None)
        elif isinstance(mod, GainBifocalBlock):
            g = float(getattr(mod, "wn_scale", _SLOW_GAIN))
            if mod.wn_gain is not None:
                with torch.no_grad():
                    mod.wn_gain.data.mul_(g)
            mod.__class__ = BifocalBlock
            mod.__dict__.pop("wn_scale", None)
        elif isinstance(mod, GainFarFourierPos2D):
            g = float(getattr(mod, "amp_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.amplitude_cos.data.mul_(g)
                mod.amplitude_sin.data.mul_(g)
            mod.__class__ = StationaryFourierPos2D
            mod.__dict__.pop("amp_gain", None)
        elif isinstance(mod, GainLayerNorm32):
            g = float(getattr(mod, "w_gain", _SLOW_GAIN))
            if mod.weight is not None:
                with torch.no_grad():
                    mod.weight.data.mul_(g)
            mod.__class__ = LayerNorm32
            mod.__dict__.pop("w_gain", None)
        elif isinstance(mod, BoundedLayerNorm32):
            if mod.weight is not None:
                with torch.no_grad():
                    w_eff = mod.effective_weight()
                    assert w_eff is not None
                    mod.weight.data.copy_(w_eff.to(mod.weight.dtype))
            mod.__class__ = LayerNorm32
            mod.__dict__.pop("w_span", None)
            mod.__dict__.pop("pos_bound", None)
        elif isinstance(mod, GainConv2d):
            g = float(getattr(mod, "w_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.weight.data.mul_(g)
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("w_gain", None)
        elif isinstance(mod, GainLinear):
            g = float(getattr(mod, "w_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.weight.data.mul_(g)
            mod.__class__ = nn.Linear
            mod.__dict__.pop("w_gain", None)


def fold_slow_gains(model: nn.Module) -> None:
    """Fold SlowGain, bounded LayerNorm, spectral caps, and model metadata atomically."""
    if isinstance(model, FlashRelay):
        model.fold_for_export()
        return
    _fold_slow_gain_wrappers(model)


# ---------------------------------------------------------------------------
# 9. FlashRelay Top-Level Architecture
# ---------------------------------------------------------------------------

_COMPAT_PREFIXES = ("inner.r10.base.core.", "inner.r10.base.", "inner.r10.", "inner.")
_G4_SHIFT_RE = re.compile(r"^groups\.4\.blocks\.([4-7])\.(.+)$")
_G5_C0_RE = re.compile(r"^g5_cell_0\.blocks\.([0-3])\.(.+)$")
_G5_C1_RE = re.compile(r"^g5_cell_1\.blocks\.([0-3])\.(.+)$")
_G5_EXT_RE = re.compile(r"^g5_ext\.([0-3])\.(.+)$")


def normalize_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize wrapper prefixes and legacy checkpoint keys into flat FlashRelay keys."""
    stripped: list[tuple[str, Any]] = []
    for raw_key, val in state_dict.items():
        if not isinstance(raw_key, str):
            raise ValueError(f"State dict key must be a string, got {type(raw_key).__name__}.")
        key = raw_key
        while True:
            changed = False
            for wrap in ("_orig_mod.", "module."):
                if key.startswith(wrap):
                    key = key[len(wrap) :]
                    changed = True
            if not changed:
                break
        for pref in _COMPAT_PREFIXES:
            if key.startswith(pref):
                key = key[len(pref) :]
                break
        stripped.append((key, val))

    # Legacy 7-block G4 layout had an excised block 3 and blocks numbered 0..2, 4..7.
    # Never renumber native 7-block checkpoints that already use contiguous 0..6 indices.
    keys_set = {k for k, _ in stripped}
    legacy_g4 = (
        any(k.startswith("groups.4.blocks.7.") for k in keys_set)
        and not any(k.startswith("groups.4.blocks.3.") for k in keys_set)
    )

    out: dict[str, Any] = {}
    for key, val in stripped:
        if legacy_g4 and (m := _G4_SHIFT_RE.match(key)) is not None:
            key = f"groups.4.blocks.{int(m.group(1)) - 1}.{m.group(2)}"
        elif (m := _G5_C0_RE.match(key)) is not None:
            key = f"g5_blocks.{m.group(1)}.{m.group(2)}"
        elif (m := _G5_C1_RE.match(key)) is not None:
            key = f"g5_blocks.{int(m.group(1)) + 4}.{m.group(2)}"
        elif (m := _G5_EXT_RE.match(key)) is not None:
            key = f"g5_blocks.{int(m.group(1)) + 8}.{m.group(2)}"
        elif key.startswith("g5_blk13."):
            key = "g5_blocks.12." + key[len("g5_blk13.") :]
        if key in out:
            raise ValueError(f"Duplicate parameter key after normalization: {key!r}.")
        out[key] = val
    return out


def _init_linear_and_ln(mod: nn.Module) -> None:
    for m in mod.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


_EXPECTED_WN_KEYS: frozenset[str] = frozenset(
    [
        *(f"groups.{gi}.blocks.{bi}.wn_gain" for gi, specs in enumerate(_TRUNK_SPECS) for bi in range(len(specs))),
        *(f"g5_blocks.{idx}.wn_gain" for idx in range(len(_G5_SPEC))),
        "priv_block.wn_gain",
        "priv_block_2.wn_gain",
    ]
)
_CORE_CHECKPOINT_KEYS: tuple[str, ...] = (
    "stem_full.weight",
    "stem_pack.weight",
    "atd_g4.gate",
    "g5_blocks.12.proj.weight",
    "tail_last.weight",
)
_LEGACY_FOLD_STATE_MAP: dict[str, tuple[bool, bool]] = {
    "raw": (False, False),
    "slow_gains": (True, False),
    "slow-gains": (True, False),
    "weight_norms": (False, True),
    "weight-norms": (False, True),
    "fully_folded": (True, True),
    "folded": (True, True),
}


def _is_full_checkpoint(state_dict: Mapping[str, Any]) -> bool:
    return all(k in state_dict for k in _CORE_CHECKPOINT_KEYS)


def _validate_wn_keys(state_dict: Mapping[str, Any]) -> bool:
    """Validate that all 48 `.wn_gain` keys are uniformly absent (`True`) or uniformly present (`False`)."""
    present = {k for k in state_dict if isinstance(k, str) and k.endswith(".wn_gain")}
    if not present:
        return True
    if present != _EXPECTED_WN_KEYS:
        missing = len(_EXPECTED_WN_KEYS - present)
        extra = len(present - _EXPECTED_WN_KEYS)
        raise ValueError(
            f"Inconsistent FlashRelay weight-norm keys: expected 0 or {len(_EXPECTED_WN_KEYS)} "
            f".wn_gain entries, found {len(present)} (missing={missing}, unexpected={extra})."
        )
    return False


def _parse_schema_marker(raw: Any) -> tuple[int, bool, bool]:
    """Strictly parse a persistent `_flashrelay_schema` marker `[arch_version, sg_folded, wn_folded]`."""
    if (
        not torch.is_tensor(raw)
        or raw.ndim != 1
        or raw.numel() != 3
        or raw.is_floating_point()
        or raw.is_complex()
        or raw.dtype == torch.bool
    ):
        raise ValueError("Corrupted _flashrelay_schema marker in checkpoint (expected 1D int tensor of length 3).")
    vals = [int(x) for x in raw.detach().cpu().tolist()]
    ver, sg_i, wn_i = vals[0], vals[1], vals[2]
    if ver not in (1, 2, 3):
        raise ValueError(f"Unsupported FlashRelay checkpoint arch_version={ver}.")
    if sg_i not in (0, 1) or wn_i not in (0, 1):
        raise ValueError(f"Corrupted _flashrelay_schema flags in checkpoint: {vals}.")
    return ver, bool(sg_i), bool(wn_i)


def _infer_legacy_v1_slow_gains_folded(state_dict: Mapping[str, Any], wn_folded: bool) -> bool:
    """Multi-family SlowGain x4 classifier for unmarked legacy v1 checkpoints.

    Combines up to five independent SlowGain-4x structural weight families whose raw
    and folded distributions are cleanly separated by 4x from step-0 init through 850K+:
      1. `norm1.weight` / `norm2.weight` median (raw ~0.12-0.25 vs folded ~0.50-1.00; split 0.40)
      2. `norm_g.weight` median                 (raw ~0.25-0.32 vs folded ~1.00-1.28; split 0.56)
      3. FFN `dw.weight` RMS                    (raw ~0.048-0.132 vs folded ~0.192-0.528; split 0.16)
      4. `stem_full.weight` RMS                 (raw ~0.028-0.060 vs folded ~0.111-0.241; split 0.085)
      5. `wn_gain` median (when present)        (raw ~0.25-0.34 vs folded ~1.00-1.36; split 0.58)
    """
    ln_vals = [
        v.detach().float().abs().median().item()
        for k, v in state_dict.items()
        if isinstance(k, str)
        and (k.endswith(".norm1.weight") or k.endswith(".norm2.weight"))
        and torch.is_tensor(v)
        and v.is_floating_point()
    ]
    if not ln_vals:
        raise ValueError("State dict is missing FlashRelay LayerNorm weights.")

    votes = 0
    total = 0

    def _vote(val: float, thresh: float) -> None:
        nonlocal votes, total
        total += 1
        if val >= thresh:
            votes += 1

    _vote(float(torch.tensor(ln_vals).median().item()), 0.40)

    ng_vals = [
        v.detach().float().abs().median().item()
        for k, v in state_dict.items()
        if isinstance(k, str) and k.endswith(".norm_g.weight") and torch.is_tensor(v) and v.is_floating_point()
    ]
    if ng_vals:
        _vote(float(torch.tensor(ng_vals).median().item()), 0.56)

    dw_vals = [
        v.detach().float().square().mean().sqrt().item()
        for k, v in state_dict.items()
        if isinstance(k, str) and k.endswith(".dw.weight") and torch.is_tensor(v) and v.is_floating_point()
    ]
    if dw_vals:
        _vote(float(torch.tensor(dw_vals).median().item()), 0.16)

    stem_w = state_dict.get("stem_full.weight")
    if torch.is_tensor(stem_w) and stem_w.is_floating_point():
        _vote(float(stem_w.detach().float().square().mean().sqrt().item()), 0.085)

    if not wn_folded:
        wn_vals = [
            v.detach().float().abs().median().item()
            for k, v in state_dict.items()
            if isinstance(k, str) and k.endswith(".wn_gain") and torch.is_tensor(v) and v.is_floating_point()
        ]
        if wn_vals:
            _vote(float(torch.tensor(wn_vals).median().item()), 0.58)

    return votes * 2 > total


def resolve_checkpoint_schema(
    state_dict: Mapping[str, Any],
    *,
    legacy_fold_state: str | None = None,
    dest_slow_gains_folded: bool | None = None,
    dest_wn_folded: bool | None = None,
) -> tuple[int, bool, bool]:
    """Resolve `(arch_version, slow_gains_folded, wn_folded)` with authoritative precedence.

    Precedence:
      1. Persistent `_flashrelay_schema` marker (validated strictly against keys and explicit declaration).
      2. Explicit `legacy_fold_state` (`'raw'`, `'slow_gains'`, `'weight_norms'`, `'fully_folded'`).
      3. Explicit caller-prepared destination fold state (`dest_slow_gains_folded`, `dest_wn_folded`).
      4. Multi-family legacy v1 inference (compatibility fallback for unmarked legacy checkpoints).
    """
    explicit_pair: tuple[bool, bool] | None = None
    if legacy_fold_state is not None and legacy_fold_state != "auto":
        key_s = str(legacy_fold_state).strip().lower()
        if key_s not in _LEGACY_FOLD_STATE_MAP:
            valid_opts = ", ".join(sorted({"auto", "raw", "slow_gains", "weight_norms", "fully_folded"}))
            raise ValueError(f"Unknown legacy_fold_state={legacy_fold_state!r}; expected one of: {valid_opts}.")
        explicit_pair = _LEGACY_FOLD_STATE_MAP[key_s]

    if "_flashrelay_schema" in state_dict:
        ver, sg_f, wn_f = _parse_schema_marker(state_dict["_flashrelay_schema"])
        actual_wn_f = _validate_wn_keys(state_dict)
        if wn_f != actual_wn_f:
            raise ValueError(
                f"Inconsistent FlashRelay checkpoint schema: wn_folded={wn_f} but wn_gain keys absent={actual_wn_f}."
            )
        if explicit_pair is not None and explicit_pair != (sg_f, wn_f):
            raise ValueError(
                f"Explicit legacy_fold_state={legacy_fold_state!r} {(explicit_pair)} contradicts "
                f"checkpoint _flashrelay_schema {[ver, int(sg_f), int(wn_f)]}."
            )
        return ver, sg_f, wn_f

    if "tail_origin_bias" in state_dict or "phase_head.out_y.weight" in state_dict:
        raise ValueError("Corrupted FlashRelay checkpoint: missing _flashrelay_schema marker.")

    wn_folded = _validate_wn_keys(state_dict)
    if explicit_pair is not None:
        exp_sg, exp_wn = explicit_pair
        if exp_wn != wn_folded:
            raise ValueError(
                f"Explicit legacy_fold_state={legacy_fold_state!r} expects wn_folded={exp_wn}, "
                f"but checkpoint has wn_gain keys absent={wn_folded}."
            )
        return 1, exp_sg, wn_folded

    if dest_slow_gains_folded is not None and dest_wn_folded is not None:
        if dest_wn_folded != wn_folded:
            raise ValueError(
                f"Prepared destination expects wn_folded={dest_wn_folded}, "
                f"but checkpoint has wn_gain keys absent={wn_folded}."
            )
        return 1, bool(dest_slow_gains_folded), wn_folded

    sg_folded = _infer_legacy_v1_slow_gains_folded(state_dict, wn_folded)
    return 1, sg_folded, wn_folded


def detect_checkpoint_schema(state_dict: Mapping[str, Any]) -> tuple[int, bool, bool]:
    """Return `(arch_version, slow_gains_folded, wn_folded)` for a normalized FlashRelay state dict."""
    return resolve_checkpoint_schema(state_dict)


class FlashRelay(nn.Module):
    """FlashRelay x2 super-resolution Transformer (C=128, 48 blocks, 8.763M folded params)."""

    def __init__(
        self,
        scale: int = 2,
        use_check: bool = False,
        arch_version: int | None = None,
        legacy_bridge: bool = False,
        legacy_bridge_iters: int = 0,
    ) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError(f"FlashRelay currently supports scale=2, got {scale}.")
        self._arch_version_locked = arch_version is not None
        ver = 3 if arch_version is None else int(arch_version)
        if ver not in (1, 2, 3):
            raise ValueError(f"Unsupported FlashRelay schema revision {ver}.")
        self.scale = scale
        self.dim = 128
        self.unit = 4
        self.arch_version = ver
        self.use_check = bool(use_check)
        self.legacy_bridge = bool(legacy_bridge)
        self.legacy_bridge_iters = int(legacy_bridge_iters)
        self._bridge_settled_at_one = False
        self._slow_gains_folded = False
        self._wn_folded = False
        self._fold_state_explicit = False
        self._historical_v2_wn = False
        self._pending_load_opts: tuple[str | None, bool, bool, bool | None] | None = None
        if self.legacy_bridge and self.arch_version < 3:
            raise ValueError("legacy_bridge requires the current FlashRelay architecture.")
        self.g5_roles = dict(_G5_IET_ROLES)
        self.compile_cache_key_tag = (
            f"flashrelay-s{self.arch_version}-bridge"
            if self.legacy_bridge
            else f"flashrelay-s{self.arch_version}-coherent-fp32bridge"
        )
        self._cuda_accel_ready = bool(_CUDA_ACCEL is not None and _CUDA_ACCEL.is_available())
        if self.use_check and _CUDA_ACCEL is not None:
            _CUDA_ACCEL.enable_checkpoint_compile()

        is_conditioned = self.arch_version >= 2
        is_current = self.arch_version >= 3
        self.tail_linear_blend = float(_TAIL_LINEAR_BLEND) if is_current else 0.0
        self._flashrelay_schema: Tensor
        self.register_buffer(
            "_flashrelay_schema", torch.tensor([self.arch_version, 0, 0], dtype=torch.int32), persistent=True
        )

        self.mean: Tensor
        self.register_buffer("mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False)

        # Dual-origin stem
        self.stem_full = nn.Conv2d(3, 16, 3, padding=1)
        self.stem_pack = nn.Conv2d((3 + 16) * 4, 128, 3, padding=1)

        # 33-block trunk (G0-G4)
        self.groups = nn.ModuleList(
            [
                FlashRelayGroup(
                    specs,
                    dim=128,
                    ffn_dim=128,
                    mid_conv=(gi in _TRUNK_MID_CONV),
                    iet_roles=_TRUNK_IET_ROLES.get(gi),
                    qk_norm=is_conditioned,
                    bounded_wn=is_conditioned,
                    pos_bound=is_current,
                    rms_cond=is_conditioned,
                    smooth_q_blocks=(
                        {bi: fh for (g_i, bi), fh in _SMOOTH_Q_SPECS.items() if g_i == gi} if is_current else None
                    ),
                )
                for gi, specs in enumerate(_TRUNK_SPECS)
            ]
        )

        # Origin-(1,1) delay stream and regional Flash-ATD at G4
        self.cross_g0 = PhaseCrossing(128, rms_cond=is_conditioned)
        self.cross_g2 = PhaseCrossing(128, rms_cond=is_conditioned)
        self.side_norm_g4 = LayerNorm32(128)
        self.side_ffn_g4 = SpatialGatedFFN(128, 128)
        self.cross_g4 = PhaseCrossing(128, rms_cond=is_conditioned)
        self.rev_proj_g2 = nn.Linear(128, 128)
        self.rev_proj_g4 = nn.Linear(128, 128)
        self.atd_g4 = RegionalFlashATD(
            128,
            n_slots=64,
            dict_gain=1.0,
            tau_gain=1.0,
            gate_gain=1.0 if is_current else _SLOW_GAIN,
            tau_max=_ATD_TAU_MAX if is_current else 8.0,
            gate_bound=_ATD_GATE_BOUND if is_current else None,
        )

        # 13-block synthesis stage (G5) with LR feature-chart bridge and 3-tap readout
        self.mid_conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.chart_d = nn.Linear(128, 128, bias=False)
        self.chart_e = nn.Linear(16, 32, bias=False)
        self.g5_blocks = nn.ModuleList(
            [
                BifocalBlock(
                    dim=128,
                    ffn_dim=128,
                    n_near=n_near,
                    near_shift=near_shift,
                    far_shift=far_shift,
                    far_window=64 if idx in _G5_IET_ROLES else 32,
                    qk_norm=is_conditioned,
                    bounded_wn=is_conditioned,
                    pos_bound=is_current,
                )
                for idx, (n_near, near_shift, far_shift) in enumerate(_G5_SPEC)
            ]
        )
        self.synth_0 = nn.Linear(128, 128, bias=False)
        self.synth_1 = nn.Linear(128, 128, bias=False)
        self.g5_proj13 = nn.Linear(128, 128, bias=False)
        self.cell2_theta = nn.Parameter(torch.zeros(1))
        self.conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.cross_g5 = PhaseCrossing(128, rms_cond=is_conditioned)

        # Dual-origin tail, 2-block exit refinement tower, and Haar detail head
        self.conv_after = nn.Conv2d(128, 128, 3, padding=1)
        self.tail_unpack = nn.Conv2d(128, 128, 3, padding=1)
        self.side_unpack = nn.Linear(128, 128)
        self.tail_mix = nn.Conv2d(32 + 16, 32, 3, padding=1)
        if is_current:
            self.tail_origin_bias: nn.Parameter | None = nn.Parameter(torch.zeros(2, 32))
        else:
            self.register_parameter("tail_origin_bias", None)
        self.tail_last = nn.Conv2d(32, 12, 3, padding=1)
        self.phase_head = SideTappedPhaseHead(dim=128, tail_mid_ch=32, stem_ch=16, hid=48, split_chroma=is_current)

        self.priv_block = BifocalBlock(
            dim=128, ffn_dim=128, n_near=2, near_shift=0, far_shift=False,
            qk_norm=is_conditioned, bounded_wn=is_conditioned, pos_bound=is_current,
        )
        self.priv_block_2 = BifocalBlock(
            dim=128, ffn_dim=128, n_near=2, near_shift=4, far_shift=True,
            qk_norm=is_conditioned, bounded_wn=is_conditioned, pos_bound=is_current,
        )
        self.priv_proj = nn.Linear(128, 128, bias=False)

        perm_idx = torch.tensor([(73 * i + 19) % 128 for i in range(128)], dtype=torch.long)
        perm_sgn = torch.tensor(
            [-1.0 if (bin(i & 85).count("1") & 1) else 1.0 for i in range(128)], dtype=torch.float32
        )
        self.perm_idx: Tensor
        self.perm_sgn: Tensor
        self.register_buffer("perm_idx", perm_idx, persistent=False)
        self.register_buffer("perm_sgn", perm_sgn, persistent=False)

        self._init_weights()
        if is_conditioned:
            self.gain_counts = _apply_bounded_conditioning(self, gain=_SLOW_GAIN, pos_bound=is_current, scale_weights=True)
        else:
            self.gain_counts = _apply_slow_gains(self, gain=_SLOW_GAIN, scale_weights=True)
        if self.legacy_bridge:
            self._attach_legacy_bridge_buffers()

    def _init_weights(self) -> None:
        _init_linear_and_ln(self)
        if self.phase_head.split_chroma:
            self.phase_head.gate_dw_luma.reset_parameters()
            nn.init.ones_(self.phase_head.gate_smooth_scale)
            nn.init.zeros_(self.phase_head.gate_smooth_bias)
            for conv in (self.phase_head.out_y, self.phase_head.out_cdc, self.phase_head.out_cac):
                nn.init.zeros_(conv.weight)
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        else:
            self.phase_head.gate_dw.reset_parameters()
            nn.init.zeros_(self.phase_head.out_conv.weight)
            if self.phase_head.out_conv.bias is not None:
                nn.init.zeros_(self.phase_head.out_conv.bias)

        for mod in self.modules():
            if isinstance(mod, BifocalBlock) and mod.smooth_q_gate is not None:
                nn.init.zeros_(mod.smooth_q_gate.weight)
                if mod.smooth_q_gate.bias is not None:
                    nn.init.zeros_(mod.smooth_q_gate.bias)

        if self.tail_origin_bias is not None:
            nn.init.zeros_(self.tail_origin_bias)

        for proj in (self.chart_d, self.synth_0, self.synth_1, self.g5_proj13, self.priv_proj):
            nn.init.eye_(proj.weight)
        with torch.no_grad():
            eye16 = torch.eye(16, dtype=self.chart_e.weight.dtype, device=self.chart_e.weight.device)
            self.chart_e.weight.copy_(torch.cat((eye16, -eye16), dim=0) * (1.0 / math.sqrt(2.0)))

        for g in self.groups:
            assert isinstance(g, FlashRelayGroup)
            nn.init.zeros_(g.conv.weight)
            if g.conv.bias is not None:
                nn.init.zeros_(g.conv.bias)
            if g.mid_conv is not None:
                nn.init.zeros_(g.mid_conv.weight)
                if g.mid_conv.bias is not None:
                    nn.init.zeros_(g.mid_conv.bias)

        for mod in (self.mid_conv_g5, self.conv_g5, self.rev_proj_g2, self.rev_proj_g4, self.tail_last):
            nn.init.zeros_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, Any],
        arch_version: int | str = "auto",
        use_check: bool = False,
        scale: int = 2,
        *,
        legacy_fold_state: str | None = None,
        historical_v2_wn: bool = False,
    ) -> FlashRelay:
        """Instantiate FlashRelay aligned to `state_dict` and load strictly in a single pass."""
        norm_state = normalize_state_dict(state_dict)
        det_ver, sg_folded, wn_folded = resolve_checkpoint_schema(
            norm_state, legacy_fold_state=legacy_fold_state
        )
        if arch_version != "auto":
            req_ver = int(arch_version)
            if req_ver != det_ver:
                raise ValueError(
                    f"Checkpoint arch_version={det_ver} does not match requested arch_version={req_ver}."
                )
        if historical_v2_wn and not (det_ver == 2 and sg_folded and not wn_folded):
            raise ValueError(
                "historical_v2_wn=True applies only to historical v2 SlowGain-only folded checkpoints ([2, 1, 0])."
            )
        has_bridge = "_bridge_t" in norm_state or any(
            isinstance(k, str) and (k.startswith("_bridge_") or "._bridge_" in k) for k in norm_state
        )
        if has_bridge:
            if det_ver < 3:
                raise ValueError("Legacy-bridge checkpoints require the current FlashRelay architecture.")
            if sg_folded or wn_folded:
                raise ValueError("Active legacy-bridge checkpoints must be unfolded before finalizing.")
        bridge_iters = 0
        if has_bridge and "_bridge_iters" in norm_state and torch.is_tensor(norm_state["_bridge_iters"]):
            bridge_iters = int(norm_state["_bridge_iters"].detach().cpu().item())

        model = cls(
            scale=scale,
            use_check=use_check,
            arch_version=det_ver,
            legacy_bridge=has_bridge,
            legacy_bridge_iters=bridge_iters,
        )
        model._reconfigure_for_schema(
            det_ver,
            slow_gains_folded=sg_folded,
            wn_folded=wn_folded,
            historical_v2_wn=bool(historical_v2_wn),
        )
        model._pending_load_opts = (legacy_fold_state, bool(historical_v2_wn), True, True)
        try:
            super(FlashRelay, model).load_state_dict(norm_state, strict=True)
        finally:
            model._pending_load_opts = None
        return model

    def _reconfigure_for_schema(
        self,
        target_ver: int,
        *,
        slow_gains_folded: bool,
        wn_folded: bool,
        historical_v2_wn: bool = False,
    ) -> None:
        """Idempotently align architecture modules, wrapper classes, and metadata to `(target_ver, sg, wn)`."""
        target_ver = int(target_ver)
        if target_ver not in (1, 2, 3):
            raise ValueError(f"Unsupported FlashRelay schema revision {target_ver}.")
        if self.legacy_bridge and target_ver < 3:
            raise ValueError("An active legacy_bridge FlashRelay cannot be reconfigured to an earlier revision.")
        if historical_v2_wn and not (target_ver == 2 and slow_gains_folded and not wn_folded):
            raise ValueError(
                "historical_v2_wn=True applies only to historical v2 SlowGain-only folded checkpoints ([2, 1, 0])."
            )

        dev = self.mean.device
        param_dtype = self.stem_full.weight.dtype
        was_training = self.training
        req_grad = any(p.requires_grad for p in self.parameters())
        is_conditioned = target_ver >= 2
        is_current = target_ver >= 3

        _strip_conditioning_classes(self)
        self.arch_version = target_ver
        self.tail_linear_blend = float(_TAIL_LINEAR_BLEND) if is_current else 0.0
        self.compile_cache_key_tag = (
            f"flashrelay-s{self.arch_version}-bridge"
            if self.legacy_bridge
            else f"flashrelay-s{self.arch_version}-coherent-fp32bridge"
        )

        self.register_buffer(
            "_flashrelay_schema",
            torch.tensor([self.arch_version, int(slow_gains_folded), int(wn_folded)], dtype=torch.int32, device=dev),
            persistent=True,
        )

        if is_current:
            if self.tail_origin_bias is None:
                self.tail_origin_bias = nn.Parameter(
                    torch.zeros(2, 32, device=dev, dtype=param_dtype), requires_grad=req_grad
                )
        else:
            self.register_parameter("tail_origin_bias", None)

        if bool(self.phase_head.split_chroma) != is_current:
            self.phase_head = (
                SideTappedPhaseHead(dim=128, tail_mid_ch=32, stem_ch=16, hid=48, split_chroma=is_current)
                .to(device=dev, dtype=param_dtype)
                .requires_grad_(req_grad)
                .train(was_training)
            )

        for gi, grp in enumerate(self.groups):
            assert isinstance(grp, FlashRelayGroup)
            grp.rms_cond = is_conditioned
            for bi, blk in enumerate(grp.blocks):
                assert isinstance(blk, BifocalBlock)
                sq_head = _SMOOTH_Q_SPECS.get((gi, bi)) if is_current else None
                if sq_head is not None:
                    blk.smooth_q_far_head = int(sq_head)
                    if blk.smooth_q_gate is None:
                        blk.smooth_q_gate = (
                            nn.Linear(blk.dim, 1, device=dev, dtype=param_dtype)
                            .requires_grad_(req_grad)
                            .train(was_training)
                        )
                else:
                    blk.smooth_q_far_head = None
                    blk.smooth_q_gate = None

        for mod in self.modules():
            if isinstance(mod, PhaseCrossing):
                mod.rms_cond = is_conditioned
            elif isinstance(mod, BifocalBlock):
                mod.qk_norm = is_conditioned
                mod.pos_bound = is_current
                if wn_folded:
                    mod.wn_gain = None
                    mod.bounded_wn = False
                else:
                    if mod.wn_gain is None:
                        mod.wn_gain = nn.Parameter(
                            torch.ones(320, device=dev, dtype=param_dtype), requires_grad=req_grad
                        )
                    mod.bounded_wn = is_conditioned and (
                        (not slow_gains_folded) or (target_ver == 2 and bool(historical_v2_wn))
                    )

        self.atd_g4.dict_gain = 1.0
        self.atd_g4.tau_gain = 1.0
        self.atd_g4.tau_max = float(_ATD_TAU_MAX) if is_current else 8.0
        self.atd_g4.gate_gain = 1.0 if (slow_gains_folded or is_current) else float(_SLOW_GAIN)
        self.atd_g4.gate_bound = None if (slow_gains_folded or not is_current) else float(_ATD_GATE_BOUND)

        if slow_gains_folded:
            self.gain_counts = {}
        elif is_conditioned:
            self.gain_counts = _apply_bounded_conditioning(self, gain=_SLOW_GAIN, pos_bound=is_current, scale_weights=False)
        else:
            self.gain_counts = _apply_slow_gains(self, gain=_SLOW_GAIN, scale_weights=False)
        self._slow_gains_folded = bool(slow_gains_folded)
        self._wn_folded = bool(wn_folded)
        self._historical_v2_wn = bool(historical_v2_wn)
        if self.legacy_bridge and is_current:
            self._attach_legacy_bridge_buffers()

    @staticmethod
    def _needs_key_normalization(keys: Iterable[Any]) -> bool:
        return any(
            isinstance(k, str)
            and k.startswith(
                ("_orig_mod.", "module.", "inner.", "g5_cell_0.", "g5_cell_1.", "g5_ext.", "g5_blk13.", "groups.4.blocks.7.")
            )
            for k in keys
        )

    def _synthesize_compat_buffers(self, state_dict: dict[str, Any], prefix: str, norm_sub: Mapping[str, Any]) -> None:
        dev = self.mean.device
        if self.arch_version == 1 and "_flashrelay_schema" not in norm_sub:
            state_dict[prefix + "_flashrelay_schema"] = torch.tensor(
                [1, int(self._slow_gains_folded), int(self._wn_folded)], dtype=torch.int32, device=dev
            )
        if self.legacy_bridge:
            if "_bridge_iters" not in norm_sub:
                state_dict[prefix + "_bridge_iters"] = torch.tensor(
                    int(self.legacy_bridge_iters), dtype=torch.int32, device=dev
                )
            if "atd_g4._bridge_atd_gb" not in norm_sub:
                state_dict[prefix + "atd_g4._bridge_atd_gb"] = torch.tensor(
                    float(_ATD_GATE_BOUND), dtype=torch.float32, device=dev
                )
            if "atd_g4._bridge_atd_gb0" not in norm_sub:
                state_dict[prefix + "atd_g4._bridge_atd_gb0"] = torch.tensor(
                    float(_ATD_GATE_BOUND), dtype=torch.float32, device=dev
                )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        if prefix:
            matched_keys = [k for k in state_dict if isinstance(k, str) and k.startswith(prefix)]
            sub_sd = {k[len(prefix) :]: state_dict[k] for k in matched_keys}
        else:
            matched_keys = list(state_dict.keys())
            sub_sd = dict(state_dict)

        if self._needs_key_normalization(sub_sd.keys()):
            norm_sub = normalize_state_dict(sub_sd)
            for old_k in matched_keys:
                state_dict.pop(old_k, None)
            for new_k, val in norm_sub.items():
                state_dict[prefix + new_k] = val
        else:
            norm_sub = sub_sd

        opts = self._pending_load_opts
        if opts is None:
            legacy_fold_state, historical_v2_wn, skip_reconfigure, _caller_strict = None, False, False, None
        else:
            legacy_fold_state, historical_v2_wn, skip_reconfigure, _caller_strict = opts

        if skip_reconfigure:
            self._synthesize_compat_buffers(state_dict, prefix, norm_sub)
        elif not _is_full_checkpoint(norm_sub):
            # Partial load (e.g. strict=False subset update): never reconfigure architecture or drop weights.
            if "_flashrelay_schema" in norm_sub:
                ver, sg_f, wn_f = _parse_schema_marker(norm_sub["_flashrelay_schema"])
                if (ver, sg_f, wn_f) != (self.arch_version, self._slow_gains_folded, self._wn_folded):
                    raise ValueError(
                        f"Partial state_dict carries _flashrelay_schema {[ver, int(sg_f), int(wn_f)]}, "
                        f"which contradicts destination {[self.arch_version, int(self._slow_gains_folded), int(self._wn_folded)]}."
                    )
            if legacy_fold_state is not None and legacy_fold_state != "auto":
                key_s = str(legacy_fold_state).strip().lower()
                if key_s not in _LEGACY_FOLD_STATE_MAP:
                    valid_opts = ", ".join(sorted({"auto", "raw", "slow_gains", "weight_norms", "fully_folded"}))
                    raise ValueError(
                        f"Unknown legacy_fold_state={legacy_fold_state!r}; expected one of: {valid_opts}."
                    )
                if _LEGACY_FOLD_STATE_MAP[key_s] != (self._slow_gains_folded, self._wn_folded):
                    raise ValueError(
                        f"Partial state_dict legacy_fold_state={legacy_fold_state!r} contradicts destination fold state."
                    )
            if historical_v2_wn:
                raise ValueError("historical_v2_wn=True requires a complete FlashRelay checkpoint.")
        else:
            dest_sg = self._slow_gains_folded if self._fold_state_explicit else None
            dest_wn = self._wn_folded if self._fold_state_explicit else None
            ckpt_ver, sg_folded, wn_folded = resolve_checkpoint_schema(
                norm_sub,
                legacy_fold_state=legacy_fold_state,
                dest_slow_gains_folded=dest_sg,
                dest_wn_folded=dest_wn,
            )
            if historical_v2_wn and not (ckpt_ver == 2 and sg_folded and not wn_folded):
                raise ValueError(
                    "historical_v2_wn=True applies only to historical v2 SlowGain-only folded checkpoints ([2, 1, 0])."
                )
            if ckpt_ver != self.arch_version and self._arch_version_locked:
                raise ValueError(
                    f"Checkpoint schema ({ckpt_ver}) does not match locked FlashRelay "
                    f"schema ({self.arch_version}); use FlashRelay.from_state_dict() or migrate_legacy_checkpoint()."
                )
            if self.legacy_bridge and ckpt_ver < 3:
                raise ValueError("An active legacy_bridge FlashRelay cannot load an earlier revision checkpoint.")

            has_bridge = "_bridge_t" in norm_sub or any(
                isinstance(k, str) and (k.startswith("_bridge_") or "._bridge_" in k) for k in norm_sub
            )
            if has_bridge:
                if ckpt_ver < 3:
                    raise ValueError("Legacy-bridge checkpoints require the current FlashRelay architecture.")
                if sg_folded or wn_folded:
                    raise ValueError("Active legacy-bridge checkpoints must be unfolded before finalizing.")
                self.legacy_bridge = True
                if "_bridge_iters" in norm_sub and torch.is_tensor(norm_sub["_bridge_iters"]):
                    self.legacy_bridge_iters = int(norm_sub["_bridge_iters"].detach().cpu().item())

            keep_explicit = (
                self._fold_state_explicit
                and ("_flashrelay_schema" not in norm_sub)
                and (legacy_fold_state is None or legacy_fold_state == "auto")
                and (sg_folded == self._slow_gains_folded)
                and (wn_folded == self._wn_folded)
            )
            self._reconfigure_for_schema(
                ckpt_ver,
                slow_gains_folded=sg_folded,
                wn_folded=wn_folded,
                historical_v2_wn=historical_v2_wn,
            )
            self._fold_state_explicit = keep_explicit
            self._synthesize_compat_buffers(state_dict, prefix, norm_sub)

        self._bridge_settled_at_one = False
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
        *,
        legacy_fold_state: str | None = None,
        historical_v2_wn: bool = False,
    ) -> Any:
        self._pending_load_opts = (legacy_fold_state, bool(historical_v2_wn), False, bool(strict))
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        finally:
            self._pending_load_opts = None

    @torch.no_grad()
    def fold_for_export(self) -> FlashRelay:
        """Fold SlowGain, bounded LayerNorm, and spectral Conv2d/Linear factors into plain weights (idempotent)."""
        if self.legacy_bridge:
            raise ValueError("Cannot fold an active legacy_bridge model for export; call finalize_legacy_bridge() first.")
        _fold_slow_gain_wrappers(self)
        self.atd_g4.fold_all_gains()
        for m in self.modules():
            if isinstance(m, BifocalBlock) and m.wn_gain is not None and m.bounded_wn:
                g_eff = m.effective_wn_gain()
                assert g_eff is not None
                m.wn_gain.data.copy_(g_eff.to(m.wn_gain.dtype))
                m.bounded_wn = False
        self.gain_counts = {}
        self._slow_gains_folded = True
        self._fold_state_explicit = True
        self._historical_v2_wn = False
        if hasattr(self, "_flashrelay_schema"):
            self._flashrelay_schema[1] = 1
        return self

    @torch.no_grad()
    def fold_weight_norms(self) -> FlashRelay:
        """Fold per-row Q/K/Gate weight norms into `qkvg.weight` (idempotent)."""
        if self.legacy_bridge:
            raise ValueError("Cannot fold weight norms on an active legacy_bridge model; call finalize_legacy_bridge() first.")
        for m in self.modules():
            if isinstance(m, BifocalBlock) and m.wn_gain is not None:
                w = m.qkvg.weight
                wf = w.float()
                g = m.effective_wn_gain()
                assert g is not None
                wf[:192] = wf[:192] * (g[:192] / torch.linalg.vector_norm(wf[:192], dim=1).clamp_min(1e-6)).unsqueeze(1)
                wf[320:448] = wf[320:448] * (
                    g[192:320] / torch.linalg.vector_norm(wf[320:448], dim=1).clamp_min(1e-6)
                ).unsqueeze(1)
                w.copy_(wf.to(w.dtype))
                m.wn_gain = None
                m.bounded_wn = False
                if isinstance(m, GainBifocalBlock):
                    m.__class__ = BifocalBlock
                    m.__dict__.pop("wn_scale", None)
        self._wn_folded = True
        self._fold_state_explicit = True
        self._historical_v2_wn = False
        if hasattr(self, "_flashrelay_schema"):
            self._flashrelay_schema[2] = 1
        return self

    @torch.no_grad()
    def prepare_for_export(self) -> FlashRelay:
        """Fold SlowGain x4 and Q/K/Gate weight norms in-place on an eval copy."""
        self.fold_for_export()
        self.fold_weight_norms()
        return self

    def _ensure_cuda_accel(self) -> None:
        if _CUDA_ACCEL is not None and not self._cuda_accel_ready:
            self._cuda_accel_ready = bool(_CUDA_ACCEL.ensure_loaded(allow_jit=True))

    def to(self, *args: Any, **kwargs: Any) -> FlashRelay:
        res = super().to(*args, **kwargs)
        if res.training and res.mean.is_cuda:
            res._ensure_cuda_accel()
        return res

    def train(self, mode: bool = True) -> FlashRelay:
        res = super().train(mode)
        if mode and res.mean.is_cuda:
            res._ensure_cuda_accel()
        return res

    def cuda(self, device: int | torch.device | None = None) -> FlashRelay:
        res = super().cuda(device)
        if res.training:
            res._ensure_cuda_accel()
        return res

    def prepare_for_compile(
        self,
        input_shape: tuple[int, ...] | None = None,
        input_dtype: torch.dtype | None = None,
    ) -> None:
        """Load CUDA training kernels and prewarm static tables before compile or CUDA Graph capture."""
        del input_shape, input_dtype
        if self.mean.is_cuda:
            _get_seed_offsets(self.mean.device)
            self._ensure_cuda_accel()
            if self._cuda_accel_ready and _CUDA_ACCEL is not None:
                _CUDA_ACCEL.prewarm_device_tables(self.mean.device, _SEED_OFFSETS)
                _CUDA_ACCEL._get_inv_perm(self.perm_idx)

    def _attach_legacy_bridge_buffers(self) -> None:
        """Attach persistent 0-D bridge schedule tensors and head residual offsets (idempotent)."""
        dev = self.mean.device

        def _reg(mod: nn.Module, name: str, val: float | Tensor) -> None:
            if name not in mod._buffers:
                t = (
                    val.to(device=dev)
                    if isinstance(val, Tensor)
                    else torch.tensor(float(val), device=dev, dtype=torch.float32)
                )
                mod.register_buffer(name, t, persistent=True)

        _reg(self, "_bridge_t", 0.0)
        _reg(self, "_bridge_iters", torch.tensor(int(self.legacy_bridge_iters), dtype=torch.int32))
        _reg(self, "_bridge_tail_blend", 0.0)
        _reg(self.atd_g4, "_bridge_atd_gb", float(_ATD_GATE_BOUND))
        _reg(self.atd_g4, "_bridge_atd_gb0", float(_ATD_GATE_BOUND))
        for tag in ("g5_mid", "g5_end", "after", "unpack", "side"):
            _reg(self, f"_bridge_rms_a_{tag}", 0.0)
            _reg(self, f"_bridge_rms_m_{tag}", 1.0)
        for grp in self.groups:
            assert isinstance(grp, FlashRelayGroup)
            if grp.mid_conv is not None:
                _reg(grp, "_bridge_rms_a_mid", 0.0)
                _reg(grp, "_bridge_rms_m_mid", 1.0)
            _reg(grp, "_bridge_rms_a_end", 0.0)
            _reg(grp, "_bridge_rms_m_end", 1.0)
        for mod in self.modules():
            if isinstance(mod, PhaseCrossing):
                _reg(mod, "_bridge_rms_a", 0.0)
                _reg(mod, "_bridge_rms_m", 1.0)
            elif isinstance(mod, BifocalBlock):
                _reg(mod, "_bridge_qk_a", 0.0)
                _reg(mod, "_bridge_qk_m", 1.0)
                _reg(mod, "_bridge_wn_hi", float(_GAIN_HI))
                _reg(mod, "_bridge_wn_hi0", float(_GAIN_HI))
                if mod.smooth_q_gate is not None:
                    _reg(mod, "_bridge_sq_scale", 0.0)
            elif isinstance(mod, (SpectralConv2d, SpectralLinear)):
                _reg(mod, "_bridge_rho", float(mod.spectral_rho))
                _reg(mod, "_bridge_rho0", float(mod.spectral_rho))
        _reg(self.phase_head, "_bridge_res_scale", 1.0)
        _reg(self.phase_head, "_bridge_dw_w", torch.zeros(48, 1, 3, 3))
        _reg(self.phase_head, "_bridge_dw_b", torch.zeros(48))
        _reg(self.phase_head, "_bridge_out_w", torch.zeros(12, 48, 3, 3))
        _reg(self.phase_head, "_bridge_out_b", torch.zeros(12))

    @torch.no_grad()
    def set_legacy_bridge_progress(self, progress: float) -> None:
        """Update all legacy-migration bridge schedules in-place for `progress` in `[0.0, 1.0]`."""
        if not self.legacy_bridge:
            return
        t = max(0.0, min(1.0, float(progress)))

        def _pace_into(dst: Tensor, m_buf: Tensor) -> None:
            if t <= 0.0:
                dst.zero_()
            elif t >= 1.0:
                dst.fill_(1.0)
            else:
                m = m_buf.clamp_min(1e-4)
                val = ((1.0 + m).pow(t) - 1.0) / m
                dst.copy_(torch.where(m_buf < 1e-4, dst.new_full((), t), val))

        self._bridge_t.fill_(t)
        self._bridge_tail_blend.fill_(float(_TAIL_LINEAR_BLEND) * t)
        for tag in ("g5_mid", "g5_end", "after", "unpack", "side"):
            _pace_into(getattr(self, f"_bridge_rms_a_{tag}"), getattr(self, f"_bridge_rms_m_{tag}"))
        for grp in self.groups:
            assert isinstance(grp, FlashRelayGroup)
            if grp.mid_conv is not None:
                _pace_into(grp._bridge_rms_a_mid, grp._bridge_rms_m_mid)
            _pace_into(grp._bridge_rms_a_end, grp._bridge_rms_m_end)
        for mod in self.modules():
            if isinstance(mod, PhaseCrossing):
                _pace_into(mod._bridge_rms_a, mod._bridge_rms_m)
            elif isinstance(mod, BifocalBlock):
                _pace_into(mod._bridge_qk_a, mod._bridge_qk_m)
                if t <= 0.0:
                    mod._bridge_wn_hi.copy_(mod._bridge_wn_hi0)
                elif t >= 1.0:
                    mod._bridge_wn_hi.fill_(float(_GAIN_HI))
                else:
                    mod._bridge_wn_hi.copy_(mod._bridge_wn_hi0.pow(1.0 - t) * (float(_GAIN_HI) ** t))
                if mod.smooth_q_gate is not None:
                    mod._bridge_sq_scale.fill_(t)
            elif isinstance(mod, (SpectralConv2d, SpectralLinear)):
                rho_tgt = float(mod.spectral_rho)
                if t <= 0.0:
                    mod._bridge_rho.copy_(mod._bridge_rho0)
                elif t >= 1.0:
                    mod._bridge_rho.fill_(rho_tgt)
                else:
                    mod._bridge_rho.copy_(mod._bridge_rho0.pow(1.0 - t) * (rho_tgt ** t))
        if hasattr(self.atd_g4, "_bridge_atd_gb") and hasattr(self.atd_g4, "_bridge_atd_gb0"):
            gb_tgt = float(self.atd_g4.gate_bound if self.atd_g4.gate_bound is not None else _ATD_GATE_BOUND)
            if t <= 0.0:
                self.atd_g4._bridge_atd_gb.copy_(self.atd_g4._bridge_atd_gb0)
            elif t >= 1.0:
                self.atd_g4._bridge_atd_gb.fill_(gb_tgt)
            else:
                self.atd_g4._bridge_atd_gb.copy_(self.atd_g4._bridge_atd_gb0.pow(1.0 - t) * (gb_tgt ** t))
        self.phase_head._bridge_res_scale.fill_(1.0 - t)
        self._bridge_settled_at_one = t >= 1.0

    @torch.no_grad()
    def step_legacy_bridge(self, current_iter: int) -> None:
        """Advance the legacy-migration schedule according to `current_iter`."""
        if not self.legacy_bridge or self.legacy_bridge_iters <= 0:
            return
        t = min(1.0, max(0.0, float(current_iter) / float(self.legacy_bridge_iters)))
        if t >= 1.0 and self._bridge_settled_at_one:
            return
        self.set_legacy_bridge_progress(t)

    @torch.no_grad()
    def finalize_legacy_bridge(self, regauge_spectral: float | None = 2.3) -> FlashRelay:
        """Strip temporary migration buffers at `t=1.0`, yielding a clean stock FlashRelay model.

        When `regauge_spectral` is set (default `2.3`), any `SpectralConv2d`/`SpectralLinear`
        whose raw Schatten-8 norm exceeds `regauge_spectral * spectral_rho` is rescaled radially
        to that ratio, preserving filter directions while restoring radial and angular gradients.
        """
        if not self.legacy_bridge:
            return self
        self.set_legacy_bridge_progress(1.0)
        for mod in self.modules():
            for name in list(mod._buffers.keys()):
                if name.startswith("_bridge_"):
                    del mod._buffers[name]
        if regauge_spectral is not None and regauge_spectral > 0:
            for mod in self.modules():
                if isinstance(mod, SpectralConv2d):
                    s8 = float(_schatten8_conv_norm(mod.weight.detach().float()).item())
                    cap = float(mod.spectral_rho) * float(regauge_spectral)
                    if s8 > cap:
                        mod.weight.mul_(cap / s8)
                elif isinstance(mod, SpectralLinear):
                    s8 = float(_schatten8_linear_norm(mod.weight.detach().float()).item())
                    cap = float(mod.spectral_rho) * float(regauge_spectral)
                    if s8 > cap:
                        mod.weight.mul_(cap / s8)
        self.legacy_bridge = False
        self.legacy_bridge_iters = 0
        self._bridge_settled_at_one = False
        self.compile_cache_key_tag = f"flashrelay-s{self.arch_version}-coherent-fp32bridge"
        return self

    def forward(self, x: Tensor) -> Tensor:
        check = self.use_check and self.training and torch.is_grad_enabled()
        fp32_params = self.stem_full.weight.dtype == torch.float32
        in_lowp = x.dtype in (torch.bfloat16, torch.float16) or (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
        )
        if (
            self._cuda_accel_ready
            and _CUDA_ACCEL is not None
            and fp32_params
            and (not self.legacy_bridge)
            and self.training
            and torch.is_grad_enabled()
            and x.is_cuda
            and in_lowp
            and not torch.onnx.is_in_onnx_export()
        ):
            return _CUDA_ACCEL.forward_train(self, x, check, sys.modules[__name__])

        is_conditioned = self.arch_version >= 2
        protect = (
            self.training
            and torch.is_grad_enabled()
            and fp32_params
            and in_lowp
            and ((not is_conditioned) or self.legacy_bridge)
            and not torch.onnx.is_in_onnx_export()
        )
        lowp_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )

        _, _, h, w = x.shape
        pad_h = (self.unit - h % self.unit) % self.unit
        pad_w = (self.unit - w % self.unit) % self.unit
        if pad_h or pad_w:
            mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
            xp = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        else:
            xp = x

        full_f: Tensor | None = None
        if protect:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                feat = xp.float() - self.mean.float()
                full_f = F.gelu(self.stem_full(feat))
                x_full_f = torch.cat((feat, full_f), dim=1)
                first_f = self.stem_pack(F.pixel_unshuffle(x_full_f, 2))
                state = first_f.permute(0, 2, 3, 1).contiguous()
                s_state = (
                    self.stem_pack(_pack_origin11_nchw(x_full_f)).permute(0, 2, 3, 1).contiguous().to(lowp_dtype)
                )
                full = full_f.to(lowp_dtype)
                first = first_f.to(lowp_dtype)
        else:
            feat = xp - self.mean.to(xp.dtype)
            full = F.gelu(self.stem_full(feat))
            x_full = torch.cat((feat, full), dim=1)
            first = self.stem_pack(F.pixel_unshuffle(x_full, 2))
            state = first.permute(0, 2, 3, 1).contiguous()
            s_state = self.stem_pack(_pack_origin11_nchw(x_full)).permute(0, 2, 3, 1).contiguous()

        x_g2: Tensor | None = None
        s_g2: Tensor | None = None
        for g_idx, group in enumerate(self.groups):
            if protect:
                state = group(
                    state,
                    use_check=check,
                    fp32_blocks=_FP32_G0_BLOCKS if g_idx == 0 else frozenset(),
                    fp32_conv=(g_idx == 4),
                    lowp_dtype=lowp_dtype,
                )
            else:
                state = group(state, use_check=check)
            if g_idx == 0:
                s_state = self.cross_g0(s_state, state.to(lowp_dtype) if protect else state)
            elif g_idx == 2:
                s_state = self.cross_g2(s_state, state)
                s_g2 = s_state
                s_00 = F.pixel_unshuffle(
                    _unpack_origin11_zero(s_state.permute(0, 3, 1, 2)), 2
                ).permute(0, 2, 3, 1)
                state = state + self.rev_proj_g2(s_00)
                x_g2 = state
            elif g_idx == 4:
                s_state = s_state + self.side_ffn_g4(self.side_norm_g4(s_state))
                s_state = self.cross_g4(s_state, state.to(lowp_dtype) if protect else state)
                s_00_4 = F.pixel_unshuffle(
                    _unpack_origin11_zero(s_state.permute(0, 3, 1, 2)), 2
                ).permute(0, 2, 3, 1)
                if protect:
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        state = state.float() + self.rev_proj_g4(s_00_4.float())
                        state = self.atd_g4(state)
                else:
                    state = state + self.rev_proj_g4(s_00_4)
                    state = self.atd_g4(state)

        # G5 LR feature-chart bridge and 13-block multi-tap synthesis
        if protect:
            assert full_f is not None
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                sf = state.float()
                sf_in = _rms_cond_nhwc(sf, getattr(self, "_bridge_rms_a_g5_mid", None)) if is_conditioned else sf
                y_state = sf + self.mid_conv_g5(sf_in.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                dy_lr = F.pixel_shuffle(self.chart_d(y_state).permute(0, 3, 1, 2), 2)
                ef_lr = self.chart_e(full_f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                z0 = F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()
        else:
            st_in = _rms_cond_nhwc(state, getattr(self, "_bridge_rms_a_g5_mid", None)) if is_conditioned else state
            y_state = state + self.mid_conv_g5(st_in.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            dy_lr = F.pixel_shuffle(self.chart_d(y_state).permute(0, 3, 1, 2), 2)
            ef_lr = self.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            z0 = F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()

        cur = z0
        h1 = h2 = u = z0
        seed_state: tuple[Tensor, Tensor] | None = None
        reuse_ids: Tensor | None = None
        for idx, blk in enumerate(self.g5_blocks):
            role = self.g5_roles.get(idx, "std")
            if protect and idx in _FP32_G5_BLOCKS:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    cf = cur.float()
                    if role != "std" and isinstance(blk, BifocalBlock):
                        if check:
                            cur, seed_state, cur_ids = _run_iet_block_ckpt(blk, cf, role, seed_state, reuse_ids)
                        else:
                            cur, seed_state, cur_ids = _run_iet_block(blk, cf, role, seed_state, reuse_ids)
                        if role in ("seed", "explore"):
                            reuse_ids = cur_ids
                    else:
                        cur = _run_selective_ckpt(blk, cf) if check else blk(cf)
            else:
                if protect and cur.dtype != lowp_dtype:
                    cur = cur.to(lowp_dtype)
                if role != "std" and isinstance(blk, BifocalBlock):
                    if check:
                        cur, seed_state, cur_ids = _run_iet_block_ckpt(blk, cur, role, seed_state, reuse_ids)
                    else:
                        cur, seed_state, cur_ids = _run_iet_block(blk, cur, role, seed_state, reuse_ids)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    cur = _run_selective_ckpt(blk, cur) if check else blk(cur)
            if idx == 3:
                h1 = cur
            elif idx == 7:
                h2 = cur
            elif idx == 11:
                u = cur
        h13 = cur

        g_state_f: Tensor | None = None
        if protect:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                a_minus_1 = 0.5 * torch.tanh(self.cell2_theta.float())
                h2_f, u_f, z0_f = h2.float(), u.float(), z0.float()
                d1 = 0.5 * (h2_f + u_f) - z0_f + (0.5 * a_minus_1) * (u_f - h2_f)
                x5_prime = (
                    y_state.float()
                    + 0.5 * (self.synth_0(h1.float() - z0_f) + self.synth_1(d1))
                    + 0.25 * self.g5_proj13(h13.float() - u_f)
                )
                x5_in_f = _rms_cond_nhwc(x5_prime, getattr(self, "_bridge_rms_a_g5_end", None)) if is_conditioned else x5_prime
                g_state_f = x5_prime + self.conv_g5(x5_in_f.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                g_state = g_state_f.to(lowp_dtype)
        else:
            a_minus_1 = (0.5 * torch.tanh(self.cell2_theta)).to(u.dtype)
            d1 = 0.5 * (h2 + u) - z0 + (0.5 * a_minus_1) * (u - h2)
            x5_prime = y_state + 0.5 * (self.synth_0(h1 - z0) + self.synth_1(d1)) + 0.25 * self.g5_proj13(h13 - u)
            x5_in = _rms_cond_nhwc(x5_prime, getattr(self, "_bridge_rms_a_g5_end", None)) if is_conditioned else x5_prime
            g_state = x5_prime + self.conv_g5(x5_in.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        s_state = self.cross_g5(s_state, g_state)

        # Dual-origin tail, 2-block exit refinement tower, and Haar detail head
        g_in = _rms_cond_nhwc(g_state, getattr(self, "_bridge_rms_a_after", None)) if is_conditioned else g_state
        body = self.conv_after(g_in.permute(0, 3, 1, 2)) + first
        body_in = _rms_cond_nchw(body, getattr(self, "_bridge_rms_a_unpack", None)) if is_conditioned else body
        up_0 = F.pixel_shuffle(self.tail_unpack(body_in), 2)
        s_in = _rms_cond_nhwc(s_state, getattr(self, "_bridge_rms_a_side", None)) if is_conditioned else s_state
        up_1 = _unpack_origin11_fill(self.side_unpack(s_in).permute(0, 3, 1, 2), up_0)
        raw_0 = self.tail_mix(torch.cat((up_0, full), dim=1))
        raw_1 = self.tail_mix(torch.cat((up_1, full), dim=1))
        if self.tail_origin_bias is not None:
            raw_0 = raw_0 + self.tail_origin_bias[0].to(raw_0.dtype).view(1, 32, 1, 1)
            raw_1 = raw_1 + self.tail_origin_bias[1].to(raw_1.dtype).view(1, 32, 1, 1)
        tail_blend: float | Tensor = getattr(self, "_bridge_tail_blend", None)
        if tail_blend is None:
            tail_blend = self.tail_linear_blend
        t_0 = _tail_act(raw_0, tail_blend)
        t_1 = _tail_act(raw_1, tail_blend)
        t_act = 0.5 * (t_0 + t_1)

        assert x_g2 is not None and s_g2 is not None
        p_0 = self.phase_head.tap_origin0(x_g2)
        p_1 = self.phase_head.tap_origin11_fill(s_g2, p_0)
        p_bar = 0.5 * (p_0 + p_1)

        ng = _ln_noaffine_fp32(g_state_f if g_state_f is not None else g_state)
        k_32 = torch.cat((t_act[:, :16], p_bar[:, :8], full[:, :8]), dim=1)
        k00 = k_32[:, :, 0::2, 0::2]
        k01 = k_32[:, :, 0::2, 1::2]
        k10 = k_32[:, :, 1::2, 0::2]
        k11 = k_32[:, :, 1::2, 1::2]
        h_lr = 0.5 * torch.cat(
            (k00 + k01 + k10 + k11, k00 - k01 + k10 - k11, k00 + k01 - k10 - k11, k00 - k01 - k10 + k11),
            dim=1,
        ).permute(0, 2, 3, 1)
        nh = _ln_noaffine_fp32(h_lr)
        pi_nh = nh[..., self.perm_idx] * self.perm_sgn
        src_f = _SQRT_7_8 * ng + _SQRT_1_8 * pi_nh

        if protect:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                p1 = _run_selective_ckpt(self.priv_block, src_f) if check else self.priv_block(src_f)
            p1_lowp = p1.to(lowp_dtype)
            p_out = _run_selective_ckpt(self.priv_block_2, p1_lowp) if check else self.priv_block_2(p1_lowp)
            dv_pu = self.priv_proj(p_out - src_f.to(lowp_dtype))
        else:
            src = src_f.to(g_state.dtype)
            if check:
                p1 = _run_selective_ckpt(self.priv_block, src)
                p_out = _run_selective_ckpt(self.priv_block_2, p1)
            else:
                p_out = self.priv_block_2(self.priv_block(src))
            dv_pu = self.priv_proj(p_out - src)
        t_prime = t_act + 0.125 * F.pixel_shuffle(dv_pu.permute(0, 3, 1, 2), 2)
        out = self.tail_last(t_act) + self.phase_head(t_prime, full, p_bar)

        out = F.pixel_shuffle(out, self.scale)[:, :, : h * self.scale, : w * self.scale]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            base = F.interpolate(x.float(), scale_factor=self.scale, mode="bicubic", align_corners=False)
        return (out.float() + base.float()).to(x.dtype)


@torch.no_grad()
def migrate_legacy_checkpoint(
    state_dict: Mapping[str, Any],
    *,
    calib_images: Tensor | None = None,
    legacy_bridge_iters: int = 10000,
    chart_scale: float = 0.125,
    headroom: float = 1.25,
    scale: int = 2,
    use_check: bool = False,
    legacy_fold_state: str | None = None,
    allow_clamp: bool = False,
    min_step0_psnr_db: float | None = 60.0,
) -> FlashRelay:
    """Create a function-preserving FlashRelay migration student from a legacy v1 checkpoint.

    At `t = 0.0`, the returned model reproduces the legacy checkpoint's FP32 output
    (typically >100 dB agreement) via exact algebraic inversions, G5 chart rescaling,
    consumer absorption of out-of-range LayerNorm gains, temporary ATD/WN headroom,
    and a temporary frozen detail-head residual. Advancing `step_legacy_bridge(iter)`
    from `0` to `legacy_bridge_iters` smoothly transitions every constraint and new
    branch to stock FlashRelay (`t = 1.0`), after which `finalize_legacy_bridge()`
    strips all temporary buffers to yield a standard checkpoint.
    """
    norm_state = normalize_state_dict(state_dict)
    if "_bridge_t" in norm_state or any(
        isinstance(k, str) and (k.startswith("_bridge_") or "._bridge_" in k) for k in norm_state
    ):
        raise ValueError(
            "Cannot migrate an active legacy-bridge checkpoint; resume or finalize it directly instead."
        )
    det_ver, _, _ = resolve_checkpoint_schema(norm_state, legacy_fold_state=legacy_fold_state)
    if det_ver != 1:
        raise ValueError(
            f"migrate_legacy_checkpoint() supports only legacy arch_version=1 checkpoints (got arch_version={det_ver})."
        )
    src = FlashRelay.from_state_dict(
        norm_state, arch_version=1, scale=scale, legacy_fold_state=legacy_fold_state
    ).eval()
    src.prepare_for_export()

    # Prepare calibration batch and capture pre-mutation FP32 reference output for step-0 verification.
    if calib_images is None:
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, 128, dtype=torch.float32),
            torch.linspace(0.0, 1.0, 128, dtype=torch.float32),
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
        iy = torch.arange(128).view(128, 1)
        ix = torch.arange(128).view(1, 128)
        p1 = (((ix // 4 + iy // 4) & 1).float()).unsqueeze(0).repeat(3, 1, 1)
        calib = torch.stack((p0, p1), dim=0)
    else:
        calib = calib_images.detach().float().cpu()

    check_x = calib[:1, :, : min(64, int(calib.shape[2])), : min(64, int(calib.shape[3]))].contiguous()
    ref_out = src(check_x).float() if (min_step0_psnr_db is not None and not allow_clamp) else None

    # 1. Exact G5 chart scale symmetry (s = 1/8 brings chart_e norm strictly inside cap=8.0)
    if chart_scale != 1.0:
        s = float(chart_scale)
        inv_s = 1.0 / s
        src.chart_d.weight.mul_(s)
        src.chart_e.weight.mul_(s)
        for blk in src.g5_blocks:
            assert isinstance(blk, BifocalBlock)
            blk.proj.weight.mul_(s)
            if blk.proj.bias is not None:
                blk.proj.bias.mul_(s)
            blk.ffn.fc2.weight.mul_(s)
            if blk.ffn.fc2.bias is not None:
                blk.ffn.fc2.bias.mul_(s)
        src.synth_0.weight.mul_(inv_s)
        src.synth_1.weight.mul_(inv_s)
        src.g5_proj13.weight.mul_(inv_s)

    # 2. Measure representative squared RMS at every RMS-cond and Q/K site on `src`
    rms_m: dict[str, float] = {}
    qk_m: dict[str, float] = {}
    hooks: list[Any] = []
    for name, mod in src.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("mid_conv", "conv", "conv_s", "mid_conv_g5", "conv_g5", "conv_after", "tail_unpack", "side_unpack"):
            def _mk_rms(nm: str, is_linear: bool) -> Any:
                def _h(_m: nn.Module, inp: tuple[Tensor, ...], _out: Tensor) -> None:
                    t = inp[0].detach().float()
                    m2 = t.square().mean(dim=-1) if is_linear else t.square().mean(dim=1)
                    rms_m[nm] = max(1e-3, float(m2.mean().item()))
                return _h
            hooks.append(mod.register_forward_hook(_mk_rms(name, isinstance(mod, nn.Linear))))
        elif isinstance(mod, BifocalBlock):
            def _mk_qk(nm: str) -> Any:
                def _h(_m: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
                    t = out[..., :192].detach().float()
                    qk_m[nm] = max(1e-3, float(t.square().mean().item()))
                return _h
            hooks.append(mod.qkvg.register_forward_hook(_mk_qk(name)))
    src(calib)
    for h in hooks:
        h.remove()

    # 3. Preflight and absorb any out-of-range / negative LN weights cleanly into consuming weights
    ln_lo_safe, ln_hi_safe = 0.15, 2.40

    def _safe_ln_target(gamma: Tensor, label: str) -> tuple[Tensor, Tensor]:
        g = gamma.float()
        min_abs = float(g.abs().min().item())
        if min_abs < 1e-6 and not allow_clamp:
            raise ValueError(
                f"Cannot migrate legacy checkpoint losslessly: {label}.weight contains near-zero "
                f"entries (min |w|={min_abs:.3e}); pass allow_clamp=True to permit clamping."
            )
        g_nz = torch.where(g.abs() < 1e-6, torch.full_like(g, 1e-6), g)
        bad = (g_nz < ln_lo_safe) | (g_nz > ln_hi_safe)
        g_new = torch.where(bad, g_nz.abs().clamp(0.25, 2.20), g_nz)
        d = g_nz / g_new
        return g_new, d

    def _absorb_ln_linear(ln: LayerNorm32, consumer: nn.Linear, label: str) -> None:
        assert ln.weight is not None and ln.bias is not None
        g_new, d = _safe_ln_target(ln.weight, label)
        ln.weight.copy_(g_new.to(ln.weight.dtype))
        ln.bias.copy_((ln.bias.float() / d).to(ln.bias.dtype))
        consumer.weight.copy_((consumer.weight.float() * d.unsqueeze(0)).to(consumer.weight.dtype))

    def _absorb_ln_dw(ln: LayerNorm32, dw: nn.Conv2d, label: str) -> None:
        assert ln.weight is not None and ln.bias is not None
        g_new, d = _safe_ln_target(ln.weight, label)
        ln.weight.copy_(g_new.to(ln.weight.dtype))
        ln.bias.copy_((ln.bias.float() / d).to(ln.bias.dtype))
        dw.weight.copy_((dw.weight.float() * d.view(-1, 1, 1, 1)).to(dw.weight.dtype))

    for name, mod in src.named_modules():
        if isinstance(mod, BifocalBlock):
            _absorb_ln_linear(mod.norm1, mod.qkvg, f"{name}.norm1")
            _absorb_ln_linear(mod.norm2, mod.ffn.fc1, f"{name}.norm2")
            _absorb_ln_dw(mod.ffn.norm_g, mod.ffn.dw, f"{name}.ffn.norm_g")
        elif isinstance(mod, PhaseCrossing):
            _absorb_ln_linear(mod.norm_x, mod.proj_x, f"{name}.norm_x")
    _absorb_ln_linear(src.side_norm_g4, src.side_ffn_g4.fc1, "side_norm_g4")
    _absorb_ln_dw(src.side_ffn_g4.norm_g, src.side_ffn_g4.dw, "side_ffn_g4.norm_g")
    _absorb_ln_dw(src.phase_head.gate_norm, src.phase_head.gate_dw, "phase_head.gate_norm")

    # 4. Construct fresh unfolded current FlashRelay student with bridge buffers
    dst = FlashRelay(
        scale=scale,
        use_check=use_check,
        arch_version=3,
        legacy_bridge=True,
        legacy_bridge_iters=legacy_bridge_iters,
    ).eval()

    src_sd = src.state_dict()
    for pname, p in dst.named_parameters():
        if pname.startswith(("phase_head.", "atd_g4.")) or "smooth_q_gate" in pname or pname == "tail_origin_bias" or pname.endswith(".wn_gain"):
            continue
        if pname in src_sd and src_sd[pname].shape == p.shape:
            p.copy_(src_sd[pname].to(device=p.device, dtype=p.dtype))

    # 5. Reconstruct exact WN gains, smooth bounds, SlowGain storage, spectral inverses, and calibration M_i
    src_mods = dict(src.named_modules())
    for name, mod in dst.named_modules():
        if isinstance(mod, BifocalBlock):
            s_blk = src_mods[name]
            assert isinstance(s_blk, BifocalBlock)
            w_eff = s_blk.qkvg.weight.float()
            mod.qkvg.weight.copy_(w_eff.to(mod.qkvg.weight.dtype))
            assert mod.wn_gain is not None
            g_qk = torch.linalg.vector_norm(w_eff[:192], dim=1)
            g_gate = torch.linalg.vector_norm(w_eff[320:448], dim=1)
            g_all = torch.cat((g_qk, g_gate), dim=0)
            min_g = float(g_all.min().item())
            if min_g <= float(_GAIN_LO) + 1e-4:
                if not allow_clamp:
                    raise ValueError(
                        f"Cannot migrate legacy checkpoint losslessly: {name}.qkvg has row norm "
                        f"{min_g:.6f} <= lower bound {_GAIN_LO}; pass allow_clamp=True to permit clamping."
                    )
                g_all = g_all.clamp_min(float(_GAIN_LO) + 1e-4)
            hi0 = max(float(_GAIN_HI), float(headroom) * float(g_all.max().item()))
            mod._bridge_wn_hi0.fill_(hi0)
            mod._bridge_wn_hi.fill_(hi0)
            mod.wn_gain.copy_(_pos_bound_gain_inv(g_all, hi=hi0).to(mod.wn_gain.dtype))
            mod._bridge_qk_m.fill_(qk_m.get(name, 1.0))
            if mod.smooth_q_gate is not None:
                nn.init.zeros_(mod.smooth_q_gate.weight)
                if mod.smooth_q_gate.bias is not None:
                    nn.init.zeros_(mod.smooth_q_gate.bias)
                mod._bridge_sq_scale.fill_(0.0)
        elif isinstance(mod, BoundedLayerNorm32) and not name.startswith("phase_head."):
            assert mod.weight is not None
            mod.weight.copy_(_pos_bound_gain_inv(mod.weight, hi=float(_GAIN_HI)).to(mod.weight.dtype))
        elif isinstance(mod, GainDWConv2d) and not name.startswith("phase_head."):
            mod.weight.div_(float(mod.dw_gain))
        elif isinstance(mod, GainFarFourierPos2D):
            mod.amplitude_cos.div_(float(mod.amp_gain))
            mod.amplitude_sin.div_(float(mod.amp_gain))
        elif isinstance(mod, GainConv2d):
            mod.weight.div_(float(mod.w_gain))
        elif isinstance(mod, SpectralConv2d):
            u0 = float(_schatten8_conv_norm(mod.weight).item())
            rho0 = max(float(mod.spectral_rho), float(headroom) * u0)
            mod._bridge_rho0.fill_(rho0)
            mod._bridge_rho.fill_(rho0)
            mod.weight.copy_(_spectral_bound_weight_inv(mod.weight, rho0))
        elif isinstance(mod, SpectralLinear):
            u0 = float(_schatten8_linear_norm(mod.weight).item())
            rho0 = max(float(mod.spectral_rho), float(headroom) * u0)
            mod._bridge_rho0.fill_(rho0)
            mod._bridge_rho.fill_(rho0)
            mod.weight.copy_(_spectral_bound_linear_weight_inv(mod.weight, rho0))

    for gi, grp in enumerate(dst.groups):
        assert isinstance(grp, FlashRelayGroup)
        if grp.mid_conv is not None:
            grp._bridge_rms_m_mid.fill_(rms_m.get(f"groups.{gi}.mid_conv", 1.0))
        grp._bridge_rms_m_end.fill_(rms_m.get(f"groups.{gi}.conv", 1.0))
    for cname in ("cross_g0", "cross_g2", "cross_g4", "cross_g5"):
        getattr(dst, cname)._bridge_rms_m.fill_(rms_m.get(f"{cname}.conv_s", 1.0))
    dst._bridge_rms_m_g5_mid.fill_(rms_m.get("mid_conv_g5", 1.0))
    dst._bridge_rms_m_g5_end.fill_(rms_m.get("conv_g5", 1.0))
    dst._bridge_rms_m_after.fill_(rms_m.get("conv_after", 1.0))
    dst._bridge_rms_m_unpack.fill_(rms_m.get("tail_unpack", 1.0))
    dst._bridge_rms_m_side.fill_(rms_m.get("side_unpack", 1.0))

    # 6. Exact ATD inversion with scheduled temporary gate headroom when legacy |gate| >= 3
    _, _, sp, sr, ge = src.atd_g4.effective_params()
    dst.atd_g4.dict_key_init.copy_(src.atd_g4.dict_key_init)
    dst.atd_g4.dict_key_delta.copy_(src.atd_g4.dict_key_delta)
    dst.atd_g4.dict_val_init.copy_(src.atd_g4.dict_val_init)
    dst.atd_g4.dict_val_delta.copy_(src.atd_g4.dict_val_delta)
    dst.atd_g4.tau_pool_raw.copy_(
        torch.logit((sp.float() / float(dst.atd_g4.tau_max)).clamp(1e-6, 1.0 - 1e-6)) / float(dst.atd_g4.tau_gain)
    )
    dst.atd_g4.tau_read_raw.copy_(
        torch.logit((sr.float() / float(dst.atd_g4.tau_max)).clamp(1e-6, 1.0 - 1e-6)) / float(dst.atd_g4.tau_gain)
    )
    assert dst.atd_g4.gate_bound is not None
    gb_tgt = float(dst.atd_g4.gate_bound)
    gb0 = max(gb_tgt, float(headroom) * float(ge.float().abs().max().item()))
    dst.atd_g4._bridge_atd_gb0.fill_(gb0)
    dst.atd_g4._bridge_atd_gb.fill_(gb0)
    dst.atd_g4.gate.copy_(gb0 * torch.atanh((ge.float() / gb0).clamp(-0.9999, 0.9999)))

    # 7. Tail origin bias initialized to zero
    assert dst.tail_origin_bias is not None
    dst.tail_origin_bias.zero_()

    # 8. SideTappedPhaseHead: luma/chroma initialization + exact effective-kernel residual bridge
    ph_s = src.phase_head
    ph_d = dst.phase_head
    ph_d.side_tap.weight.copy_(ph_s.side_tap.weight)
    ph_d.side_tap.bias.copy_(ph_s.side_tap.bias)

    w_dw_old, b_dw_old = ph_s.effective_gate_dw()
    w_dw_old = w_dw_old.float()
    b_dw_old = b_dw_old.float()
    w_out_old, b_out_old = ph_s.effective_haar_out()
    w_out_old = w_out_old.float()
    b_out_old = b_out_old.float()

    w9 = ph_s.out_conv.weight.float().view(3, 3, 48, 3, 3)
    b9 = ph_s.out_conv.bias.float().view(3, 3)
    b_mat = ph_d._chroma_basis.float()
    basis = torch.cat((torch.ones(3, 1), b_mat), dim=1)
    basis_inv = torch.linalg.inv(basis)
    w_ycc = torch.einsum("mc,cbixy->mbixy", basis_inv, w9)
    b_ycc = torch.einsum("mc,cb->mb", basis_inv, b9)

    w_rgb_y = torch.einsum("cm,bixy->cbixy", basis[:, :1], w_ycc[0])
    w_rgb_c = torch.einsum("cm,mbixy->cbixy", basis[:, 1:], w_ycc[1:])
    e_y = w_rgb_y.pow(2).sum(dim=(0, 1, 3, 4))
    e_c = w_rgb_c.pow(2).sum(dim=(0, 1, 3, 4))

    c_idx = torch.topk(e_c - 0.1 * e_y, 8).indices.tolist()
    rem = sorted((i for i in range(48) if i not in c_idx), key=lambda i: float(e_y[i]), reverse=True)
    perm = rem[:32] + rem[32:] + c_idx
    perm_t = torch.tensor(perm, dtype=torch.long)
    perm96 = torch.cat((perm_t, perm_t + 48), dim=0)

    ph_d.in_conv.weight.copy_(ph_s.in_conv.weight[perm96])
    ph_d.in_conv.bias.copy_(ph_s.in_conv.bias[perm96])
    assert ph_d.gate_norm.weight is not None and ph_s.gate_norm.weight is not None
    ph_d.gate_norm.weight.copy_(
        _pos_bound_gain_inv(ph_s.gate_norm.weight[perm_t], hi=float(_GAIN_HI)).to(ph_d.gate_norm.weight.dtype)
    )
    assert ph_d.gate_norm.bias is not None and ph_s.gate_norm.bias is not None
    ph_d.gate_norm.bias.copy_(ph_s.gate_norm.bias[perm_t])

    w_dw_old_p = w_dw_old[perm_t]
    b_dw_old_p = b_dw_old[perm_t]
    w_out_old_p = w_out_old[:, perm_t]

    dw_gain = float(getattr(ph_d.gate_dw_luma, "dw_gain", 1.0))
    ph_d.gate_dw_luma.weight.copy_((w_dw_old_p[:32] / dw_gain).to(ph_d.gate_dw_luma.weight.dtype))
    assert ph_d.gate_dw_luma.bias is not None
    ph_d.gate_dw_luma.bias.copy_(b_dw_old_p[:32].to(ph_d.gate_dw_luma.bias.dtype))
    k_bin = ph_d._binom_k.float().view(1, 9)
    w_sm = w_dw_old_p[32:].view(16, 9)
    s_ls = (w_sm * k_bin).sum(dim=1) / k_bin.pow(2).sum()
    ph_d.gate_smooth_scale.copy_(s_ls.to(ph_d.gate_smooth_scale.dtype))
    ph_d.gate_smooth_bias.copy_(b_dw_old_p[32:].to(ph_d.gate_smooth_bias.dtype))

    ph_d.out_y.weight.copy_(w_ycc[0, :, perm_t[:32]].to(ph_d.out_y.weight.dtype))
    assert ph_d.out_y.bias is not None
    ph_d.out_y.bias.copy_(b_ycc[0].to(ph_d.out_y.bias.dtype))
    ph_d.out_cdc.weight.zero_()
    assert ph_d.out_cdc.bias is not None
    ph_d.out_cdc.bias.zero_()
    ph_d.out_cac.weight.copy_(w_ycc[1:, :, perm_t[40:]].reshape(6, 8, 3, 3).to(ph_d.out_cac.weight.dtype))
    assert ph_d.out_cac.bias is not None
    ph_d.out_cac.bias.copy_(b_ycc[1:].reshape(6).to(ph_d.out_cac.bias.dtype))

    ph_d._bridge_res_scale.fill_(0.0)
    w_dw_init, b_dw_init = ph_d.effective_gate_dw()
    w_out_init, b_out_init = ph_d.effective_haar_out()
    ph_d._bridge_dw_w.copy_(w_dw_old_p - w_dw_init.float())
    ph_d._bridge_dw_b.copy_(b_dw_old_p - b_dw_init.float())
    ph_d._bridge_out_w.copy_(w_out_old_p - w_out_init.float())
    ph_d._bridge_out_b.copy_(b_out_old - b_out_init.float())

    dst.set_legacy_bridge_progress(0.0)
    if ref_out is not None and min_step0_psnr_db is not None:
        dst_out = dst(check_x).float()
        mse = float((dst_out - ref_out).square().mean().item())
        psnr = 120.0 if mse <= 1e-16 else -10.0 * math.log10(mse)
        if not math.isfinite(psnr) or psnr < float(min_step0_psnr_db):
            raise ValueError(
                f"Migrated model failed step-0 FP32 parity check ({psnr:.2f} dB < {float(min_step0_psnr_db):.1f} dB); "
                "pass allow_clamp=True or min_step0_psnr_db=None to override."
            )
    return dst


# ---------------------------------------------------------------------------
# 10. Public Factory and Optional traiNNer Registration
# ---------------------------------------------------------------------------


def flashrelay(
    scale: int = 2,
    use_check: bool = False,
    arch_version: int | None = None,
    legacy_bridge: bool = False,
    legacy_bridge_iters: int = 0,
) -> FlashRelay:
    """FlashRelay x2 super-resolution model (C=128, 48 blocks, PU2 dual-origin trunk)."""
    return FlashRelay(
        scale=scale,
        use_check=use_check,
        arch_version=arch_version,
        legacy_bridge=legacy_bridge,
        legacy_bridge_iters=legacy_bridge_iters,
    )


try:
    from traiNNer.utils.registry import ARCH_REGISTRY
except ModuleNotFoundError as error:
    if error.name not in {"traiNNer", "traiNNer.utils", "traiNNer.utils.registry"}:
        raise
else:
    if not callable(getattr(ARCH_REGISTRY, "_obj_map", {}).get("flashrelay")):
        ARCH_REGISTRY.register(flashrelay)
