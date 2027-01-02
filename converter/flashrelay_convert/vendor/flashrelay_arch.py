"""FlashRelay 2x super-resolution for RGB tensors, with optional traiNNer registration.

Details uses W8 near attention, dense edge-enhanced group exits, six early
local branches and parallel high-resolution reconstruction.
Denoise adds an LR-guided luma readout to the same reconstruction.
Use from_state_dict for automatic revision checks and prepare_for_export on
an FP32 CPU eval model for a frozen copy. Save raw training weights only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import copy
from functools import partial
import math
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

# ---------------------------------------------------------------------------
# Selective Checkpointing
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Architecture Constants & Dual-Origin Grid Helpers
# ---------------------------------------------------------------------------
# Family, revision, near window, overlap window and exits, trunk width, RGB phases.
_LEGACY_DETAILS_SCHEMA = (-6, 4, 8, 0, 0, 128, 12)
_LEGACY_DENOISE_SCHEMA = (-6, 5, 8, 0, 0, 128, 12)
_DETAILS_SCHEMA = (-6, 6, 8, 0, 0, 128, 12)
_DENOISE_SCHEMA = (-6, 7, 8, 0, 0, 128, 12)
_HR27_UPGRADES = {
    _LEGACY_DETAILS_SCHEMA: _DETAILS_SCHEMA,
    _LEGACY_DENOISE_SCHEMA: _DENOISE_SCHEMA,
}
_LEGACY_UP_SHAPES = {
    "plus.up.0.weight": (32, 128, 3, 3),
    "plus.up.0.bias": (32,),
    **{f"plus.up.{i}.weight": (128, 32, 3, 3) for i in (2, 5)},
    **{f"plus.up.{i}.bias": (128,) for i in (2, 5)},
    **{f"plus.up.{i}.pa_conv.weight": (128, 128, 1, 1) for i in (3, 6)},
    **{f"plus.up.{i}.pa_conv.bias": (128,) for i in (3, 6)},
}
_RGB_MEAN = (0.4488, 0.4371, 0.4040)
_AMP_BOUND = 2.0
_SQRT_2 = math.sqrt(2.0)
_SQRT_7_8 = math.sqrt(7.0 / 8.0)
_SQRT_1_8 = math.sqrt(1.0 / 8.0)
_SLOW_GAIN = 4.0
_GAIN_LO = 0.1
_GAIN_HI = 2.5
_GAIN_SPAN = _GAIN_HI - _GAIN_LO
_GAIN_INV_SLOPE = 1.0 / 0.5625
_GAIN_BIAS = math.log(0.6)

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


def _ln_noaffine_fp32(x: Tensor) -> Tensor:
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x.float(), (x.shape[-1],), None, None, 1e-5)


# ---------------------------------------------------------------------------
# Tile-Routed Sparse Attention (Flash-IET)
# ---------------------------------------------------------------------------


def _iet_pad_to_16(h: int, w: int) -> tuple[int, int, int, int]:
    return 0, (16 - (h % 16)) % 16, 0, (16 - (w % 16)) % 16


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


class GainDWConv2d(nn.Conv2d):
    dw_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input, self.weight * self.dw_gain, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class GainConv2d(nn.Conv2d):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input, self.weight * self.w_gain, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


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


def normalize_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Strip compile/DDP wrapper prefixes (`_orig_mod.`, `module.`) from checkpoint keys."""
    out: dict[str, Any] = {}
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
        if key in out:
            raise ValueError(f"Duplicate parameter key after normalization: {key!r}.")
        out[key] = val
    return out


def _check_hr_layout(state_dict: Mapping[str, Any], prefix: str, marker: tuple[int, ...]) -> None:
    legacy = marker in _HR27_UPGRADES
    head = state_dict.get(prefix + "plus.hr.weight")
    if not isinstance(head, Tensor) or head.shape != (3, 48 if legacy else 16, 3, 3):
        raise ValueError("FlashRelay HR readout does not match the checkpoint schema.")
    up = {
        k[len(prefix):]: tuple(v.shape) if isinstance(v, Tensor) else None
        for k, v in state_dict.items() if k.startswith(prefix + "plus.up.")
    }
    if up != (_LEGACY_UP_SHAPES if legacy else {}):
        raise ValueError("FlashRelay upsampling branch does not match the checkpoint schema.")


def _upgrade_hr27(
    state_dict: dict[str, Tensor], prefix: str, marker: tuple[int, ...]
) -> dict[str, Tensor]:
    """Drop only the old body upsampler; the first 16 channels are projected detail."""
    if marker not in _HR27_UPGRADES:
        return state_dict
    mapped = {k: v for k, v in state_dict.items() if not k.startswith(prefix + "plus.up.")}
    key = prefix + "plus.hr.weight"
    mapped[key] = state_dict[key][:, :16].clone(memory_format=torch.contiguous_format)
    schema = prefix + "_flashrelay_schema"
    mapped[schema] = state_dict[schema].new_tensor(_HR27_UPGRADES[marker])
    return mapped


def resolve_checkpoint_schema(
    state_dict: Mapping[str, Any], *, prefix: str = ""
) -> tuple[str, bool, bool]:
    """Return the W8 family. Export-only weights are not training checkpoints."""
    raw = state_dict.get(prefix + "_flashrelay_schema")
    if isinstance(raw, Tensor) and raw.dtype == torch.int32 and raw.ndim == 1:
        marker = tuple(raw.tolist())
        if marker in (_DETAILS_SCHEMA, _DENOISE_SCHEMA) or marker in _HR27_UPGRADES:
            if any(k.startswith(prefix + "groups.") and ".six.ocab." in k for k in state_dict):
                raise ValueError("FlashRelay W8 cannot load OCAB weights.")
            for name in ("hr_refine.weight", "plus.group_gain", "plus.project.weight", "plus.hr.weight"):
                if prefix + name not in state_dict:
                    raise ValueError(f"FlashRelay W8 is missing reconstruction weight {name}.")
            _check_hr_layout(state_dict, prefix, marker)
            if marker in (_DENOISE_SCHEMA, _LEGACY_DENOISE_SCHEMA):
                strength = state_dict.get(prefix + "luma_guard.strength")
                if not isinstance(strength, Tensor) or strength.shape != (2,):
                    raise ValueError("FlashRelay Denoise requires both luma guard strengths.")
                return "flashrelay_denoise", False, False
            if any(k.startswith(prefix + "luma_guard.") for k in state_dict):
                raise ValueError("FlashRelay Details cannot load Denoise weights.")
            return "flashrelay_details", False, False
        if len(marker) == 3 and marker[0] == 12:
            raise ValueError("Legacy v4 Denoise weights require the pre-W8 Denoise implementation.")
    raise ValueError(
        f"Expected raw W8 Details {list(_DETAILS_SCHEMA)} or Denoise {list(_DENOISE_SCHEMA)} weights."
    )


class LumaGuard(nn.Module):
    """W8 reconstruction in 8-bit luma units; never mix the two opponent channels.

    The four subpixel residuals are compared at the same PU2 origin. The
    carrier estimate and the local grain estimate have separate confidences.
    Both come from the LR image, not from the possibly textured prediction.
    """

    def __init__(self) -> None:
        super().__init__()
        self.strength = nn.Parameter(torch.zeros(2))
        for n in (3, 5, 7, 9):
            taps = torch.tensor([math.comb(n - 1, i) for i in range(n)], dtype=torch.float32)
            self.register_buffer(f"b{n}", (taps / (1 << (n - 1))).view(1, 1, 1, n), persistent=False)

    @staticmethod
    def _pad(x: Tensor, r: int) -> Tensor:
        # REFLECT_101, including narrow crops where reflection_pad2d rejects r.
        h, w = x.shape[-2:]
        if min(h, w) > r and not torch.are_deterministic_algorithms_enabled():
            return F.pad(x, (r, r, r, r), mode="reflect")

        def axis(n: int) -> Tensor:
            j = torch.arange(-r, n + r, device=x.device).remainder(max(2 * n - 2, 1))
            return n - 1 - (j - (n - 1)).abs()

        return x.index_select(2, axis(h)).index_select(3, axis(w))

    @classmethod
    def _binomial(cls, x: Tensor, taps: Tensor, step: int = 1) -> Tensor:
        # Treat every plane independently. FP32 powers of two are exact here.
        t = taps.float()
        a = cls._pad(x, (t.shape[-1] // 2) * step).flatten(0, 1).unsqueeze(1)
        a = F.conv2d(a, t, dilation=(1, step))
        return F.conv2d(a, t.transpose(-1, -2), dilation=(step, 1)).reshape_as(x)

    @classmethod
    def _mean(cls, x: Tensor, k: int) -> Tensor:
        a = F.avg_pool2d(cls._pad(x, k // 2), (1, k), stride=1)
        return F.avg_pool2d(a, (k, 1), stride=1)

    @staticmethod
    def _luma(x: Tensor) -> Tensor:
        r, g, b = x.float().split(1, dim=1)
        return (0.299 * r + 0.587 * g + 0.114 * b) * 255.

    def _repetition(self, h: Tensor) -> tuple[Tensor, Tensor]:
        # Axes and diagonals guard PU2 content. Include off-axis repeats
        # for the grain check, or rotated dot screens can look random.
        band = h * torch.rsqrt(1. + h.square() / 81.)
        x = self._pad(band, 3)
        height, width = h.shape[-2:]

        def offset(y: int, x0: int) -> Tensor:
            return x[:, :, 3 + y : 3 + y + height, 3 + x0 : 3 + x0 + width]

        pairs = [band.square()]
        for r in (2, 3):
            for i, j in ((r, 0), (0, r), (r, r), (r, -r)):
                pairs.append(0.5 * band * (offset(i, j) + offset(-i, -j)))
        for a, b in ((2, 1), (3, 1), (3, 2)):
            for i, j in ((a, b), (b, a), (-a, b), (b, -a)):
                pairs.append(0.5 * band * (offset(i, j) + offset(-i, -j)))
        stats = self._mean(torch.cat(pairs, dim=1), 13)
        power, corr = stats[:, :1], stats[:, 1:].square()
        grid = corr[:, :8].mean(1, keepdim=True) / (power + 0.55).square()
        grain = corr.mean(1, keepdim=True) / (power + 0.23).square()
        return grid, grain

    def _guidance(self, a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Sobel structure tensor; coherent edges need less intervention.
        x = self._pad(a, 1)
        dx = (x[:, :, :, 2:] - x[:, :, :, :-2]) * 0.125
        dy = (x[:, :, 2:, :] - x[:, :, :-2, :]) * 0.125
        dx = dx[:, :, 2:] + 2 * dx[:, :, 1:-1] + dx[:, :, :-2]
        dy = dy[..., 2:] + 2 * dy[..., 1:-1] + dy[..., :-2]
        h = a - self._binomial(a, self.b3)
        carrier = self._binomial(h, self.b7, 2)
        stats = torch.cat((dx.square(), dy.square(), dx * dy, h.square(), carrier.square()), 1)
        xx, yy, xy, var, power = self._binomial(stats, self.b5).chunk(5, 1)
        edge = xx + yy
        direction = ((xx - yy).square() + 4 * xy.square()) / (edge + 2.25).square()
        # A repeating pattern already in LR is not evidence of a PU2 error.
        witness = power / (self._binomial(var, self.b5) + 0.18)
        ink = ((0.98 - 0.96 * witness) / 0.83).clamp(0, 1).square()
        repeat, detail = self._repetition(h)
        gate = torch.rsqrt((1 + ((edge + 0.06 * var) / 290).square()) * (1 + 0.8 * direction))
        gate = gate * ink / (1 + (repeat / 0.115).square())
        w = ((1 + ((edge + 0.05 * var) / 145).pow(1.5)) * (1 + direction)).reciprocal()
        # A sparse mark with little surrounding grain should survive.
        avg_abs, avg_sq = self._mean(torch.cat((h.abs(), h.square()), 1), 7).chunk(2, 1)
        density = ((avg_abs.square() / (avg_sq + 0.05) - 0.28) / 0.23).clamp(0, 1)
        # Sobel energy also rises under noise. Discount the noise floor
        # conservatively, while keeping a penalty for high-energy textures.
        excess = ((edge - 0.5 * var).clamp_min(0) + 0.13 * var) / (25 + 0.12 * var)
        grain = density / ((1 + excess.square()) * (1 + 1.35 * direction))
        grain = grain / (1 + (detail / 0.012).pow(3))
        return w.square(), gate, grain

    def forward(self, image: Tensor, raw: Tensor, base: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            w, gate, grain = self._guidance(self._luma(image))
            y = self._luma(raw)
            phases = F.pixel_unshuffle(y - self._luma(base), 2)
            signal = phases - self._binomial(phases.mean(1, keepdim=True), self.b3)
            w = w * torch.rsqrt(1. + signal.square().mean(1, keepdim=True) / 64.)
            stats = self._binomial(torch.cat((w, signal * w), 1), self.b9, 2)
            grid = F.pixel_shuffle(stats[:, 1:] / stats[:, :1].clamp_min(0.1), 2)
            gate, grain = F.interpolate(
                torch.cat((gate, grain), 1), scale_factor=2, mode="bilinear", align_corners=False
            ).chunk(2, 1)
            phase_gain, grain_gain = self.strength.float().tanh().unbind()
            clean = y - grid * gate * (1 + 0.125 * phase_gain)
            blend = grain * (0.84 + 0.16 * grain_gain)
            clean = clean + blend * (self._binomial(clean, self.b9) - clean)
            # Bound a shared RGB shift only in the direction of travel. A symmetric
            # bound leaves the dark half of a grid stuck near black (and vice versa).
            low = raw.amin(1, keepdim=True)
            high = 1 - raw.amax(1, keepdim=True)
            delta = ((clean - y) / 255.).clamp(min=-low, max=high)
            return raw + torch.where((low > 0) & (high > 0), delta, 0.)


_LEGACY_GAIN_SPAN = 1.5


_FP32_G0_BLOCKS: frozenset[int] = frozenset((0, 1, 2))


_FP32_G5_BLOCKS: frozenset[int] = frozenset((0,))


def _details_rms_cond_nhwc(x: Tensor, alpha: Tensor | None = None) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + a * mean(x^2)) in FP32 (NHWC)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=-1, keepdim=True)
        if alpha is not None:
            m2 = m2 * alpha.to(device=xf.device, dtype=torch.float32)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _details_qk_bound_norm(qkvg: Tensor, alpha: Tensor | None = None) -> Tensor:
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


def _details_pos_bound_gain(g: Tensor, hi: Tensor | None = None) -> Tensor:
    """Strictly positive smooth gain bound in (0.1, hi) with exact f(1)=1, f'(1)=1."""
    if hi is None:
        return _GAIN_LO + _GAIN_SPAN * torch.sigmoid(
            (g - 1.0) * _GAIN_INV_SLOPE + _GAIN_BIAS
        )
    hi_f = hi.to(device=g.device, dtype=torch.float32)
    span = hi_f - _GAIN_LO
    p = (1.0 - _GAIN_LO) / span
    bias = torch.log(p / (1.0 - p))
    inv_slope = 1.0 / (span * p * (1.0 - p))
    return _GAIN_LO + span * torch.sigmoid((g - 1.0) * inv_slope + bias)


def _details_apply_smooth_q_w32(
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


class DetailsLayerNorm32(nn.LayerNorm):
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


class DetailsStationaryFourierPos2D(nn.Module):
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
            a = (_AMP_BOUND * torch.tanh(self.amplitude_cos.float() / _AMP_BOUND))[
                :, None, :
            ]
            b = (_AMP_BOUND * torch.tanh(self.amplitude_sin.float() / _AMP_BOUND))[
                :, None, :
            ]
            qc = q_coords.to(device=device, dtype=torch.float32)
            pq_ph = torch.einsum("nd,hcd->hnc", qc, freq)
            cq, sq = pq_ph.cos(), pq_ph.sin()
            sc = math.sqrt(self.content)
            pq = torch.cat((a * cq + b * sq, a * sq - b * cq), dim=-1) * sc

            kc = k_coords.to(device=device, dtype=torch.float32)
            pk_ph = torch.einsum("nd,hcd->hnc", kc, freq)
            pk = torch.cat((pk_ph.cos(), pk_ph.sin()), dim=-1)
        return pq, pk

    def factors_rect(
        self, wh: int | None = None, ww: int | None = None
    ) -> tuple[Tensor, Tensor]:
        gh = self.wh if wh is None else wh
        gw = self.ww if ww is None else ww
        dev = self.frequency.device
        gy = torch.arange(gh, device=dev, dtype=torch.float32) - (gh - 1) * 0.5
        gx = torch.arange(gw, device=dev, dtype=torch.float32) - (gw - 1) * 0.5
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        coords = torch.stack((yy, xx), dim=-1).reshape(-1, 2)
        return self._eval(coords, coords)


class DetailsSpatialGatedFFN(nn.Module):
    """Spatial-gated feed-forward network with FP32 inner gate normalization and DW3x3."""

    def __init__(self, dim: int = 128, ffn_dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.fc1 = nn.Linear(dim, 2 * ffn_dim)
        self.norm_g = DetailsLayerNorm32(ffn_dim)
        self.dw = nn.Conv2d(ffn_dim, ffn_dim, 3, padding=1, groups=ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        a, g = F.gelu(self.fc1(x)).split((self.ffn_dim, self.ffn_dim), dim=-1)
        gn = self.norm_g(g).permute(0, 3, 1, 2)
        g = self.dw(gn).permute(0, 2, 3, 1)
        return self.fc2(a * g)


class DetailsBifocalBlock(nn.Module):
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
            raise ValueError(
                f"Unsupported DetailsBifocalBlock geometry dim={dim}, n_near={n_near}"
            )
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

        self.norm1 = DetailsLayerNorm32(dim)
        self.qkvg = nn.Linear(dim, 448)
        self.wn_gain: nn.Parameter | None = nn.Parameter(torch.ones(320))
        self.proj = nn.Linear(dim, dim)

        self.near_pos = DetailsStationaryFourierPos2D(
            n_near, 8, 8, rank=8, content=24, init_low_amp=0.42
        )
        if self.n_far > 0:
            self.far_pos: DetailsStationaryFourierPos2D | None = DetailsStationaryFourierPos2D(
                self.n_far,
                far_window,
                far_window,
                rank=8,
                content=24,
                init_low_amp=0.08,
            )
        else:
            self.far_pos = None

        self.norm2 = DetailsLayerNorm32(dim)
        self.ffn = DetailsSpatialGatedFFN(dim, ffn_dim)

    def effective_wn_gain(self) -> Tensor | None:
        if self.wn_gain is None:
            return None
        g = self.wn_gain.float()
        if self.bounded_wn:
            if self.pos_bound:
                return _details_pos_bound_gain(g, getattr(self, "_bridge_wn_hi", None))
            span = float(self.wn_span)
            return 1.0 + span * torch.tanh((g - 1.0) / span)
        wn_scale = float(getattr(self, "wn_scale", 1.0))
        return g * wn_scale if wn_scale != 1.0 else g

    def _normalized_weight(self) -> Tensor:
        w = self.qkvg.weight
        wf = w.float()
        g = self.effective_wn_gain()
        assert g is not None
        w_qk = wf[:192] * (
            g[:192] / torch.linalg.vector_norm(wf[:192], dim=1).clamp_min(1e-6)
        ).unsqueeze(1)
        w_gate = wf[320:448] * (
            g[192:320]
            / torch.linalg.vector_norm(wf[320:448], dim=1).clamp_min(1e-6)
        ).unsqueeze(1)
        return torch.cat((w_qk, wf[192:320], w_gate), dim=0).to(w.dtype)

    def _project_qkvg(self, y: Tensor) -> Tensor:
        if self.wn_gain is None:
            qkvg = self.qkvg(y)
        else:
            qkvg = F.linear(y, self._normalized_weight(), self.qkvg.bias)
        return (
            _details_qk_bound_norm(qkvg, getattr(self, "_bridge_qk_a", None))
            if self.qk_norm
            else qkvg
        )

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

    def _attend_near(
        self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int
    ) -> Tensor:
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

        q_w = (
            q_c.view(bsz, nh, 8, nw, 8, nn_h, 24)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nn_h, 64, 24)
        )
        k_w = (
            k_c.view(bsz, nh, 8, nw, 8, nn_h, 24)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nn_h, 64, 24)
        )
        v_w = (
            v.view(bsz, nh, 8, nw, 8, nn_h, 32)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nn_h, 64, 32)
        )

        pq, pk = self.near_pos.factors_rect(8, 8)
        pq = pq.to(q_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        pk = pk.to(k_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        out = self.attention(
            torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w
        )
        out = (
            out.view(bsz, nh, nw, nn_h, 8, 8, 32)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(bsz, hp, wp, nn_h * 32)
        )
        if pt or pb or pl or pr:
            out = out[:, pt : pt + h, pl : pl + w, :]
        return out

    def _attend_far(
        self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int
    ) -> Tensor:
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

        q_w = (
            q_c.view(bsz, nh, 32, nw, 32, nf_h, 24)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nf_h, 1024, 24)
        )
        k_w = (
            k_c.view(bsz, nh, 32, nw, 32, nf_h, 24)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nf_h, 1024, 24)
        )
        v_w = (
            v.view(bsz, nh, 32, nw, 32, nf_h, 32)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nf_h, 1024, 32)
        )

        assert self.far_pos is not None
        pq, pk = self.far_pos.factors_rect(32, 32)
        pq = pq.to(q_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        pk = pk.to(k_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        out = self.attention(
            torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w
        )
        out = (
            out.view(bsz, nh, nw, nf_h, 32, 32, 32)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(bsz, hp, wp, nf_h * 32)
        )
        if pt or pb or pl or pr:
            out = out[:, pt : pt + h, pl : pl + w, :]
        return out

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[1], x.shape[2]
        y = self.norm1(x)
        qkvg = self._project_qkvg(y)
        if self.smooth_q_gate is not None and self.smooth_q_far_head is not None:
            qkvg = _details_apply_smooth_q_w32(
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


def _details_fourier_local_and_axis(
    far_pos: DetailsStationaryFourierPos2D, max_th: int, max_tw: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute intra-tile Fourier factors and per-axis tile-displacement rotation tables."""
    dev = far_pos.frequency.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        freq = far_pos.frequency.float()
        amp_bound = float(_AMP_BOUND)
        a_raw = far_pos.amplitude_cos.float()
        b_raw = far_pos.amplitude_sin.float()
        if isinstance(far_pos, DetailsGainFarFourierPos2D):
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

        dy_vals = (
            torch.arange(-(max_th - 1), max_th, device=dev, dtype=torch.float32) * 16.0
        )
        dx_vals = (
            torch.arange(-(max_tw - 1), max_tw, device=dev, dtype=torch.float32) * 16.0
        )
        phy = dy_vals[None, :, None] * freq[:, None, :, 0]
        phx = dx_vals[None, :, None] * freq[:, None, :, 1]
        return pq_loc, pk_loc, phy.cos(), phy.sin(), phx.cos(), phx.sin()


def _details_get_seed_offsets(dev: torch.device) -> Tensor:
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    t = _SEED_OFFSETS_CACHE.get(dev)
    if t is None:
        t = torch.tensor(_SEED_OFFSETS, device=dev, dtype=torch.long)
        _SEED_OFFSETS_CACHE[dev] = t
    return t


@torch.no_grad()
def _details_route_seed_tiles(
    dq: Tensor, dk: Tensor, th: int, tw: int, *, exact_ties: bool = False
) -> Tensor:
    bsz, nf, nt, _ = dq.shape
    dev = dq.device
    q_idx = torch.arange(nt, device=dev, dtype=torch.long)
    qy = (q_idx // tw).unsqueeze(-1)
    qx = (q_idx % tw).unsqueeze(-1)
    offs = _details_get_seed_offsets(dev)
    cy = qy + offs[:, 0].unsqueeze(0)
    cx = qx + offs[:, 1].unsqueeze(0)
    in_bounds = (cy >= 0) & (cy < th) & (cx >= 0) & (cx < tw)
    cids = torch.where(
        in_bounds, cy * tw + cx, cy.clamp(0, th - 1) * tw + cx.clamp(0, tw - 1)
    )
    cand_ids = cids.view(1, 1, nt, 16).expand(bsz, nf, nt, 16)
    return _select_top3_lex(
        dq, dk, cand_ids, tw, _SEED_LOC_LAMBDA, exact_ties=exact_ties
    )


def _details_attend_far_iet(
    blk: DetailsBifocalBlock,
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

    q_t = (
        q_c.view(bsz, th, 16, tw, 16, nf, 24)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 24)
    )
    k_t = (
        k_c.view(bsz, th, 16, tw, 16, nf, 24)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 24)
    )
    v_t = (
        v.view(bsz, th, 16, tw, 16, nf, 32)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 32)
    )

    if role == "reuse":
        assert reuse_ids is not None
        tile_ids = reuse_ids
    else:
        dq, dk = _pool_tile_descriptors(q_t, k_t)
        if role == "seed":
            tile_ids = _details_route_seed_tiles(dq, dk, th, tw, exact_ties=blk.training)
        elif role == "explore":
            assert seed_state is not None
            tile_ids = _route_explore_tiles(
                dq, dk, seed_state[0], seed_state[1], tw, exact_ties=blk.training
            )
        else:
            raise ValueError(f"Unknown Flash-IET role: {role}")

    bn = bsz * nf
    flat_ids = tile_ids.reshape(bn, nt * 4)
    k_sel = torch.gather(
        k_t.reshape(bn, nt, 256 * 24),
        1,
        flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24),
    ).reshape(bsz, nf, nt, 4, 256, 24)
    v_sel = torch.gather(
        v_t.reshape(bn, nt, 256 * 32),
        1,
        flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 32),
    ).reshape(bsz, nf, nt, 4, 256, 32)

    assert blk.far_pos is not None
    pq_loc, pk_loc, cy, sy, cx, sx = _details_fourier_local_and_axis(blk.far_pos, th, tw)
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
        with (
            torch.autocast(device_type=q_full.device.type, enabled=False)
            if stable
            else nullcontext()
        ):
            keys = k_full.squeeze(1)
            if stable:
                # Use one offset across all four donors to preserve their relative scores.
                keys = keys.float()
                keys = keys - keys.mean(dim=1, keepdim=True)
            masses = _compute_tile_masses(
                q_full.squeeze(1), keys.view(bn * nt, 4, 256, 32), blk.scale
            ).reshape(bsz, nf, nt, 4)
        out_seed_state = (tile_ids, masses)

    out = (
        out.view(bsz, nf, th, tw, 16, 16, 32)
        .permute(0, 2, 4, 3, 5, 1, 6)
        .reshape(bsz, hp, wp, nf * 32)
    )
    if pt or pb or pl or pr:
        out = out[:, pt : pt + h, pl : pl + w, :]
    return out, out_seed_state, tile_ids


def _details_run_iet_block(
    blk: DetailsBifocalBlock,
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
    o_far, out_seed_state, out_ids = _details_attend_far_iet(
        blk, q_f, k_f, v_f, h, w, role=role, seed_state=seed_state, reuse_ids=reuse_ids
    )
    z = x + blk.proj(torch.cat((o_near, o_far), dim=-1) * torch.sigmoid(gate))
    return z + blk.ffn(blk.norm2(z)), out_seed_state, out_ids


def _details_run_iet_block_reuse_only(blk: DetailsBifocalBlock, x: Tensor, tile_ids: Tensor) -> Tensor:
    out, _, _ = _details_run_iet_block(blk, x, "reuse", None, tile_ids)
    return out


@torch.no_grad()
def _details_route_iet_no_grad(
    blk: DetailsBifocalBlock,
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

    q_t = (
        q_c.view(bsz, th, 16, tw, 16, nf, 24)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 24)
    )
    k_t = (
        k_c.view(bsz, th, 16, tw, 16, nf, 24)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 24)
    )
    dq, dk = _pool_tile_descriptors(q_t, k_t)

    if role == "seed":
        tile_ids = _details_route_seed_tiles(dq, dk, th, tw, exact_ties=blk.training)
        bn = bsz * nf
        flat_ids = tile_ids.reshape(bn, nt * 4)
        k_sel = torch.gather(
            k_t.reshape(bn, nt, 256 * 24),
            1,
            flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24),
        ).reshape(bsz, nf, nt, 4, 256, 24)
        assert blk.far_pos is not None
        pq_loc, pk_loc, cy, sy, cx, sx = _details_fourier_local_and_axis(blk.far_pos, th, tw)
        pq_exp = pq_loc.to(q_t.dtype).view(1, nf, 1, 256, 8).expand(bsz, nf, nt, 256, 8)
        pk_rot = _rotate_pk_tiles(pk_loc, cy, sy, cx, sx, tile_ids, th, tw).to(
            k_sel.dtype
        )
        q_full = torch.cat((q_t, pq_exp), dim=-1).reshape(bn * nt, 256, 32)
        k_full = torch.cat((k_sel, pk_rot), dim=-1).reshape(bn * nt, 1024, 32)
        with torch.autocast(device_type=q_full.device.type, enabled=False):
            keys = k_full.float()
            keys = keys - keys.mean(dim=1, keepdim=True)
            masses = _compute_tile_masses(
                q_full.float(), keys.view(bn * nt, 4, 256, 32), blk.scale
            ).reshape(bsz, nf, nt, 4)
        return (tile_ids, masses), tile_ids
    if role == "explore":
        assert seed_state is not None
        tile_ids = _route_explore_tiles(
            dq, dk, seed_state[0], seed_state[1], tw, exact_ties=blk.training
        )
        return seed_state, tile_ids
    raise ValueError(f"Unknown Flash-IET role: {role}")


def _details_run_iet_block_ckpt(
    blk: DetailsBifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    if role == "reuse":
        assert reuse_ids is not None
        return (
            _run_selective_ckpt(partial(_details_run_iet_block_reuse_only, blk), x, reuse_ids),
            seed_state,
            reuse_ids,
        )
    out_seed_state, tile_ids = _details_route_iet_no_grad(blk, x, role, seed_state)
    out = _run_selective_ckpt(partial(_details_run_iet_block_reuse_only, blk), x, tile_ids)
    return out, out_seed_state, tile_ids


class DetailsGroup(nn.Module):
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
        blocks: list[DetailsBifocalBlock] = []
        for idx, (n_near, near_shift, far_shift) in enumerate(block_specs):
            far_window = 64 if idx in self.iet_roles else 32
            blocks.append(
                DetailsBifocalBlock(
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
        self.mid_conv: nn.Conv2d | None = (
            nn.Conv2d(dim, dim, 3, padding=1) if mid_conv else None
        )
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(
        self,
        x: Tensor,
        use_check: bool = False,
        *,
        fp32_blocks: frozenset[int] = frozenset(),
        fp32_conv: bool = False,
        lowp_dtype: torch.dtype | None = None,
        local: nn.ModuleList | None = None,
        local_start: int = 0,
    ) -> Tensor:
        seed_state: tuple[Tensor, Tensor] | None = None
        reuse_ids: Tensor | None = None
        reads = []
        for i, blk in enumerate(self.blocks):
            block_input = x
            role = self.iet_roles.get(i, "std")
            if i in fp32_blocks:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    xf = x.float()
                    if role != "std" and isinstance(blk, DetailsBifocalBlock):
                        if use_check:
                            x, seed_state, cur_ids = _details_run_iet_block_ckpt(
                                blk, xf, role, seed_state, reuse_ids
                            )
                        else:
                            x, seed_state, cur_ids = _details_run_iet_block(
                                blk, xf, role, seed_state, reuse_ids
                            )
                        if role in ("seed", "explore"):
                            reuse_ids = cur_ids
                    else:
                        x = _run_selective_ckpt(blk, xf) if use_check else blk(xf)
            else:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                if role != "std" and isinstance(blk, DetailsBifocalBlock):
                    if use_check:
                        x, seed_state, cur_ids = _details_run_iet_block_ckpt(
                            blk, x, role, seed_state, reuse_ids
                        )
                    else:
                        x, seed_state, cur_ids = _details_run_iet_block(
                            blk, x, role, seed_state, reuse_ids
                        )
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    x = _run_selective_ckpt(blk, x) if use_check else blk(x)
            if local is not None and i in (0, 2, 4):
                branch = local[local_start + i // 2]
                if i in fp32_blocks:
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        detail = branch(block_input.float())
                else:
                    detail = branch(block_input)
                x = x + detail.to(x.dtype)
            reads.append(x)
            if self.mid_conv is not None and i + 1 == self.mid_idx:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                xc = (
                    _details_rms_cond_nhwc(x, getattr(self, "_bridge_rms_a_mid", None))
                    if self.rms_cond
                    else x
                )
                x = x + self.mid_conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if fp32_conv:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                return self.six(
                    [tap.float() for tap in reads],
                    x.float(),
                    use_check=use_check,
                )
        if lowp_dtype is not None:
            x = x.to(lowp_dtype)
            reads = [tap.to(lowp_dtype) for tap in reads]
        return self.six(reads, x, use_check=use_check)


class DetailsPhaseCrossing(nn.Module):
    """Project (0,0) trunk features onto the (1,1) auxiliary grid and apply a 3x3 update."""

    def __init__(self, dim: int = 128, rms_cond: bool = False) -> None:
        super().__init__()
        self.rms_cond = bool(rms_cond)
        self.norm_x = DetailsLayerNorm32(dim)
        self.proj_x = nn.Linear(dim, dim)
        self.conv_s = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, s: Tensor, x_primary: Tensor) -> Tensor:
        j_nchw = self.proj_x(self.norm_x(x_primary)).permute(0, 3, 1, 2)
        j_lr = F.pixel_shuffle(j_nchw, 2)
        j_11 = _pack_origin11_nchw(j_lr).permute(0, 2, 3, 1)
        b_s = s + j_11
        g_s = F.gelu(b_s)
        if self.rms_cond:
            g_s = _details_rms_cond_nhwc(g_s, getattr(self, "_bridge_rms_a", None))
        return b_s + self.conv_s(g_s.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class DetailsRegionalFlashATD(nn.Module):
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
        self.gate_bound: float | None = (
            None if gate_bound is None else float(gate_bound)
        )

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
        if (
            self.gate_gain != 1.0
            or self.gate_bound is not None
            or bridge_gb is not None
        ):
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

            x_t = (
                xf.view(bsz, th, 32, tw, 32, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, th, tw, 1024, c)
            )
            xh_t = (
                x_hat.view(bsz, th, 32, tw, 32, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, th, tw, 1024, c)
            )

            cos_sim = torch.matmul(xh_t, dk_hat.t())
            w_pool = torch.exp(s_pool * (cos_sim - 1.0))
            num = torch.matmul(w_pool.transpose(-1, -2), x_t)
            den = w_pool.sum(dim=-2)

            num_2d = num.reshape(bsz, th, tw, self.n_slots * c).permute(0, 3, 1, 2)
            den_2d = den.permute(0, 3, 1, 2)
            num_reg = F.avg_pool2d(
                num_2d, kernel_size=3, stride=1, padding=1, divisor_override=1
            )
            den_reg = F.avg_pool2d(
                den_2d, kernel_size=3, stride=1, padding=1, divisor_override=1
            )
            num_reg = num_reg.permute(0, 2, 3, 1).reshape(bsz, th, tw, self.n_slots, c)
            den_reg = den_reg.permute(0, 2, 3, 1).unsqueeze(-1)
            atoms = num_reg / den_reg.clamp_min(1e-6) + dv.view(
                1, 1, 1, self.n_slots, c
            )

            w_read = torch.exp(s_read * (cos_sim - 1.0))
            w_read = w_read / w_read.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            y = x_t + torch.matmul(w_read, atoms) * g_eff.view(1, 1, 1, 1, c)
            y = (
                y.view(bsz, th, tw, 32, 32, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, hp, wp, c)
            )
            if pb or pr:
                y = y[:, :h, :w, :]
        return y.to(x.dtype)


class DetailsSideTappedPhaseHead(nn.Module):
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
        self.gate_norm = DetailsLayerNorm32(hid)
        if self.split_chroma:
            if hid != 48:
                raise ValueError(
                    f"split_chroma DetailsSideTappedPhaseHead expects hid=48, got {hid}"
                )
            self.gate_dw_luma = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.gate_smooth_scale = nn.Parameter(torch.ones(16))
            self.gate_smooth_bias = nn.Parameter(torch.zeros(16))
            self.out_y = nn.Conv2d(32, 3, 3, padding=1)
            self.out_cdc = nn.Conv2d(8, 2, 1, bias=True)
            self.out_cac = nn.Conv2d(8, 6, 3, padding=1)
            binom = torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
            ) * (1.0 / 16.0)
            haar_inv = (
                torch.tensor(
                    [
                        [1.0, 1.0, 1.0],
                        [-1.0, 1.0, -1.0],
                        [1.0, -1.0, -1.0],
                        [-1.0, -1.0, 1.0],
                    ],
                    dtype=torch.float32,
                )
                * 0.5
            )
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
        w_luma = (
            self.gate_dw_luma.weight.float() * g
            if g != 1.0
            else self.gate_dw_luma.weight.float()
        )
        w_smooth = self.gate_smooth_scale.float().view(16, 1, 1, 1) * self._binom_k.to(
            device=self.gate_smooth_scale.device, dtype=torch.float32
        )
        assert self.gate_dw_luma.bias is not None
        w_dw = torch.cat((w_luma, w_smooth), dim=0)
        b_dw = torch.cat(
            (self.gate_dw_luma.bias.float(), self.gate_smooth_bias.float()), dim=0
        )
        res_scale = getattr(self, "_bridge_res_scale", None)
        if res_scale is not None:
            rs = res_scale.to(device=w_dw.device, dtype=torch.float32)
            w_dw = w_dw + rs * self._bridge_dw_w.to(
                device=w_dw.device, dtype=torch.float32
            )
            b_dw = b_dw + rs * self._bridge_dw_b.to(
                device=b_dw.device, dtype=torch.float32
            )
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
            w_y_rgb = (
                torch.einsum("pb,bikj->pikj", h_inv, wy)
                .unsqueeze(0)
                .expand(3, 4, 32, 3, 3)
            )
            b_y_rgb = (h_inv @ by).unsqueeze(0).expand(3, 4)

            wdc = self.out_cdc.weight.float() * k_bin
            assert self.out_cdc.bias is not None
            bdc = self.out_cdc.bias.float()
            w_cdc_rgb = (
                torch.einsum("cj,jikx->cikx", b_mat, wdc)
                .unsqueeze(1)
                .expand(3, 4, 8, 3, 3)
            )
            b_cdc_rgb = (b_mat @ bdc).unsqueeze(1).expand(3, 4)

            wac = self.out_cac.weight.float().view(2, 3, 8, 3, 3)
            assert self.out_cac.bias is not None
            bac = self.out_cac.bias.float().view(2, 3)
            w_cac_rgb = torch.einsum("cj,pb,jbikx->cpikx", b_mat, h_inv, wac)
            b_cac_rgb = torch.einsum("cj,pb,jb->cp", b_mat, h_inv, bac)

            w12 = torch.cat((w_y_rgb, w_cdc_rgb, w_cac_rgb), dim=2).reshape(
                12, 48, 3, 3
            )
            b12 = (b_y_rgb + b_cdc_rgb + b_cac_rgb).reshape(12)
            res_scale = getattr(self, "_bridge_res_scale", None)
            if res_scale is not None:
                rs = res_scale.to(device=w12.device, dtype=torch.float32)
                w12 = w12 + rs * self._bridge_out_w.to(
                    device=w12.device, dtype=torch.float32
                )
                b12 = b12 + rs * self._bridge_out_b.to(
                    device=b12.device, dtype=torch.float32
                )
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
            F.conv2d(
                b_ln,
                w_dw.to(b_ln.dtype),
                b_dw.to(b_ln.dtype),
                padding=1,
                groups=self.hid,
            )
        )
        w12, b12 = self.effective_haar_out()
        return F.conv2d(v, w12.to(v.dtype), b12.to(v.dtype), padding=1)


class GainLinear(nn.Linear):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight * self.w_gain, self.bias)


class GainLayerNorm32(DetailsLayerNorm32):
    w_gain: float = _SLOW_GAIN

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(
                x.float(),
                self.normalized_shape,
                (self.weight.float() * self.w_gain)
                if self.weight is not None
                else None,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )
        return y.to(x.dtype)


class GainBifocalBlock(DetailsBifocalBlock):
    wn_scale: float = _SLOW_GAIN


class DetailsGainFarFourierPos2D(DetailsStationaryFourierPos2D):
    amp_gain: float = _SLOW_GAIN

    def _eval(self, q_coords: Tensor, k_coords: Tensor) -> tuple[Tensor, Tensor]:
        device = self.frequency.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            freq = self.frequency.float()
            a = (
                _AMP_BOUND
                * torch.tanh((self.amplitude_cos.float() * self.amp_gain) / _AMP_BOUND)
            )[:, None, :]
            b = (
                _AMP_BOUND
                * torch.tanh((self.amplitude_sin.float() * self.amp_gain) / _AMP_BOUND)
            )[:, None, :]
            qc = q_coords.to(device=device, dtype=torch.float32)
            pq_ph = torch.einsum("nd,hcd->hnc", qc, freq)
            cq, sq = pq_ph.cos(), pq_ph.sin()
            sc = math.sqrt(self.content)
            pq = torch.cat((a * cq + b * sq, a * sq - b * cq), dim=-1) * sc

            kc = k_coords.to(device=device, dtype=torch.float32)
            pk_ph = torch.einsum("nd,hcd->hnc", kc, freq)
            pk = torch.cat((pk_ph.cos(), pk_ph.sin()), dim=-1)
        return pq, pk


def _apply_slow_gains(
    model: nn.Module, gain: float = _SLOW_GAIN, *, scale_weights: bool = True
) -> dict[str, int]:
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
        if isinstance(mod, DetailsBifocalBlock) and not isinstance(mod, GainBifocalBlock):
            if mod.wn_gain is not None:
                if scale_weights:
                    with torch.no_grad():
                        mod.wn_gain.data.div_(gain)
                mod.__class__ = GainBifocalBlock
                mod.wn_scale = float(gain)
                counts["wn_gain"] += 1
            if mod.far_pos is not None and not isinstance(
                mod.far_pos, DetailsGainFarFourierPos2D
            ):
                if scale_weights:
                    with torch.no_grad():
                        mod.far_pos.amplitude_cos.data.div_(gain)
                        mod.far_pos.amplitude_sin.data.div_(gain)
                mod.far_pos.__class__ = DetailsGainFarFourierPos2D
                mod.far_pos.amp_gain = float(gain)
                counts["far_pos_amp"] += 1
        elif (
            isinstance(mod, DetailsLayerNorm32)
            and not isinstance(mod, GainLayerNorm32)
            and mod.weight is not None
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainLayerNorm32
            mod.w_gain = float(gain)
            counts["ln_weight"] += 1
        elif (
            leaf in ("stem_full", "tail_mix")
            and isinstance(mod, nn.Conv2d)
            and not isinstance(mod, GainConv2d)
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainConv2d
            mod.w_gain = float(gain)
            counts["boundary"] += 1
        elif (
            leaf == "chart_e"
            and isinstance(mod, nn.Linear)
            and not isinstance(mod, GainLinear)
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainLinear
            mod.w_gain = float(gain)
            counts["boundary"] += 1
    return counts


class _EDBBSeqConv3x3(nn.Module):
    """Sequential 1x1 -> 3x3 branch used by EDBB."""

    def __init__(
        self,
        seq_type: str,
        dim: int,
        depth_multiplier: float = 1.0,
   ) -> None:
        super().__init__()
        self.seq_type = seq_type
        self.dim = dim

        if seq_type == "conv1x1-conv3x3":
            self.mid_dim = int(dim * depth_multiplier)
            conv0 = nn.Conv2d(dim, self.mid_dim, 1, bias=True)
            self.k0 = conv0.weight
            self.b0 = conv0.bias
            conv1 = nn.Conv2d(self.mid_dim, dim, 3, bias=True)
            self.k1 = conv1.weight
            self.b1 = conv1.bias
        elif seq_type in ("conv1x1-sobelx", "conv1x1-sobely", "conv1x1-laplacian"):
            conv0 = nn.Conv2d(dim, dim, 1, bias=True)
            self.k0 = conv0.weight
            self.b0 = conv0.bias
            self.scale = nn.Parameter(torch.randn(dim, 1, 1, 1) * 1e-3)
            self.bias = nn.Parameter(torch.randn(dim) * 1e-3)

            mask = torch.zeros(dim, 1, 3, 3)
            if seq_type == "conv1x1-sobelx":
                kernel = torch.tensor(
                    [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                    dtype=torch.float32,
               )
            elif seq_type == "conv1x1-sobely":
                kernel = torch.tensor(
                    [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
                    dtype=torch.float32,
               )
            else:
                kernel = torch.tensor(
                    [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                    dtype=torch.float32,
               )
            for i in range(dim):
                mask[i, 0] = kernel
            self.register_buffer("mask", mask)
        else:
            raise ValueError(f"Unsupported seq_type: {seq_type}")


class EDBBConvBlock(nn.Module):
    """Edge-Enhanced Diverse Branch Block."""

    def __init__(
        self,
        dim: int,
        depth_multiplier: float = 1.0,
   ) -> None:
        super().__init__()
        self.dim = dim
        self.use_train_reparam = True

        self.conv3x3 = nn.Conv2d(dim, dim, 3, 1, 1, bias=True)
        self.conv1x1 = nn.Conv2d(dim, dim, 1, 1, 0, bias=True)
        self.conv1x1_3x3 = _EDBBSeqConv3x3("conv1x1-conv3x3", dim, depth_multiplier)
        self.conv1x1_sbx = _EDBBSeqConv3x3("conv1x1-sobelx", dim)
        self.conv1x1_sby = _EDBBSeqConv3x3("conv1x1-sobely", dim)
        self.conv1x1_lpl = _EDBBSeqConv3x3("conv1x1-laplacian", dim)

        # Keep this three-dimensional so ``model.to(memory_format=...)`` does
        # not rewrite its strides.  The view below then matches the contiguous
        # identity tensor formerly created inside every training forward.
        identity_weight = torch.zeros(dim, dim, 9)
        channel_index = torch.arange(dim)
        identity_weight[channel_index, channel_index, 4] = 1.0
        self.register_buffer(
            "identity_weight",
            identity_weight,
            persistent=False,
       )
        for branch in (self.conv1x1_sbx, self.conv1x1_sby, self.conv1x1_lpl):
            # The derivative stencils have zero sum, including at bias-padded edges.
            del branch.b0
            branch.register_buffer("b0", torch.zeros(dim), persistent=False)
        self._is_folded = False
        self._folded_conv = None

    def _seq3x3_rep_params_vectorized(self) -> tuple[torch.Tensor, torch.Tensor]:
        branch = self.conv1x1_3x3
        k0 = branch.k0.squeeze(-1).squeeze(-1)
        k1 = branch.k1
        rep_kernel = torch.einsum("omxy,mi->oixy", k1, k0)
        rep_bias = torch.einsum("omxy,m->o", k1, branch.b0) + branch.b1
        return rep_kernel, rep_bias

    @staticmethod
    def _edge_rep_params_vectorized(branch: _EDBBSeqConv3x3) -> tuple[torch.Tensor, torch.Tensor]:
        edge_kernel = branch.scale * branch.mask.to(
            device=branch.scale.device,
            dtype=branch.scale.dtype,
       )
        rep_kernel = branch.k0 * edge_kernel
        rep_bias = branch.bias
        return rep_kernel, rep_bias


class PixelAttention(nn.Module):
    """Pixel Attention for enhanced upsampling.

    Generates per-pixel attention weights to refine features
    before PixelShuffle.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.pa_conv = nn.Conv2d(dim, dim, 1, 1, 0, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.sigmoid(self.pa_conv(x))
        return x * attn


class _EDBBDenseBranch(nn.Module):
    """Independent gain-2 1x1 -> 3x3 -> 1x1 factors, never applied to images."""

    def __init__(self, ci: int, co: int, *, bias: bool, factory: dict) -> None:
        super().__init__()
        self.expand = nn.Conv2d(ci, 2 * ci, 1, bias=bias, **factory)
        self.spatial = nn.Conv2d(2 * ci, 2 * co, 3, bias=bias, **factory)
        self.reduce = nn.Conv2d(2 * co, co, 1, bias=bias, **factory)

    def equivalent_kernel(
        self, dtype: torch.dtype
   ) -> tuple[Tensor, Tensor | None]:
        expand = self.expand.weight[:, :, 0, 0].to(dtype)
        spatial = self.spatial.weight.to(dtype)
        reduce = self.reduce.weight[:, :, 0, 0].to(dtype)
        projected_spatial = torch.einsum("om,mixy->oixy", reduce, spatial)
        kernel = torch.einsum("omxy,mi->oixy", projected_spatial, expand)

        bias = None
        if self.expand.bias is not None:
            spatial_bias = torch.matmul(
                spatial.sum((-2, -1)), self.expand.bias.to(dtype)

            ) + self.spatial.bias.to(dtype)
            bias = torch.matmul(reduce, spatial_bias) + self.reduce.bias.to(dtype)
        return kernel, bias


class _EDBBPointwiseBranch(nn.Module):
    """Gain-2 pointwise factors; their effective kernel remains 1x1."""

    def __init__(self, ci: int, co: int, *, bias: bool, factory: dict) -> None:
        super().__init__()
        self.expand = nn.Conv2d(ci, 2 * ci, 1, bias=bias, **factory)
        self.reduce = nn.Conv2d(2 * ci, co, 1, bias=bias, **factory)

    def equivalent_kernel(
        self, dtype: torch.dtype
   ) -> tuple[Tensor, Tensor | None]:
        reduce = self.reduce.weight[:, :, 0, 0].to(dtype)
        kernel = torch.matmul(
            reduce, self.expand.weight[:, :, 0, 0].to(dtype)
       )[:, :, None, None]
        bias = None
        if self.expand.bias is not None:
            bias = torch.matmul(reduce, self.expand.bias.to(dtype)) + self.reduce.bias.to(dtype)
        return kernel, bias


class _EDBBEdgeBranch(nn.Module):
    """Expanded pointwise -> scaled depthwise edge filter -> output projection."""

    def __init__(
        self, ci: int, co: int, mask: Tensor, *, bias: bool, factory: dict
   ) -> None:
        super().__init__()
        # A projection bias cancels against the zero-sum bias-padded filter.
        self.project = nn.Conv2d(ci, 2 * co, 1, bias=False, **factory)
        self.scale = nn.Parameter(torch.zeros(2 * co, 1, 1, 1, **factory))
        self.bias = nn.Parameter(torch.zeros(2 * co, **factory)) if bias else None
        self.reduce = nn.Conv2d(2 * co, co, 1, bias=bias, **factory)
        self.register_buffer("mask", mask.reshape(1, 1, 3, 3), persistent=False)

    def equivalent_kernel(
        self, dtype: torch.dtype
   ) -> tuple[Tensor, Tensor | None]:
        reduce = self.reduce.weight[:, :, 0, 0].to(dtype)
        channels = self.project.weight.to(dtype) * self.scale.to(dtype)
        mask = self.mask.to(dtype)
        kernel = torch.einsum("om,mixy->oixy", reduce, channels * mask)
        bias = None
        if self.bias is not None:
            bias = torch.matmul(reduce, self.bias.to(dtype)) + self.reduce.bias.to(dtype)
        return kernel, bias


class EDBBReparamConv3x3(nn.Module):
    """Compose dense, pointwise, edge and identity branches into one 3x3 kernel.

    Both training and evaluation compose parameters before convolution; expanded
    intermediate image features are not materialized. Composition uses FP32
    (FP64 for double parameters), then casts back before convolution. Branch
    initialization exactly embeds the supplied convolution. folded() produces
    a static deployment convolution without changing the training instance.
    """

    _validation_kernel: tuple[Tensor, Tensor | None] | None = None
    _training_kernel: tuple[Tensor, Tensor | None] | None = None

    def __init__(self, original: nn.Conv2d) -> None:
        super().__init__()
        if not (
            original.kernel_size == (3, 3)
            and original.stride == original.dilation == (1, 1)
            and original.padding == (1, 1)
            and original.groups == 1
            and original.padding_mode == "zeros"
       ):
            raise ValueError("EDBB reparameterization requires a dense stride-1 3x3")
        ci, co = original.in_channels, original.out_channels
        self.in_channels, self.out_channels = ci, co
        self.gain = 2
        bias = original.bias is not None
        factory = {"device": original.weight.device, "dtype": original.weight.dtype}
        # The two dense paths have identical topology but independent factors.
        self.direct = _EDBBDenseBranch(ci, co, bias=bias, factory=factory)
        self.sequential = _EDBBDenseBranch(ci, co, bias=bias, factory=factory)
        self.pointwise = _EDBBPointwiseBranch(ci, co, bias=bias, factory=factory)
        masks = (
            ((1, 0, -1), (2, 0, -2), (1, 0, -1)),
            ((1, 2, 1), (0, 0, 0), (-1, -2, -1)),
            ((0, 1, 0), (1, -4, 1), (0, 1, 0)),
       )
        self.edges = nn.ModuleList(
            _EDBBEdgeBranch(
                ci, co, torch.tensor(mask, **factory), bias=bias, factory=factory
           )
            for mask in masks
       )
        # Three dimensions keep channels_last conversion from rewriting strides.
        identity = torch.zeros(co, ci, 1, **factory)
        if ci == co:
            identity[:, :, 0].copy_(torch.eye(ci, **factory))
        self.register_buffer("identity_weight", identity, persistent=False)
        with torch.no_grad():
            # An exact identity route carries the original dense kernel. Other
            # factors stay random where their zero readout initially gates them:
            # this avoids tying duplicated channels or a permanently dead pair.
            self.direct.expand.weight[:ci, :, 0, 0].copy_(torch.eye(ci, **factory))
            self.direct.spatial.weight[:co].zero_()
            self.direct.spatial.weight[:co, :ci].copy_(original.weight)
            self.direct.reduce.weight.zero_()
            self.direct.reduce.weight[:, :co, 0, 0].copy_(torch.eye(co, **factory))
            # The independent sequential branch and edge branches start at zero.
            self.sequential.spatial.weight.zero_()
            # Cancel identity through an exact pointwise route, adding these
            # terms before the dense kernel to preserve exactly-zero readouts.
            self.pointwise.expand.weight[:ci, :, 0, 0].copy_(torch.eye(ci, **factory))
            self.pointwise.reduce.weight.zero_()
            self.pointwise.reduce.weight[:, :ci, 0, 0].copy_(-identity[:, :, 0])
            if bias:
                for module in self.modules():
                    if isinstance(module, nn.Conv2d) and module.bias is not None:
                        module.bias.zero_()
                self.direct.reduce.bias.copy_(original.bias)

    def equivalent_kernel(
        self, dtype: torch.dtype
   ) -> tuple[Tensor, Tensor | None]:
        """Compose EVERY branch using ordinary autograd, never feature maps."""
        if not self.training and self._validation_kernel is not None and self._validation_kernel[0].dtype == dtype:
            return self._validation_kernel
        kernel, bias = self.direct.equivalent_kernel(dtype)
        point, point_bias = self.pointwise.equivalent_kernel(dtype)
        point = point + self.identity_weight.to(dtype).unsqueeze(-1)
        kernel = kernel + F.pad(point, (1, 1, 1, 1))
        if bias is not None:
            bias = bias + point_bias
        for branch in (self.sequential, *self.edges):
            branch_kernel, branch_bias = branch.equivalent_kernel(dtype)
            kernel = kernel + branch_kernel
            if bias is not None:
                bias = bias + branch_bias
        return kernel, bias

    def _forward_kernel(self, dtype: torch.dtype) -> tuple[Tensor, Tensor | None]:
        if self.training and self._training_kernel is not None:
            return self._training_kernel
        return self.equivalent_kernel(dtype)

    def forward(self, x: Tensor) -> Tensor:
        parameter_dtype = self.direct.expand.weight.dtype
        fold_dtype = (
            torch.float64 if parameter_dtype == torch.float64 else torch.float32
       )
        with torch.autocast(device_type=x.device.type, enabled=False):
            weight, bias = self._forward_kernel(fold_dtype)
        return F.conv2d(
            x,
            weight.to(parameter_dtype),
            None if bias is None else bias.to(parameter_dtype),
            padding=1,
       )

    @torch.no_grad()
    def folded(self) -> nn.Conv2d:
        parameter = self.direct.expand.weight
        module = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            3,
            padding=1,
            bias=self.direct.reduce.bias is not None,
            device=parameter.device,
            dtype=parameter.dtype,
       )
        with torch.autocast(device_type=parameter.device.type, enabled=False):
            column_dtype = parameter.dtype if parameter.dtype == torch.float64 else torch.float32
            weight, bias = self.equivalent_kernel(column_dtype)
        module.weight.copy_(weight)
        if bias is not None:
            module.bias.copy_(bias)
        return module.eval()


class TransferEdge(EDBBConvBlock):
    """Same trainable branches. Sum the two centre terms before the v1 kernel."""

    @torch.no_grad()
    def fold(self) -> None:
        if self.training or self._is_folded:
            raise ValueError("Expected an unfolded eval block.")
        w, b = self._fold_weights_vectorized()
        self._folded_conv = self.conv3x3
        self._folded_conv.weight.copy_(w)
        self._folded_conv.bias.copy_(b)
        del self.conv3x3, self.conv1x1, self.conv1x1_3x3
        del self.conv1x1_sbx, self.conv1x1_sby, self.conv1x1_lpl
        self._is_folded = True

    def forward(self, x):
        if self._is_folded:
            return self._folded_conv(x)
        w, b = self._fold_weights_vectorized()
        return F.conv2d(x, w, b, padding=1)

    def _fold_weights_vectorized(self):
        with torch.autocast(device_type=self.conv3x3.weight.device.type, enabled=False):
            eye = self.identity_weight.view(self.dim, self.dim, 3, 3)
            z = F.pad(self.conv1x1.weight, (1, 1, 1, 1)) + eye
            t = self.conv1x1.bias
            k, b = self._seq3x3_rep_params_vectorized()
            z, t = z + k, t + b
            for branch in (self.conv1x1_sbx, self.conv1x1_sby, self.conv1x1_lpl):
                k, b = self._edge_rep_params_vectorized(branch)
                z, t = z + k, t + b
            return self.conv3x3.weight + z, self.conv3x3.bias + t


class Exit(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.dense = nn.Linear(depth * 128, 128)
        self.edge = TransferEdge(128)
        self.eca = nn.Conv1d(1, 1, 3, padding=1, bias=False)

    def forward(self, taps, x, *, use_check=False):
        if use_check and self.training and torch.is_grad_enabled():
            # No dropout or stochastic operations in these exits.
            return checkpoint(
                self._body,
                taps,
                x,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return self._body(taps, x)

    def _body(self, taps, x):
        y = x + self.dense(torch.cat(taps, -1))
        z = self.edge(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        gate = self.eca(z.float().mean((1, 2)).unsqueeze(1)).sigmoid()
        return y + z * (2 * gate[:, None]).to(z)


class LocalDetail(nn.Module):
    """Parallel block input -> local detail, before the dense history tap."""

    def __init__(self) -> None:
        super().__init__()
        self.down = EDBBReparamConv3x3(nn.Conv2d(128, 16, 3, padding=1))
        out = nn.Conv2d(16, 128, 3, padding=1)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        self.up = EDBBReparamConv3x3(out)
        self.eca = nn.Conv1d(1, 1, 3, padding=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        z = self.up(F.gelu(self.down(x.permute(0, 3, 1, 2))))
        pooled = z.mean((2, 3), dtype=torch.float32)
        gate = self.eca(pooled.to(self.eca.weight.dtype).unsqueeze(1)).sigmoid()
        return z.permute(0, 2, 3, 1) * (2 * gate[:, None]).to(z)


class ParallelReconstruction(nn.Module):
    """Appended after the original parameters to keep AdamW ordering stable."""

    def __init__(self) -> None:
        super().__init__()
        self.group_gain = nn.Parameter(torch.zeros(5, 128))
        self.local = nn.ModuleList(LocalDetail() for _ in range(6))
        self.project = nn.Conv2d(32, 64, 3, padding=1)
        self.project_pa = PixelAttention(64)
        # These 16 projected channels join the original 11 at export.
        self.hr = nn.Conv2d(16, 3, 3, padding=1, bias=False)
        nn.init.zeros_(self.hr.weight)

    def forward(self, t_prime: Tensor, h: int, w: int) -> Tensor:
        detail = F.pixel_shuffle(self.project_pa(self.project(t_prime)), 2)
        # Match the original output boundary: crop before, not after, the HR filter.
        return self.hr(detail[:, :, :h, :w])


class FlashRelayDetails(nn.Module):
    """Unfolded 2x model. SlowGain applies before adding the new branches."""

    _family = "flashrelay_details"
    _schema = _DETAILS_SCHEMA

    def __init__(self, scale: int = 2, use_check: bool = False) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError(f"FlashRelay currently supports scale=2, got {scale}.")
        self.scale = scale
        self.dim = 128
        self.unit = 4
        self.use_check = bool(use_check)
        self.g5_roles = dict(_G5_IET_ROLES)
        self.compile_cache_key_tag = (
            f"flashrelay-details-w8-hr27-local6-check{int(self.use_check)}"
        )
        self.register_buffer(
            "_flashrelay_schema", torch.tensor(self._schema, dtype=torch.int32)
        )
        self.luma_guard: LumaGuard | None = None
        self.mean: Tensor
        self.register_buffer(
            "mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False
        )

        # Dual-origin stem
        self.stem_full = nn.Conv2d(3, 16, 3, padding=1)
        self.stem_pack = nn.Conv2d((3 + 16) * 4, 128, 3, padding=1)

        # 33-block trunk (G0-G4)
        self.groups = nn.ModuleList(
            [
                DetailsGroup(
                    specs,
                    dim=128,
                    ffn_dim=128,
                    mid_conv=(gi in _TRUNK_MID_CONV),
                    iet_roles=_TRUNK_IET_ROLES.get(gi),
                )
                for gi, specs in enumerate(_TRUNK_SPECS)
            ]
        )

        # Origin-(1,1) delay stream and regional Flash-ATD at G4
        self.cross_g0 = DetailsPhaseCrossing(128)
        self.cross_g2 = DetailsPhaseCrossing(128)
        self.side_norm_g4 = DetailsLayerNorm32(128)
        self.side_ffn_g4 = DetailsSpatialGatedFFN(128, 128)
        self.cross_g4 = DetailsPhaseCrossing(128)
        self.rev_proj_g2 = nn.Linear(128, 128)
        self.rev_proj_g4 = nn.Linear(128, 128)
        self.atd_g4 = DetailsRegionalFlashATD(
            128,
            n_slots=64,
            dict_gain=1.0,
            tau_gain=1.0,
            gate_gain=_SLOW_GAIN,
            tau_max=8.0,
            gate_bound=None,
        )

        # 13-block synthesis stage (G5) with LR feature-chart bridge and 3-tap readout
        self.mid_conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.chart_d = nn.Linear(128, 128, bias=False)
        self.chart_e = nn.Linear(16, 32, bias=False)
        self.g5_blocks = nn.ModuleList(
            [
                DetailsBifocalBlock(
                    dim=128,
                    ffn_dim=128,
                    n_near=n_near,
                    near_shift=near_shift,
                    far_shift=far_shift,
                    far_window=64 if idx in _G5_IET_ROLES else 32,
                )
                for idx, (n_near, near_shift, far_shift) in enumerate(_G5_SPEC)
            ]
        )
        self.synth_0 = nn.Linear(128, 128, bias=False)
        self.synth_1 = nn.Linear(128, 128, bias=False)
        self.g5_proj13 = nn.Linear(128, 128, bias=False)
        self.cell2_theta = nn.Parameter(torch.zeros(1))
        self.conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.cross_g5 = DetailsPhaseCrossing(128)

        # Dual-origin tail, 2-block exit refinement tower, and Haar detail head
        self.conv_after = nn.Conv2d(128, 128, 3, padding=1)
        self.tail_unpack = nn.Conv2d(128, 128, 3, padding=1)
        self.side_unpack = nn.Linear(128, 128)
        self.tail_mix = nn.Conv2d(32 + 16, 32, 3, padding=1)
        self.tail_last = nn.Conv2d(32, 12, 3, padding=1)
        self.phase_head = DetailsSideTappedPhaseHead(
            dim=128, tail_mid_ch=32, stem_ch=16, hid=48, split_chroma=False
        )

        self.priv_block = DetailsBifocalBlock(
            dim=128,
            ffn_dim=128,
            n_near=2,
            near_shift=0,
            far_shift=False,
        )
        self.priv_block_2 = DetailsBifocalBlock(
            dim=128,
            ffn_dim=128,
            n_near=2,
            near_shift=4,
            far_shift=True,
        )
        self.priv_proj = nn.Linear(128, 128, bias=False)

        perm_idx = torch.tensor(
            [(73 * i + 19) % 128 for i in range(128)], dtype=torch.long
        )
        perm_sgn = torch.tensor(
            [-1.0 if (bin(i & 85).count("1") & 1) else 1.0 for i in range(128)],
            dtype=torch.float32,
        )
        self.perm_idx: Tensor
        self.perm_sgn: Tensor
        self.register_buffer("perm_idx", perm_idx, persistent=False)
        self.register_buffer("perm_sgn", perm_sgn, persistent=False)

        self._init_weights()
        self.gain_counts = _apply_slow_gains(self)
        for group in self.groups:
            group.six = Exit(len(group.blocks))
            del group.conv
        self.pre_unpack_pa = PixelAttention(128)
        self.pre_rgb_pa = PixelAttention(12)
        # Append after all original parameters to preserve optimizer ordering.
        self.hr_refine = nn.Conv2d(11, 3, 3, padding=1, bias=False)
        nn.init.zeros_(self.hr_refine.weight)
        self.plus = ParallelReconstruction()

    def _init_weights(self) -> None:
        _init_linear_and_ln(self)
        self.phase_head.gate_dw.reset_parameters()
        nn.init.zeros_(self.phase_head.out_conv.weight)
        if self.phase_head.out_conv.bias is not None:
            nn.init.zeros_(self.phase_head.out_conv.bias)

        for proj in (
            self.chart_d,
            self.synth_0,
            self.synth_1,
            self.g5_proj13,
            self.priv_proj,
        ):
            nn.init.eye_(proj.weight)
        with torch.no_grad():
            eye16 = torch.eye(
                16, dtype=self.chart_e.weight.dtype, device=self.chart_e.weight.device
            )
            self.chart_e.weight.copy_(
                torch.cat((eye16, -eye16), dim=0) * (1.0 / math.sqrt(2.0))
            )

        for g in self.groups:
            assert isinstance(g, DetailsGroup)
            nn.init.zeros_(g.conv.weight)
            if g.conv.bias is not None:
                nn.init.zeros_(g.conv.bias)
            if g.mid_conv is not None:
                nn.init.zeros_(g.mid_conv.weight)
                if g.mid_conv.bias is not None:
                    nn.init.zeros_(g.mid_conv.bias)

        for mod in (
            self.mid_conv_g5,
            self.conv_g5,
            self.rev_proj_g2,
            self.rev_proj_g4,
            self.tail_last,
        ):
            nn.init.zeros_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def prepare_for_compile(self, input_shape=None, input_dtype=None):
        if self.mean.is_cuda:
            _details_get_seed_offsets(self.mean.device)
        if self.training and self.use_check and self.mean.is_cuda:
            import torch._functorch.config as config

            config.ban_recompute_not_in_allowlist = False
            config.ban_recompute_materialized_backward = False

    def cuda_graph_joint_verdict_shape(self, opt: Any) -> tuple[int, int, int, int]:
        # The host-side joint verdict is independent of attention dispatch.
        if self.cuda_graph_backward_outside_amp(opt):
            return (16, 3, 192, 192)
        return (16, 3, 128, 128)

    def cuda_graph_backward_outside_amp(self, opt: Any) -> bool:
        # Only the generator-only runner traces and executes this policy.
        # GAN captures a VJP inside its own autocast context.
        return bool(self.use_check and opt.use_cuda_graph and opt.use_compile
                    and opt.network_d is None and self._local_training_eligible(opt))

    def _local_training_eligible(self, opt: Any) -> bool:
        # The generator is compiled separately even for adversarial training.
        # Actual SDPA sizes, masks, strides and scale are checked at each call.
        return (
            self.training
            and self.mean.is_cuda
            and opt.is_train
            and opt.use_compile
            and not opt.deterministic
            and not torch.are_deterministic_algorithms_enabled()
            and not opt.dist
            and opt.num_gpu == 1
            and self.mean.device.index == torch.cuda.current_device()
            and torch.version.git_version == "45a70b7c0d318efced057e4c1adb33b936c52523"
            and torch.version.cuda == "13.4"
            and torch.cuda.get_device_capability(self.mean.device) == (12, 0)
        )

    def get_compile_post_grad_pass(self, opt: Any) -> Any:
        """Bind the device-specific implementation before tracing the generator."""
        from pathlib import Path

        if not self._local_training_eligible(opt):
            return None
        folder = Path(__file__).resolve().parent / "flashrelay_training"
        manifest = folder / "build" / "active-windows.json"
        if not manifest.is_file():
            return None
        if __package__:
            from .flashrelay_training import bind
        else:
            from flashrelay_training import bind

        return bind(manifest)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if any(g.six.edge._is_folded for g in self.groups):
            raise ValueError("Export copies cannot save training checkpoints")
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def map_state_dict(self, state_dict: dict[str, Tensor], prefix: str = "") -> dict[str, Tensor]:
        """Use the same version check for traiNNer's key preflight and PyTorch loading."""
        family, _, _ = resolve_checkpoint_schema(state_dict, prefix=prefix)
        if family != self._family:
            raise ValueError(f"Expected a {self._family} checkpoint.")
        marker = tuple(state_dict[prefix + "_flashrelay_schema"].tolist())
        return _upgrade_hr27(state_dict, prefix, marker)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        mapped = self.map_state_dict(state_dict, prefix)
        for name, value in state_dict.items():
            if (
                name.startswith(prefix)
                and torch.is_tensor(value)
                and value.is_floating_point()
            ):
                if value.dtype != torch.float32 or not torch.isfinite(value).all():
                    raise ValueError(
                        f"Expected finite, unfolded FP32 training weights: {name}"
                    )
        if mapped is not state_dict:
            state_dict.clear()
            state_dict.update(mapped)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x: Tensor) -> Tensor:
        check = self.use_check and self.training and torch.is_grad_enabled()
        fp32_params = self.stem_full.weight.dtype == torch.float32
        in_lowp = x.dtype in (torch.bfloat16, torch.float16) or (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
        )
        protect = (
            self.training
            and torch.is_grad_enabled()
            and fp32_params
            and in_lowp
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
                    self.stem_pack(_pack_origin11_nchw(x_full_f))
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .to(lowp_dtype)
                )
                full = full_f.to(lowp_dtype)
                first = first_f.to(lowp_dtype)
        else:
            feat = xp - self.mean.to(xp.dtype)
            full = F.gelu(self.stem_full(feat))
            x_full = torch.cat((feat, full), dim=1)
            first = self.stem_pack(F.pixel_unshuffle(x_full, 2))
            state = first.permute(0, 2, 3, 1).contiguous()
            s_state = (
                self.stem_pack(_pack_origin11_nchw(x_full))
                .permute(0, 2, 3, 1)
                .contiguous()
            )

        x_g2: Tensor | None = None
        s_g2: Tensor | None = None
        for g_idx, group in enumerate(self.groups):
            group_input = state
            local = self.plus.local if g_idx < 2 else None
            if protect:
                state = group(
                    state,
                    use_check=check,
                    fp32_blocks=_FP32_G0_BLOCKS if g_idx == 0 else frozenset(),
                    fp32_conv=(g_idx == 4),
                    lowp_dtype=lowp_dtype,
                    local=local,
                    local_start=3 * g_idx,
                )
            else:
                state = group(
                    state, use_check=check, local=local, local_start=3 * g_idx
                )
            if protect:
                state = (
                    state.float() + group_input.float() * self.plus.group_gain[g_idx]
                ).to(state)
            else:
                state = state + group_input * self.plus.group_gain[g_idx].to(state)
            if g_idx == 0:
                s_state = self.cross_g0(
                    s_state, state.to(lowp_dtype) if protect else state
                )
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
                s_state = self.cross_g4(
                    s_state, state.to(lowp_dtype) if protect else state
                )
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
                sf_in = sf
                y_state = sf + self.mid_conv_g5(sf_in.permute(0, 3, 1, 2)).permute(
                    0, 2, 3, 1
                )
                dy_lr = F.pixel_shuffle(self.chart_d(y_state).permute(0, 3, 1, 2), 2)
                ef_lr = self.chart_e(full_f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                z0 = (
                    F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()
                )
        else:
            st_in = state
            y_state = state + self.mid_conv_g5(st_in.permute(0, 3, 1, 2)).permute(
                0, 2, 3, 1
            )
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
                    if role != "std" and isinstance(blk, DetailsBifocalBlock):
                        if check:
                            cur, seed_state, cur_ids = _details_run_iet_block_ckpt(
                                blk, cf, role, seed_state, reuse_ids
                            )
                        else:
                            cur, seed_state, cur_ids = _details_run_iet_block(
                                blk, cf, role, seed_state, reuse_ids
                            )
                        if role in ("seed", "explore"):
                            reuse_ids = cur_ids
                    else:
                        cur = _run_selective_ckpt(blk, cf) if check else blk(cf)
            else:
                if protect and cur.dtype != lowp_dtype:
                    cur = cur.to(lowp_dtype)
                if role != "std" and isinstance(blk, DetailsBifocalBlock):
                    if check:
                        cur, seed_state, cur_ids = _details_run_iet_block_ckpt(
                            blk, cur, role, seed_state, reuse_ids
                        )
                    else:
                        cur, seed_state, cur_ids = _details_run_iet_block(
                            blk, cur, role, seed_state, reuse_ids
                        )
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
                x5_in_f = x5_prime
                g_state_f = x5_prime + self.conv_g5(
                    x5_in_f.permute(0, 3, 1, 2)
                ).permute(0, 2, 3, 1)
                g_state = g_state_f.to(lowp_dtype)
        else:
            a_minus_1 = (0.5 * torch.tanh(self.cell2_theta)).to(u.dtype)
            d1 = 0.5 * (h2 + u) - z0 + (0.5 * a_minus_1) * (u - h2)
            x5_prime = (
                y_state
                + 0.5 * (self.synth_0(h1 - z0) + self.synth_1(d1))
                + 0.25 * self.g5_proj13(h13 - u)
            )
            x5_in = x5_prime
            g_state = x5_prime + self.conv_g5(x5_in.permute(0, 3, 1, 2)).permute(
                0, 2, 3, 1
            )

        s_state = self.cross_g5(s_state, g_state)

        # Dual-origin tail, 2-block exit refinement tower, and Haar detail head
        g_in = g_state
        body = self.conv_after(g_in.permute(0, 3, 1, 2)) + first
        body_in = body
        primary_packed = self.tail_unpack(body_in)
        s_in = s_state
        side_packed = self.side_unpack(s_in).permute(0, 3, 1, 2)
        primary_packed = 2 * self.pre_unpack_pa(primary_packed)
        side_packed = 2 * self.pre_unpack_pa(side_packed)
        up_0 = F.pixel_shuffle(primary_packed, 2)
        up_1 = _unpack_origin11_fill(side_packed, up_0)
        raw_0 = self.tail_mix(torch.cat((up_0, full), dim=1))
        raw_1 = self.tail_mix(torch.cat((up_1, full), dim=1))
        t_0 = F.gelu(raw_0)
        t_1 = F.gelu(raw_1)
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
            (
                k00 + k01 + k10 + k11,
                k00 - k01 + k10 - k11,
                k00 + k01 - k10 - k11,
                k00 - k01 - k10 + k11,
            ),
            dim=1,
        ).permute(0, 2, 3, 1)
        nh = _ln_noaffine_fp32(h_lr)
        pi_nh = nh[..., self.perm_idx] * self.perm_sgn
        src_f = _SQRT_7_8 * ng + _SQRT_1_8 * pi_nh

        if protect:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                p1 = (
                    _run_selective_ckpt(self.priv_block, src_f)
                    if check
                    else self.priv_block(src_f)
                )
            p1_lowp = p1.to(lowp_dtype)
            p_out = (
                _run_selective_ckpt(self.priv_block_2, p1_lowp)
                if check
                else self.priv_block_2(p1_lowp)
            )
            dv_pu = self.priv_proj(p_out - src_f.to(lowp_dtype))
        else:
            src = src_f.to(g_state.dtype)
            if check:
                p1 = _run_selective_ckpt(self.priv_block, src)
                p_out = _run_selective_ckpt(self.priv_block_2, p1)
            else:
                p_out = self.priv_block_2(self.priv_block(src))
            dv_pu = self.priv_proj(p_out - src)
        # Haar still sees the original v1 features. Gate both RGB readouts.
        t_prime = t_act + 0.125 * F.pixel_shuffle(dv_pu.permute(0, 3, 1, 2), 2)
        out = self.tail_last(t_act) + self.phase_head(t_prime, full, p_bar)
        out = 2 * self.pre_rgb_pa(out)

        # Shuffle once: 3 RGB residual channels followed by 8 private-tower
        # features. Mix adjacent phases at HR without filtering the bicubic skip.
        hr = F.pixel_shuffle(torch.cat((out, t_prime), dim=1), self.scale)
        hr = hr[:, :, : h * self.scale, : w * self.scale]
        correction = self.hr_refine(hr)
        extra = self.plus(t_prime, h * 2, w * 2)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            base = F.interpolate(
                x.float(), scale_factor=self.scale, mode="bicubic", align_corners=False
            )
        raw = hr[:, :3].float() + correction.float() + extra.float() + base.float()
        if self.luma_guard is not None:
            raw = self.luma_guard(x, raw, base)
        return raw.to(x.dtype)

    @classmethod
    def from_state_dict(
        cls, state_dict: Mapping[str, Any], *, scale: int = 2, use_check: bool = False
    ) -> FlashRelayDetails:
        """Load raw W8 weights with both high-resolution paths."""
        weights = normalize_state_dict(state_dict)
        family, _, _ = resolve_checkpoint_schema(weights)
        if family != cls._family:
            raise ValueError(f"Expected a {cls._family} checkpoint.")
        model = cls(scale=scale, use_check=use_check)
        model.load_state_dict(weights, strict=True)
        return model

    @torch.no_grad()
    def prepare_for_export(self) -> FoldedFlashRelayDetails:
        """Return a frozen FP32 copy. Neither weights nor optimizer identities change on self."""
        if type(self) not in (FlashRelayDetails, FlashRelayDenoise) or self.training:
            raise ValueError("Call prepare_for_export() on an unfused eval model.")
        if any(p.dtype != torch.float32 for p in self.parameters()):
            raise ValueError("Folding requires FP32 parameters.")
        if self.mean.device.type != "cpu":
            raise ValueError("Prepare the export copy on CPU before moving it to a device.")
        result = copy.deepcopy(self).requires_grad_(False)
        result.use_check = False
        for group in result.groups:
            group.six.edge.fold()
        with torch.random.fork_rng(devices=[]):
            for branch in result.plus.local:
                branch.down = branch.down.folded()
                branch.up = branch.up.folded()
        for layer in result.modules():
            if isinstance(layer, DetailsBifocalBlock) and layer.wn_gain is not None:
                layer.qkvg.weight.copy_(layer._normalized_weight())
                layer.register_parameter("wn_gain", None)
            elif isinstance(layer, DetailsGainFarFourierPos2D):
                layer.amplitude_cos.mul_(layer.amp_gain)
                layer.amplitude_sin.mul_(layer.amp_gain)
                layer.__class__ = DetailsStationaryFourierPos2D
            elif isinstance(layer, GainDWConv2d):
                layer.weight.mul_(layer.dw_gain)
                layer.__class__ = nn.Conv2d
            elif isinstance(layer, (GainConv2d, GainLinear, GainLayerNorm32)):
                layer.weight.mul_(layer.w_gain)
                layer.__class__ = type(layer).__bases__[0]
        result.__class__ = (
            FoldedFlashRelayDenoise if isinstance(self, FlashRelayDenoise) else FoldedFlashRelayDetails
        )
        return result.eval()


class FlashRelayDenoise(FlashRelayDetails):
    """W8 reconstruction with origin-aware luma and grain control."""

    _family = "flashrelay_denoise"
    _schema = _DENOISE_SCHEMA

    def __init__(self, scale: int = 2, use_check: bool = False) -> None:
        super().__init__(scale=scale, use_check=use_check)
        self.luma_guard = LumaGuard()
        self.compile_cache_key_tag = f"flashrelay-denoise-w8-guard4-hr27-check{int(self.use_check)}"

    @classmethod
    def from_details(
        cls, state_dict: Mapping[str, Any], *, scale: int = 2, use_check: bool = False
    ) -> FlashRelayDenoise:
        """Initialize from raw W8 Details weights, never from a training state."""
        weights = normalize_state_dict(state_dict)
        family, _, _ = resolve_checkpoint_schema(weights)
        if family != "flashrelay_details":
            raise ValueError("Denoise transfer requires an unfused W8 Details checkpoint.")
        model = cls(scale=scale, use_check=use_check)
        weights = _upgrade_hr27(weights, "", tuple(weights["_flashrelay_schema"].tolist()))
        weights["_flashrelay_schema"] = model._flashrelay_schema.detach().clone()
        weights["luma_guard.strength"] = model.luma_guard.strength.detach().clone()
        model.load_state_dict(weights, strict=True)
        return model


class FoldedFlashRelayDetails(FlashRelayDetails):
    """Frozen reference copy. Deployment weights are not training checkpoints."""

    def forward(self, x: Tensor) -> Tensor:
        if torch.is_autocast_enabled(x.device.type) or x.dtype != torch.float32 or self.stem_full.weight.dtype != torch.float32:
            raise ValueError("Folded FlashRelay requires FP32 inputs and weights.")
        return super().forward(x)

    def train(self, mode: bool = True) -> FoldedFlashRelayDetails:
        if mode:
            raise RuntimeError("Folded FlashRelay is inference-only.")
        return super().train(False)


class FoldedFlashRelayDenoise(FoldedFlashRelayDetails, FlashRelayDenoise):
    """Frozen W8 Denoise reference, retaining the luma readout."""


# ---------------------------------------------------------------------------
# Public Factories and Optional traiNNer Registration
# ---------------------------------------------------------------------------


def flashrelay_details(scale: int = 2, use_check: bool = False) -> FlashRelayDetails:
    """FlashRelay Details 2x (W8 bifocal attention and parallel HR reconstruction)."""
    return FlashRelayDetails(scale=scale, use_check=use_check)


def flashrelay_denoise(scale: int = 2, use_check: bool = False) -> FlashRelayDenoise:
    """FlashRelay Denoise 2x (W8, LR-guided luma reconstruction)."""
    return FlashRelayDenoise(scale=scale, use_check=use_check)


try:
    from traiNNer.utils.registry import ARCH_REGISTRY
except ModuleNotFoundError as error:
    if error.name not in {"traiNNer", "traiNNer.utils", "traiNNer.utils.registry"}:
        raise
else:
    for _name, _fn in (
        ("flashrelay_details", flashrelay_details),
        ("flashrelay_denoise", flashrelay_denoise),
    ):
        if not callable(getattr(ARCH_REGISTRY, "_obj_map", {}).get(_name)):
            ARCH_REGISTRY.register(_fn)
