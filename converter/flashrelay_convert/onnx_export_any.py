"""Arbitrary-size, multi-arch (SM 8.0–12.0+), BF16/FP16 W8 Details and Denoise ONNX export.

Emits a self-describing TensorRT-plugin ONNX graph targeting `flashrelay_any_trt_plugins`
(16 zero-spill pure-CUDA `IPluginV3` creators, zero Triton dependency). Keeping the inter-block
residual trunk in BF16 (`precision="bf16"`) eliminates FP16 overflow on high-activation
checkpoints while running post-LayerNorm intra-block GEMMs and attention on FP16 Tensor Cores.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper as oh, numpy_helper as nh
import torch
from torch import Tensor

from . import FP16RangeError, UserError
from .onnx_export_details import INPUT, MANIFEST_KEY, OUTPUT, _fold, _pack_hr27_f32, _pv_half_fits
from .sizes import ALIGNMENT, check_indexing, parse_size, size_text
from .vendor import flashrelay_arch as arch

ANY_PLUGIN_FAMILY = "flashrelay_any"
ANY_REVISIONS: dict[str, tuple[type, str]] = {
    "flashrelay_details": (arch.FlashRelayDetails, "details-any-w8-3"),
    "flashrelay_denoise": (arch.FlashRelayDenoise, "denoise-any-w8-3"),
}


def _qk_group_half_fits(
    blk: Any,
    start_ch: int,
    n_heads: int,
    pq: Tensor,
    pk: Tensor,
    limit: float = 16000.0,
) -> int:
    """Rigorous spectral upper bound on scaled FP16 Q@K^T logits (incl. both k=16 MMA halves)."""
    if n_heads <= 0:
        return 1
    q_sl = slice(start_ch, start_ch + 24 * n_heads)
    k_sl = slice(96 + start_ch, 96 + start_ch + 24 * n_heads)
    w_q, b_q = blk.qkvg.weight[q_sl], blk.qkvg.bias[q_sl]
    w_k, b_k = blk.qkvg.weight[k_sl], blk.qkvg.bias[k_sl]
    g_ln, o_ln = blk.norm1.weight, blk.norm1.bias
    c_in = float(w_q.shape[1])
    sqrt_c = math.sqrt(c_in)
    log2e_inv_sqrt24 = 1.4426950408889634 / math.sqrt(24.0)

    def _prep(w: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        wd, bd, gd, od = w.detach().double(), b.detach().double(), g_ln.detach().double(), o_ln.detach().double()
        m = wd * gd
        m = m - m.mean(dim=1, keepdim=True)
        ctr = wd @ od + bd
        return m.view(n_heads, 24, -1), ctr.view(n_heads, 24)

    mq, cq = _prep(w_q, b_q)
    mk, ck = _prep(w_k, b_k)
    pqd, pkd = pq.detach().double(), pk.detach().double()
    worst = 0.0
    for h in range(n_heads):
        pos_b = float((pqd[h].abs().max(dim=0).values * pkd[h].abs().max(dim=0).values).sum().item())
        for sl in (slice(0, 24), slice(0, 16), slice(16, 24)):
            mqs, mks = mq[h, sl], mk[h, sl]
            cqs, cks = cq[h, sl], ck[h, sl]
            smax = float(torch.linalg.svdvals(mqs.t() @ mks)[0].item())
            val = (
                c_in * smax
                + sqrt_c * float((mqs.t() @ cks).norm().item())
                + sqrt_c * float((mks.t() @ cqs).norm().item())
                + float((cqs @ cks).abs().item())
            )
            if sl.stop == 24:
                val += pos_b
            worst = max(worst, val * log2e_inv_sqrt24)
    return 1 if worst < limit else 0


def _near_qk_half_fits(blk: Any, pq_n: Tensor, pk_n: Tensor, limit: float = 16000.0) -> int:
    return _qk_group_half_fits(blk, 0, int(blk.n_near), pq_n, pk_n, limit=limit)


def _far_qk_half_fits(blk: Any, pq_f: Tensor | None = None, pk_f: Tensor | None = None, limit: float = 16000.0) -> int:
    if blk.n_far == 0:
        return 1
    if pq_f is None or pk_f is None:
        pq_f, pk_f = blk.far_pos.factors_rect(32, 32)
    return _qk_group_half_fits(blk, int(blk.n_near) * 24, int(blk.n_far), pq_f, pk_f, limit=limit)


@torch.inference_mode()
def probe_activation_peaks(model: Any) -> tuple[dict[str, float], float]:
    """Run the 3-patch FP32 range probe and return `(peaks_by_layer, max_peak)` without hard-failing >16000."""
    peaks: dict[str, float] = {}
    handles = []

    def record(key: str, x: Tensor) -> None:
        peak = float(x.float().abs().max())
        if not math.isfinite(peak):
            raise UserError(f"Non-finite activation at {key}: {peak}")
        peaks[key] = max(peaks.get(key, 0.0), peak)

    def watch(key: str):
        def hook(_mod, args, y):
            record(key, y)
            if key in ("hr_refine", "plus.hr", "pre_rgb_pa", "pre_unpack_pa"):
                record(key + ".input", args[0])

        return hook

    try:
        checks = {
            "conv_after",
            "stem_pack",
            "tail_mix",
            "side_unpack",
            "tail_unpack",
            "hr_refine",
            "pre_rgb_pa",
            "pre_unpack_pa",
        }
        for key, layer in model.named_modules():
            if (
                key in checks
                or key.endswith(("six.dense", "six.edge"))
                or (
                    key.startswith("plus.")
                    and isinstance(
                        layer,
                        (torch.nn.Conv2d, torch.nn.Conv1d, arch.PixelAttention, arch.LocalDetail),
                    )
                )
            ):
                handles.append(layer.register_forward_hook(watch(key)))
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
        record("output", model(probe))
    finally:
        for handle in handles:
            handle.remove()
    max_peak = max(peaks.values(), default=0.0)
    return peaks, max_peak


class _AnyGraph:
    def __init__(self, height: int, width: int, precision: str) -> None:
        if precision not in ("bf16", "fp16"):
            raise ValueError(f"Unsupported precision: {precision!r}")
        self.h_in = height
        self.w_in = width
        self.ht = height // 2
        self.wt = width // 2
        self.precision = precision
        self.lowp_onnx_dtype = TensorProto.BFLOAT16 if precision == "bf16" else TensorProto.FLOAT16
        self.nodes: list[onnx.NodeProto] = []
        self.weights: list[onnx.TensorProto] = []
        self._w_idx = 0
        self.half_qk_blocks = 0
        self._dummy_pf_f16 = self.f16(torch.zeros((1, 1024, 8), dtype=torch.float32))

    def _wname(self, prefix: str = "w") -> str:
        name = f"{prefix}_{self._w_idx}"
        self._w_idx += 1
        return name

    def f32(self, t: Tensor | np.ndarray) -> str:
        arr = (t.detach().float().cpu().numpy() if isinstance(t, Tensor) else np.asarray(t, dtype=np.float32))
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise UserError("Non-finite FP32 export weight.")
        name = self._wname("wf32")
        self.weights.append(nh.from_array(arr, name=name))
        return name

    def f16(self, t: Tensor | np.ndarray) -> str:
        tc = t.detach().float().cpu() if isinstance(t, Tensor) else torch.as_tensor(t, dtype=torch.float32)
        if not torch.isfinite(tc).all().item():
            raise UserError("Non-finite FP32 source weight before FP16 conversion.")
        arr = tc.to(torch.float16).contiguous().numpy()
        if not np.isfinite(arr).all():
            raise UserError("Weight overflowed FP16 range during export.")
        name = self._wname("wf16")
        self.weights.append(nh.from_array(arr, name=name))
        return name

    def lowp(self, t: Tensor | np.ndarray) -> str:
        if self.precision == "fp16":
            return self.f16(t)
        tc = t.detach().float().cpu() if isinstance(t, Tensor) else torch.as_tensor(t, dtype=torch.float32)
        if not torch.isfinite(tc).all().item():
            raise UserError("Non-finite FP32 source weight before BF16 conversion.")
        u16 = tc.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        if bool(np.any((u16 & 0x7F80) == 0x7F80)):
            raise UserError("Weight overflowed BF16 range during export.")
        name = self._wname("wbf16")
        self.weights.append(oh.make_tensor(name, TensorProto.BFLOAT16, list(u16.shape), u16.tobytes(), raw=True))
        return name

    def i32(self, t: Tensor | np.ndarray) -> str:
        arr = (t.detach().to(torch.int32).cpu().numpy() if isinstance(t, Tensor) else np.asarray(t, dtype=np.int32))
        arr = np.ascontiguousarray(arr, dtype=np.int32)
        name = self._wname("wi32")
        self.weights.append(nh.from_array(arr, name=name))
        return name

    def i64(self, vals: list[int] | tuple[int, ...]) -> str:
        arr = np.ascontiguousarray(np.asarray(vals, dtype=np.int64))
        name = self._wname("wi64")
        self.weights.append(nh.from_array(arr, name=name))
        return name

    def bias_f32(self, mod: Any, n: int) -> str:
        if mod.bias is None:
            return self.f32(np.zeros((n,), dtype=np.float32))
        return self.f32(mod.bias)

    def op(self, typ: str, *inputs: str, count: int = 1, **attrs: Any) -> str | list[str]:
        name = f"{typ}_{len(self.nodes)}"
        outputs = [f"{name}_{i}" for i in range(count)]
        self.nodes.append(oh.make_node(typ, list(inputs), outputs, name=name, **attrs))
        return outputs[0] if count == 1 else outputs

    def cast_lowp(self, x: str) -> str:
        return self.op("Cast", x, to=int(self.lowp_onnx_dtype))

    def cast_f32(self, x: str) -> str:
        return self.op("Cast", x, to=int(TensorProto.FLOAT))

    def nhwc(self, x: str) -> str:
        return self.op("Transpose", x, perm=[0, 2, 3, 1])

    def nchw(self, x: str) -> str:
        return self.op("Transpose", x, perm=[0, 3, 1, 2])

    def scale_lowp(self, x: str, val: float) -> str:
        c = self.lowp(np.array([[[[val]]]], dtype=np.float32))
        return self.op("Mul", x, c)

    def slice_4d(self, x: str, starts: list[int], ends: list[int]) -> str:
        return self.op("Slice", x, self.i64(starts), self.i64(ends), self.i64([0, 1, 2, 3]))

    def pixel_unshuffle2(self, x: str, c: int, h: int, w: int) -> str:
        r1 = self.op("Reshape", x, self.i64([1, c, h // 2, 2, w // 2, 2]))
        tr = self.op("Transpose", r1, perm=[0, 1, 3, 5, 2, 4])
        return self.op("Reshape", tr, self.i64([1, c * 4, h // 2, w // 2]))

    def pixel_shuffle2(self, x: str) -> str:
        return self.op("DepthToSpace", x, blocksize=2, mode="CRD")

    def pack_origin11(self, lr_nchw: str, c: int, h: int, w: int) -> str:
        padded = self.op("Pad", lr_nchw, self.i64([0, 0, 0, 0, 0, 0, 1, 1]), mode="reflect")
        shifted = self.slice_4d(padded, [0, 0, 1, 1], [1, c, h + 1, w + 1])
        return self.pixel_unshuffle2(shifted, c, h, w)

    def unpack_origin11_fill(self, s_nchw: str, fallback_lr: str, c_out: int, h_lr: int, w_lr: int) -> str:
        raw = self.pixel_shuffle2(s_nchw)
        top = self.slice_4d(fallback_lr, [0, 0, 0, 0], [1, c_out, 1, w_lr])
        left = self.slice_4d(fallback_lr, [0, 0, 1, 0], [1, c_out, h_lr, 1])
        body = self.slice_4d(raw, [0, 0, 0, 0], [1, c_out, h_lr - 1, w_lr - 1])
        lower = self.op("Concat", left, body, axis=3)
        return self.op("Concat", top, lower, axis=2)

    def conv2d(
        self,
        x: str,
        mod: torch.nn.Conv2d,
        *,
        weight: Tensor | None = None,
        bias: Tensor | None = None,
        padding: tuple[int, int] | None = None,
        groups: int | None = None,
        force_fp32: bool = False,
    ) -> str:
        w = mod.weight if weight is None else weight
        b = mod.bias if bias is None else bias
        pad = mod.padding if padding is None else padding
        grp = mod.groups if groups is None else groups
        if isinstance(pad, int):
            pad = (pad, pad)
        kh, kw = int(w.shape[2]), int(w.shape[3])
        w_in = self.f32(w) if force_fp32 else self.lowp(w)
        ins = [x, w_in]
        if b is not None:
            ins.append(self.f32(b) if force_fp32 else self.lowp(b))
        return self.op(
            "Conv",
            *ins,
            kernel_shape=[kh, kw],
            pads=[pad[0], pad[1], pad[0], pad[1]],
            dilations=[1, 1],
            strides=[1, 1],
            group=int(grp),
        )

    def linear_nhwc(self, x: str, mod: torch.nn.Linear) -> str:
        wt = self.lowp(mod.weight.detach().t().contiguous())
        y = self.op("MatMul", x, wt)
        if mod.bias is not None:
            y = self.op("Add", y, self.lowp(mod.bias.detach().view(1, 1, 1, -1)))
        return y

    def pixel_attention(self, x: str, mod: Any) -> str:
        return self.op("Mul", x, self.op("Sigmoid", self.conv2d(x, mod.pa_conv)))

    def pixel_attention_to_nhwc(self, x_nchw: str, mod: Any, *, scale2: bool = False) -> str:
        w = mod.pa_conv.weight.detach().float()[:, :, 0, 0].t().contiguous()
        c = int(w.shape[0])
        c_pad = ((c + 15) // 16) * 16
        if c < c_pad:
            w_pad = torch.zeros((c_pad, c_pad), dtype=torch.float32)
            w_pad[:c, :c] = w
            w = w_pad
        b = mod.pa_conv.bias.detach().float().view(c) if mod.pa_conv.bias is not None else torch.zeros((c,), dtype=torch.float32)
        if c < c_pad:
            b_pad = torch.zeros((c_pad,), dtype=torch.float32)
            b_pad[:c] = b
            b = b_pad
        return self.op(
            "FR_AnyPaNchwToNhwc",
            x_nchw,
            self.lowp(w),
            self.f32(b),
            scale2=1 if scale2 else 0,
        )

    def ln_affine(self, x: str, mod: torch.nn.LayerNorm) -> str:
        return self.op("FR_AnyLayerNorm", x, self.f32(mod.weight), self.f32(mod.bias))

    def eca_add_nhwc(
        self,
        base_nhwc: str,
        z_nhwc: str,
        eca_conv1d: torch.nn.Conv1d,
        *,
        skip_nhwc: str | None = None,
        skip_gain: Tensor | None = None,
    ) -> str:
        eca_w = self.f32(eca_conv1d.weight.detach().float().view(3))
        if skip_nhwc is not None and skip_gain is not None:
            return self.op(
                "FR_AnyEcaAdd",
                base_nhwc,
                z_nhwc,
                eca_w,
                skip_nhwc,
                self.f32(skip_gain.detach().float().view(128)),
                has_skip=1,
            )
        return self.op("FR_AnyEcaAdd", base_nhwc, z_nhwc, eca_w)

    def local_detail_add(self, state: str, block_input: str, branch: Any) -> str:
        z = self.conv2d(
            self.op("Gelu", self.conv2d(self.nchw(block_input), branch.down), approximate="none"),
            branch.up,
        )
        return self.eca_add_nhwc(state, self.nhwc(z), branch.eca)

    def conv3x3_res(self, x_nhwc: str, mod: torch.nn.Conv2d, *, mode: int) -> str:
        w = (
            mod.weight.detach()
            .reshape(128, 4, 32, 3, 3)
            .permute(1, 3, 4, 0, 2)
            .reshape(36, 128, 32)
            .contiguous()
        )
        return self.op("FR_AnyConv3x3Res", x_nhwc, self.lowp(w), self.bias_f32(mod, 128), mode=int(mode))

    def group_exit(
        self,
        taps: list[str],
        x: str,
        exit_mod: Any,
        *,
        skip_nhwc: str | None = None,
        skip_gain: Tensor | None = None,
    ) -> str:
        depth = len(taps)
        if depth in (6, 7):
            w_d = exit_mod.dense.weight.detach().view(128, depth, 128).permute(1, 2, 0).contiguous()
            y = self.op(
                "FR_AnySixDenseAdd",
                *taps,
                x,
                self.lowp(w_d),
                self.bias_f32(exit_mod.dense, 128),
                depth=int(depth),
            )
        else:
            y = self.op("Add", x, self.linear_nhwc(self.op("Concat", *taps, axis=3), exit_mod.dense))
        z = self.conv3x3_res(y, exit_mod.edge._folded_conv, mode=0)
        return self.eca_add_nhwc(y, z, exit_mod.eca, skip_nhwc=skip_nhwc, skip_gain=skip_gain)

    def phase_crossing(self, s: str, x_primary: str, mod: Any) -> str:
        j = self.linear_nhwc(self.ln_affine(x_primary, mod.norm_x), mod.proj_x)
        b_s = self.op("FR_AnyOriginShift", s, j, mode=2)
        return self.conv3x3_res(b_s, mod.conv_s, mode=2)

    def standalone_ffn_add(self, x: str, norm_mod: Any, ffn_mod: Any) -> str:
        dw_w = ffn_mod.dw.weight.detach().float().view(128, 9).t().contiguous()
        return self.op(
            "FR_AnyStandaloneFFN",
            x,
            self.f32(norm_mod.weight),
            self.f32(norm_mod.bias),
            self.f16(ffn_mod.fc1.weight.detach().t().contiguous()),
            self.bias_f32(ffn_mod.fc1, 256),
            self.f32(ffn_mod.norm_g.weight),
            self.f32(ffn_mod.norm_g.bias),
            self.f32(dw_w),
            self.bias_f32(ffn_mod.dw, 128),
            self.f16(ffn_mod.fc2.weight.detach().t().contiguous()),
            self.bias_f32(ffn_mod.fc2, 128),
        )

    def regional_atd(self, x: str, mod: Any) -> str:
        dk_hat, dv, s_pool, s_read, g_eff = mod.effective_params()
        return self.op(
            "FR_AnyRegionalATD",
            x,
            self.lowp(dk_hat.detach().contiguous()),
            self.f32(dv.detach().contiguous()),
            self.f32(g_eff.detach().contiguous().view(128)),
            self.f32(s_pool.detach().contiguous().view(1)),
            self.f32(s_read.detach().contiguous().view(1)),
        )

    def bifocal_block(
        self,
        x: str,
        blk: Any,
        *,
        role: str = "std",
        rev: int = 0,
        seed_state: tuple[str, str] | None = None,
        reuse_ids: str | None = None,
        emit_explore_ids: bool = False,
    ) -> tuple[str, tuple[str, str] | None, str | None]:
        pq_n, pk_n = blk.near_pos.factors_rect(8, 8)
        if not _pv_half_fits(
            blk.qkvg.weight[192:320], blk.qkvg.bias[192:320], blk.norm1.weight, blk.norm1.bias
        ):
            raise FP16RangeError("Attention V bounds exceed the safe FP16 P@V chunk range.")
        near_f16 = _near_qk_half_fits(blk, pq_n, pk_n)
        if blk.n_far > 0:
            pq_f, pk_f = blk.far_pos.factors_rect(32, 32)
            far_f16 = _far_qk_half_fits(blk, pq_f, pk_f)
        else:
            pq_f = pk_f = None
            far_f16 = 1
        if (near_f16 and far_f16) if blk.n_far > 0 else bool(near_f16):
            self.half_qk_blocks += 1
        dw_w = blk.ffn.dw.weight.detach().float().view(128, 9).t().contiguous()

        if role == "std":
            if blk.n_far > 0:
                assert pq_f is not None and pk_f is not None
                pq_f_t, pk_f_t = self.f16(pq_f), self.f16(pk_f)
            else:
                pq_f_t = pk_f_t = self._dummy_pf_f16
            out = self.op(
                "FR_AnyStdBlock",
                x,
                self.f32(blk.norm1.weight),
                self.f32(blk.norm1.bias),
                self.f16(blk.qkvg.weight.detach().t().contiguous()),
                self.bias_f32(blk.qkvg, 448),
                self.f16(pq_n),
                self.f16(pk_n),
                pq_f_t,
                pk_f_t,
                self.f16(blk.proj.weight.detach().t().contiguous()),
                self.bias_f32(blk.proj, 128),
                self.f32(blk.norm2.weight),
                self.f32(blk.norm2.bias),
                self.f16(blk.ffn.fc1.weight.detach().t().contiguous()),
                self.bias_f32(blk.ffn.fc1, 256),
                self.f32(blk.ffn.norm_g.weight),
                self.f32(blk.ffn.norm_g.bias),
                self.f32(dw_w),
                self.bias_f32(blk.ffn.dw, 128),
                self.f16(blk.ffn.fc2.weight.detach().t().contiguous()),
                self.bias_f32(blk.ffn.fc2, 128),
                n_near=int(blk.n_near),
                near_shift=int(blk.near_shift),
                far_shift=16 if blk.far_shift else 0,
                half_qk_near=int(near_f16),
                half_qk_far=int(far_f16),
                rev=int(rev),
            )
            return out, seed_state, reuse_ids

        qkvg_f16 = self.op(
            "FR_AnyLnQkvg",
            x,
            self.f32(blk.norm1.weight),
            self.f32(blk.norm1.bias),
            self.f16(blk.qkvg.weight.detach().t().contiguous()),
            self.bias_f32(blk.qkvg, 448),
        )
        iq, ik = arch._details_fourier_local_and_axis(blk.far_pos, 1, 1)[:2]
        freq = blk.far_pos.frequency.detach().float()
        out_seed_state = seed_state
        cur_ids = reuse_ids

        if role == "seed":
            o_far, s_ids, s_mass = self.op(
                "FR_AnyIetAttention",
                qkvg_f16,
                self.f16(iq),
                self.f32(ik),
                self.f32(freq),
                    count=3,
                    mode=0,
                    n_near=int(blk.n_near),
                    half_qk=int(far_f16),
                    emit_ids=1,
                )
            out_seed_state = (s_ids, s_mass)
            cur_ids = s_ids
        elif role == "explore":
            assert seed_state is not None
            if emit_explore_ids:
                o_far, e_ids = self.op(
                    "FR_AnyIetAttention",
                    qkvg_f16,
                    self.f16(iq),
                    self.f32(ik),
                    self.f32(freq),
                    seed_state[0],
                    seed_state[1],
                    count=2,
                    mode=1,
                    n_near=int(blk.n_near),
                    half_qk=int(far_f16),
                    emit_ids=1,
                )
                cur_ids = e_ids
            else:
                o_far = self.op(
                    "FR_AnyIetAttention",
                    qkvg_f16,
                    self.f16(iq),
                    self.f32(ik),
                    self.f32(freq),
                    seed_state[0],
                    seed_state[1],
                    count=1,
                    mode=1,
                    n_near=int(blk.n_near),
                    half_qk=int(far_f16),
                    emit_ids=0,
                )
        elif role == "reuse":
            assert reuse_ids is not None
            o_far = self.op(
                "FR_AnyIetAttention",
                qkvg_f16,
                self.f16(iq),
                self.f32(ik),
                self.f32(freq),
                reuse_ids,
                count=1,
                mode=2,
                n_near=int(blk.n_near),
                half_qk=int(far_f16),
                emit_ids=0,
            )
        else:
            raise ValueError(f"Unknown IET role: {role!r}")

        out = self.op(
            "FR_AnyIetPostFFN",
            x,
            qkvg_f16,
            self.f16(pq_n),
            self.f16(pk_n),
            o_far,
            self.f16(blk.proj.weight.detach().t().contiguous()),
            self.bias_f32(blk.proj, 128),
            self.f32(blk.norm2.weight),
            self.f32(blk.norm2.bias),
            self.f16(blk.ffn.fc1.weight.detach().t().contiguous()),
            self.bias_f32(blk.ffn.fc1, 256),
            self.f32(blk.ffn.norm_g.weight),
            self.f32(blk.ffn.norm_g.bias),
            self.f32(dw_w),
            self.bias_f32(blk.ffn.dw, 128),
            self.f16(blk.ffn.fc2.weight.detach().t().contiguous()),
            self.bias_f32(blk.ffn.fc2, 128),
            n_near=int(blk.n_near),
            near_shift=int(blk.near_shift),
            half_qk_near=int(near_f16),
        )
        return out, out_seed_state, cur_ids

    def build(self, model: Any) -> float:
        h_in, w_in = self.h_in, self.w_in
        feat = self.op("Sub", INPUT, self.f32(model.mean))
        full_f = self.op("Gelu", self.conv2d(feat, model.stem_full, force_fp32=True), approximate="none")
        x_full_f = self.op("Concat", feat, full_f, axis=1)
        stem_c = 3 + int(model.stem_full.weight.shape[0])
        first_f = self.conv2d(self.pixel_unshuffle2(x_full_f, stem_c, h_in, w_in), model.stem_pack, force_fp32=True)
        s_first_f = self.conv2d(self.pack_origin11(x_full_f, stem_c, h_in, w_in), model.stem_pack, force_fp32=True)

        full = self.cast_lowp(full_f)
        first = self.cast_lowp(first_f)
        state = self.nhwc(first)
        s_state = self.nhwc(self.cast_lowp(s_first_f))

        x_g2: str | None = None
        s_g2: str | None = None
        for g_idx, group in enumerate(model.groups):
            group_input = state
            local = model.plus.local if g_idx < 2 else None
            local_start = 3 * g_idx
            seed_state: tuple[str, str] | None = None
            reuse_ids: str | None = None
            reads: list[str] = []
            rev = 0

            for i, blk in enumerate(group.blocks):
                block_input = state
                role = group.iet_roles.get(i, "std")
                emit_exp = role == "explore" and group.iet_roles.get(i + 1) == "reuse"
                state, seed_state, cur_ids = self.bifocal_block(
                    state,
                    blk,
                    role=role,
                    rev=rev,
                    seed_state=seed_state,
                    reuse_ids=reuse_ids,
                    emit_explore_ids=emit_exp,
                )
                rev = 0 if role != "std" else (1 - rev)
                if role == "seed" or (role == "explore" and emit_exp):
                    reuse_ids = cur_ids
                if local is not None and i in (0, 2, 4):
                    state = self.local_detail_add(state, block_input, local[local_start + i // 2])
                reads.append(state)
                if group.mid_conv is not None and i + 1 == group.mid_idx:
                    state = self.conv3x3_res(state, group.mid_conv, mode=1)
                    rev = 0

            state = self.group_exit(
                reads,
                state,
                group.six,
                skip_nhwc=group_input,
                skip_gain=model.plus.group_gain[g_idx],
            )

            if g_idx == 0:
                s_state = self.phase_crossing(s_state, state, model.cross_g0)
            elif g_idx == 2:
                s_state = self.phase_crossing(s_state, state, model.cross_g2)
                s_g2 = s_state
                s_00 = self.op("FR_AnyOriginShift", s_state, mode=1)
                state = self.op("Add", state, self.linear_nhwc(s_00, model.rev_proj_g2))
                x_g2 = state
            elif g_idx == 4:
                s_state = self.standalone_ffn_add(s_state, model.side_norm_g4, model.side_ffn_g4)
                s_state = self.phase_crossing(s_state, state, model.cross_g4)
                s_00_4 = self.op("FR_AnyOriginShift", s_state, mode=1)
                state = self.op("Add", state, self.linear_nhwc(s_00_4, model.rev_proj_g4))
                state = self.regional_atd(state, model.atd_g4)

        assert x_g2 is not None and s_g2 is not None

        # G5 bridge
        y_state = self.conv3x3_res(state, model.mid_conv_g5, mode=1)
        dy_lr = self.pixel_shuffle2(self.nchw(self.linear_nhwc(y_state, model.chart_d)))
        ef_lr = self.nchw(self.linear_nhwc(self.nhwc(full), model.chart_e))
        chart_c = int(model.chart_e.weight.shape[0])
        z0 = self.nhwc(self.pixel_unshuffle2(self.op("Add", dy_lr, ef_lr), chart_c, h_in, w_in))

        # 13 G5 blocks
        cur = z0
        h1 = h2 = u = z0
        seed_state = None
        reuse_ids = None
        rev = 0
        for idx, blk in enumerate(model.g5_blocks):
            role = model.g5_roles.get(idx, "std")
            emit_exp = role == "explore" and model.g5_roles.get(idx + 1) == "reuse"
            cur, seed_state, cur_ids = self.bifocal_block(
                cur,
                blk,
                role=role,
                rev=rev,
                seed_state=seed_state,
                reuse_ids=reuse_ids,
                emit_explore_ids=emit_exp,
            )
            rev = 0 if role != "std" else (1 - rev)
            if role == "seed" or (role == "explore" and emit_exp):
                reuse_ids = cur_ids
            if idx == 3:
                h1 = cur
            elif idx == 7:
                h2 = cur
            elif idx == 11:
                u = cur
        h13 = cur

        # Multi-tap synthesis (fused 3-tap readout + residual)
        theta_t = float(torch.tanh(model.cell2_theta.detach().float()).item())
        alpha_u = 1.0 + 0.5 * theta_t
        w_mt = torch.stack(
            (
                model.synth_0.weight.detach().float().t() * 0.5,
                model.synth_1.weight.detach().float().t() * 0.5,
                model.g5_proj13.weight.detach().float().t() * 0.25,
            ),
            dim=0,
        ).contiguous()
        x5_prime = self.op(
            "FR_AnyMultiTapReadout",
            y_state,
            z0,
            h1,
            h2,
            u,
            h13,
            self.lowp(w_mt),
            c_u=float(0.5 * alpha_u),
        )
        g_state = self.conv3x3_res(x5_prime, model.conv_g5, mode=1)
        s_state = self.phase_crossing(s_state, g_state, model.cross_g5)

        # Dual-origin tail
        body = self.op("Add", self.conv2d(self.nchw(g_state), model.conv_after), first)
        primary_packed = self.scale_lowp(self.pixel_attention(self.conv2d(body, model.tail_unpack), model.pre_unpack_pa), 2.0)
        side_packed = self.scale_lowp(
            self.pixel_attention(self.nchw(self.linear_nhwc(s_state, model.side_unpack)), model.pre_unpack_pa), 2.0
        )
        up_c = int(model.tail_unpack.weight.shape[0]) // 4
        up_0 = self.pixel_shuffle2(primary_packed)
        up_1 = self.unpack_origin11_fill(side_packed, up_0, up_c, h_in, w_in)
        t_0 = self.op("Gelu", self.conv2d(self.op("Concat", up_0, full, axis=1), model.tail_mix), approximate="none")
        t_1 = self.op("Gelu", self.conv2d(self.op("Concat", up_1, full, axis=1), model.tail_mix), approximate="none")
        t_act = self.scale_lowp(self.op("Add", t_0, t_1), 0.5)

        # G2 side taps
        tap_c = int(model.phase_head.side_tap.weight.shape[0]) // 4
        p_0 = self.pixel_shuffle2(self.conv2d(self.nchw(x_g2), model.phase_head.side_tap))
        p_1 = self.unpack_origin11_fill(self.conv2d(self.nchw(s_g2), model.phase_head.side_tap), p_0, tap_c, h_in, w_in)
        p_bar = self.scale_lowp(self.op("Add", p_0, p_1), 0.5)

        # Haar exit refinement tower (2 blocks)
        src = self.op(
            "FR_AnyHaar32",
            g_state,
            t_act,
            p_bar,
            full,
            self.i32(model.perm_idx),
            self.f32(model.perm_sgn.detach().contiguous().view(128)),
        )
        p1, _, _ = self.bifocal_block(src, model.priv_block, rev=0)
        p_out, _, _ = self.bifocal_block(p1, model.priv_block_2, rev=1)
        dv_pu = self.linear_nhwc(self.op("Sub", p_out, src), model.priv_proj)
        t_prime = self.op("Add", t_act, self.scale_lowp(self.pixel_shuffle2(self.nchw(dv_pu)), 0.125))

        # PhaseHead (folded)
        ph = model.phase_head
        ab = self.conv2d(self.op("Concat", t_prime, full, p_bar, axis=1), ph.in_conv)
        pa = self.slice_4d(ab, [0, 0, 0, 0], [1, int(ph.hid), h_in, w_in])
        pb_t = self.slice_4d(ab, [0, int(ph.hid), 0, 0], [1, int(ph.hid) * 2, h_in, w_in])
        pb_ln = self.nchw(self.ln_affine(self.nhwc(pb_t), ph.gate_norm))
        w_dw, b_dw = (ph.gate_dw.weight, ph.gate_dw.bias) if not ph.split_chroma else ph.effective_gate_dw()
        w12, b12 = ph.effective_haar_out()
        pv = self.op(
            "Mul",
            self.op("Gelu", pa, approximate="none"),
            self.op(
                "Sigmoid",
                self.conv2d(pb_ln, ph.in_conv, weight=w_dw, bias=b_dw, padding=(1, 1), groups=int(ph.hid)),
            ),
        )
        ph_out = self.conv2d(pv, ph.in_conv, weight=w12, bias=b12, padding=(1, 1), groups=1)
        out_pre = self.op("Add", self.conv2d(t_act, model.tail_last), ph_out)

        out_nhwc = self.pixel_attention_to_nhwc(out_pre, model.pre_rgb_pa, scale2=True)
        detail_nhwc = self.pixel_attention_to_nhwc(self.conv2d(t_prime, model.plus.project), model.plus.project_pa)
        raw = self.op(
            "FR_AnyPlusFuse27",
            INPUT,
            out_nhwc,
            self.nhwc(t_prime),
            detail_nhwc,
            self.lowp(_pack_hr27_f32(model)),
            emit_base=0,
        )
        if model.luma_guard is not None:
            raw = self.op("FR_AnyLumaGuard", INPUT, raw, self.f32(model.luma_guard.strength.detach().float()))
        self.nodes[-1].output[0] = OUTPUT
        return alpha_u


_ELEM_BYTES: dict[int, int] = {
    int(TensorProto.FLOAT): 4,
    int(TensorProto.FLOAT16): 2,
    int(TensorProto.BFLOAT16): 2,
    int(TensorProto.INT32): 4,
    int(TensorProto.INT64): 8,
}


def _graph_digest(proto: onnx.ModelProto) -> str:
    graph = proto.graph
    desc = onnx.ModelProto()
    desc.CopyFrom(proto)
    del desc.metadata_props[:]
    for w, raw in zip(desc.graph.initializer, graph.initializer, strict=True):
        bpe = _ELEM_BYTES.get(int(w.data_type))
        if w.external_data or w.data_location or bpe is None:
            raise UserError(f"Unsupported or external weight in FlashRelay graph: {w.name}")
        expected = math.prod(w.dims) * bpe
        if len(raw.raw_data) != expected:
            raise UserError(f"Invalid weight byte length in FlashRelay graph: {w.name}")
        if w.data_type == TensorProto.BFLOAT16:
            u16 = np.frombuffer(raw.raw_data, dtype=np.uint16)
            if bool(np.any((u16 & 0x7F80) == 0x7F80)):
                raise UserError(f"Non-finite BF16 weight in FlashRelay graph: {w.name}")
        elif w.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
            if not np.isfinite(nh.to_array(raw)).all():
                raise UserError(f"Non-finite weight in FlashRelay graph: {w.name}")
        # Keep INT32 / INT64 control tensors (reshape dims, slice indices, pad amounts, perm_idx)
        # in the digest so tampering with indexing or shape constants invalidates topology!
        if w.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
            w.ClearField("raw_data")
    return hashlib.sha256(desc.SerializeToString(deterministic=True)).hexdigest()


@torch.no_grad()
def export_onnx_any(
    checkpoint: Path,
    state: dict[str, Any],
    scale: int,
    size: tuple[int, int],
    family: str,
    *,
    precision: str = "auto",
) -> tuple[bytes, dict[str, Any]]:
    """Export an arbitrary-size, multi-arch BF16/FP16 FlashRelay W8 ONNX + manifest."""
    if family not in ANY_REVISIONS:
        raise UserError(f"Unsupported FlashRelay family: {family!r}")
    if scale != 2:
        raise UserError(f"FlashRelay W8 supports 2x scale, got {scale}x.")
    height, width = int(size[0]), int(size[1])
    try:
        parse_size(size_text((height, width)))
        check_indexing("--size", (height, width))
    except Exception as error:
        raise UserError(str(error)) from error

    cls, revision = ANY_REVISIONS[family]
    source_schema = list(cls._schema)
    try:
        net = cls.from_state_dict(state).eval()
        model = _fold(net)
    except (ValueError, KeyError, RuntimeError) as error:
        raise UserError(f"Could not load {family}: {error}") from error

    peaks, max_peak = probe_activation_peaks(model)
    if precision == "auto":
        resolved_precision = "bf16" if max_peak > 16000.0 else "fp16"
    elif precision in ("bf16", "fp16"):
        if precision == "fp16" and max_peak > 16000.0:
            raise FP16RangeError(
                f"Unsafe FP16 activation peak ({max_peak:.1f} > 16000); use --precision bf16 (or --precision auto)."
            )
        resolved_precision = precision
    else:
        raise UserError(f"Unsupported --precision {precision!r}; expected auto, fp16, or bf16.")

    g = _AnyGraph(height, width, resolved_precision)
    alpha_u = g.build(model)
    args = [oh.make_tensor_value_info(INPUT, TensorProto.FLOAT, [1, 3, height, width])]
    out = [oh.make_tensor_value_info(OUTPUT, TensorProto.FLOAT, [1, 3, height * 2, width * 2])]
    graph = oh.make_graph(g.nodes, family, args, out, g.weights)
    proto = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 20)], ir_version=9)
    topology = _graph_digest(proto)
    if not 0.5 <= alpha_u <= 1.5:
        raise UserError("Invalid FlashRelay synthesis coefficient.")

    with checkpoint.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    spec = {
        "scale": 2,
        "dynamic": False,
        "height": height,
        "width": width,
        "alignment": ALIGNMENT,
        "precision": resolved_precision,
        "input_name": INPUT,
        "output_name": OUTPUT,
        "model": family,
    }
    manifest = {
        "format": "flashrelay-trt",
        "family": family,
        "plugin_family": ANY_PLUGIN_FAMILY,
        "schema": source_schema,
        "backend_revision": revision,
        "specialization": spec,
        "structure": {"topology": topology, "alpha_u": alpha_u},
        "checkpoint_sha256": sha,
        "tail": {"tail_precision": resolved_precision, "tail_scale": 1.0, "peaks": peaks},
        "graph": {"blocks": 48, "iet": 9, "half_qk": g.half_qk_blocks, "ocab": 0},
        "ops": dict(Counter(node.op_type for node in proto.graph.node)),
    }
    oh.set_model_props(proto, {MANIFEST_KEY: json.dumps(manifest, separators=(",", ":"))})
    return proto.SerializeToString(), manifest


def read_manifest_any(proto: onnx.ModelProto, manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate an arbitrary-size/BF16 FlashRelay W8 ONNX manifest and graph integrity."""
    family = manifest.get("family")
    if not isinstance(family, str) or family not in ANY_REVISIONS:
        raise UserError("Expected a flashrelay_details or flashrelay_denoise ONNX manifest.")
    cls, revision = ANY_REVISIONS[family]
    spec = manifest.get("specialization")
    if (
        not isinstance(spec, dict)
        or manifest.get("backend_revision") != revision
        or manifest.get("plugin_family") != ANY_PLUGIN_FAMILY
        or manifest.get("format") != "flashrelay-trt"
        or manifest.get("schema") != list(cls._schema)
        or len(proto.metadata_props) != 1
    ):
        raise UserError("Invalid FlashRelay W8 any-size graph metadata.")

    try:
        height, width = int(spec["height"]), int(spec["width"])
        scale = int(spec["scale"])
        precision = str(spec["precision"])
        parse_size(size_text((height, width)))
        check_indexing("--size", (height, width))
    except Exception as error:
        raise UserError(f"Invalid specialization in FlashRelay ONNX manifest: {error}") from error

    expected_spec = {
        "scale": 2,
        "dynamic": False,
        "height": height,
        "width": width,
        "alignment": ALIGNMENT,
        "precision": precision,
        "input_name": INPUT,
        "output_name": OUTPUT,
        "model": family,
    }
    if scale != 2 or precision not in ("bf16", "fp16") or spec != expected_spec:
        raise UserError("Invalid FlashRelay W8 specialization metadata.")

    digest = manifest.get("checkpoint_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
        raise UserError("Missing or invalid W8 checkpoint hash.")

    structure = manifest.get("structure")
    if not isinstance(structure, dict):
        raise UserError("Missing structure record in FlashRelay ONNX manifest.")
    alpha_u = structure.get("alpha_u")
    if not isinstance(alpha_u, (int, float)) or not (0.5 <= float(alpha_u) <= 1.5):
        raise UserError("Invalid FlashRelay synthesis coefficient in manifest.")
    # Validate ONNX graph I/O names, dtypes, and static shapes match the manifest specialization.
    if len(proto.graph.input) != 1 or len(proto.graph.output) != 1:
        raise UserError("FlashRelay ONNX graph must have exactly 1 input and 1 output.")
    g_in, g_out = proto.graph.input[0], proto.graph.output[0]
    in_dims = [d.dim_value for d in g_in.type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in g_out.type.tensor_type.shape.dim]
    if (
        g_in.name != INPUT
        or g_out.name != OUTPUT
        or g_in.type.tensor_type.elem_type != TensorProto.FLOAT
        or g_out.type.tensor_type.elem_type != TensorProto.FLOAT
        or in_dims != [1, 3, height, width]
        or out_dims != [1, 3, height * 2, width * 2]
    ):
        raise UserError("FlashRelay ONNX graph I/O signature does not match manifest specialization.")

    topology = _graph_digest(proto)
    if structure.get("topology") != topology:
        raise UserError("Unexpected FlashRelay W8 graph topology or tampered ONNX nodes.")
    return manifest
