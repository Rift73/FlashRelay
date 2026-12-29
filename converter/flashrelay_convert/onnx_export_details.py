"""Static 2x Details export. Build plugin inputs directly from folded CPU weights.

The ordering of 32-channel MMA fragments, Fourier features, window bias and
reconstruction phases is part of the CUDA ABI, not an ONNX layout choice.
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
from onnx import helper as oh, numpy_helper as nh
import torch
from torch import Tensor

from . import UserError
from .vendor import flashrelay_arch as arch

MANIFEST_KEY = "flashrelay.tensorrt.export"
REVISION = "details-six-1"
SIZE = (576, 576)
INPUT = "input_aligned_4"
OUTPUT = "output"


def _mma(n: int) -> Tensor:
    return torch.arange(n).reshape(-1, 4, 4, 2).transpose(1, 2).reshape(-1)


def _qkv(layer, duo: bool, register_query: bool):
    order = _mma(448)
    w = layer.weight[order]
    w[192:320] = layer.weight[192:320]
    b = layer.bias.clone()
    b[192:320] = layer.bias[192:320][_mma(128)]
    if not duo:
        return w.half(), b.half()
    # Unshifted near panels share registers with the two far panels.
    if register_query:
        pieces = []
        for i, start in enumerate((2, 6, 0, 4)):
            for j in range(2):
                q = 24 * (start + j)
                g = 256 + 32 * j + 8 * i
                pieces.extend((torch.arange(q, q + 24), torch.arange(g, g + 8)))
        col = torch.cat([*pieces, torch.arange(192, 256), torch.arange(320, 448)])
        col[128:192] = col[order[128:192]]
    else:
        columns = torch.arange(448)
        col = torch.cat(
            [
                torch.cat(
                    (columns[:192].view(8, 24), columns[192:256].view(8, 8)), 1
                ).flatten(),
                columns[256:],
            ]
        )
    return w[order[col[order]]].half(), b[col].half()


def _conv_weight(w: Tensor) -> Tensor:
    return (
        w.reshape(len(w), -1, 32, 3, 3)
        .permute(1, 3, 4, 0, 2)
        .reshape(-1, len(w), 32)
        .half()
    )


def _oca_bias(table: Tensor) -> Tensor:
    # Each lane reads two adjacent eight-key fragments as one uint4.
    lane = torch.arange(32)
    base = 15 + torch.arange(8)[:, None] * 8 + 2 * (lane % 4) - lane // 4
    index = base[..., None] + torch.tensor([0, 1, -8, -7])
    tiled = (
        table.view(79, 79, 4)[:, index].permute(4, 0, 1, 2, 3).reshape(4, 79, 8, 128)
    )
    paired = torch.stack((tiled[:, :, 2:], tiled[:, :, :6]), 1)
    return paired.reshape(-1, 2, 32, 4).transpose(1, 2).reshape(4, 158, 6, 128).half()


def _qk_half_fits(
    w_q: Tensor,
    b_q: Tensor,
    g_q: Tensor,
    off_q: Tensor,
    w_k: Tensor,
    b_k: Tensor,
    g_k: Tensor,
    off_k: Tensor,
    pq: Tensor,
    pk: Tensor,
    n_heads: int,
    limit: float = 16000.0,
) -> int:
    """Rigorous spectral worst-case upper bound on scaled FP16 Q@K^T logits (incl. both k=16 MMA halves)."""
    c_in = float(w_q.shape[1])
    sqrt_c = math.sqrt(c_in)
    log2e_inv_sqrt24 = 1.4426950408889634 / math.sqrt(24.0)

    def _prep(w: Tensor, b: Tensor, g: Tensor, off: Tensor) -> tuple[Tensor, Tensor]:
        wd, bd, gd, od = w.double(), b.double(), g.double(), off.double()
        m = wd * gd
        m = m - m.mean(dim=1, keepdim=True)
        ctr = wd @ od + bd
        return m.view(n_heads, 24, -1), ctr.view(n_heads, 24)

    mq, cq = _prep(w_q, b_q, g_q, off_q)
    mk, ck = _prep(w_k, b_k, g_k, off_k)
    pqd, pkd = pq.double(), pk.double()

    worst = 0.0
    for h in range(n_heads):
        pos_b = float(
            (pqd[h].abs().max(dim=0).values * pkd[h].abs().max(dim=0).values)
            .sum()
            .item()
        )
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


def _hr59(model) -> Tensor:
    """Re-index a cross-correlation, without folding residuals or changing coefficients.

    An LR cell contributes to HR coordinates -1..2 on both axes. For each
    output phase, the source cell is either local or the adjacent cell on
    that phase's side. Each half4 is one input channel's four PS2 phases.
    """
    w = torch.cat((model.hr_refine.weight, model.plus.hr.weight), 1).half().numpy()
    # Physical LR channel 3 is padding between RGB and t_prime.
    idx = np.r_[0:3, 4:60]
    packed = np.zeros((15, 6, 8, 4, 4), dtype=np.float16)
    for py, px, ny, nx, iy, ix in np.ndindex(2, 2, 2, 2, 2, 2):
        ky = 1 + iy - py + 2 * ny * (2 * py - 1)
        kx = 1 + ix - px + 2 * nx * (2 * px - 1)
        if 0 <= ky < 3 and 0 <= kx < 3:
            col = 2 * (2 * py + px) + nx
            for color in range(3):
                packed[idx // 4, 2 * color + ny, col, idx % 4, 2 * iy + ix] = w[
                    color, :, ky, kx
                ]
    return torch.from_numpy(packed.reshape(15, 6, 32, 4))


def _stem(weight: Tensor) -> Tensor:
    w = torch.nn.functional.pad(weight.half(), (0, 0, 0, 0, 0, 80 - weight.size(1)))
    w = w.permute(2, 3, 0, 1).reshape(9, 128, 80)
    tail = torch.nn.functional.pad(w[:, :, 64:], (0, 0, 0, 0, 0, 1))
    tail = tail.reshape(5, 2, 128, 16).transpose(1, 2).reshape(5, 128, 32)
    return torch.cat((w[:, :, :32], w[:, :, 32:64], tail))


def _winograd(model) -> tuple[Tensor, Tensor]:
    hw, hb = model.phase_head.effective_haar_out()
    w = torch.cat((model.tail_last.weight, hw), 1).half()
    b = (model.tail_last.bias + hb).half()
    w = torch.nn.functional.pad(w, (0, 0, 0, 0, 0, 0, 0, 4))
    g = torch.tensor(
        [[1.0, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]], dtype=torch.float64
    )
    return torch.einsum(
        "ia,ocab,jb->ijoc", g, w.double(), g
    ).half(), torch.nn.functional.pad(b, (0, 4))


def _pair(layer) -> tuple[Tensor, Tensor]:
    return layer.weight.half(), layer.bias.half()


def _packed_conv(layer) -> tuple[Tensor, Tensor]:
    return _conv_weight(layer.weight), layer.bias.half()


def _ffn_end(layer) -> tuple[Tensor, ...]:
    return (
        layer.norm_g.weight.float(),
        layer.norm_g.bias.float(),
        layer.dw.weight.squeeze(1).permute(1, 2, 0).float(),
        layer.dw.bias.float(),
        layer.fc2.weight[_mma(128)].T.half(),
        layer.fc2.bias.half(),
    )


def _cross(layer) -> tuple[Tensor, ...]:
    w, b = _pair(layer.proj_x)
    return (*_pair(layer.norm_x), w.view(32, 4, 128).transpose(0, 1), b.view(32, 4).T)


def _projection(layer) -> tuple[Tensor, Tensor]:
    return layer.weight[_mma(len(layer.weight))].half(), layer.bias.half()


class _Graph:
    def __init__(self):
        self.nodes = []
        self.weights = []

    def op(self, typ, *inputs, count=1, **attrs):
        name = f"{typ}_{len(self.nodes)}"
        args = []
        for i, value in enumerate(inputs):
            if isinstance(value, Tensor):
                param = f"{name}_w{i}"
                data = value.detach().contiguous().numpy()
                if not np.isfinite(data).all():
                    raise UserError(f"Non-finite export weight: {param}")
                self.weights.append(nh.from_array(data, name=param))
                value = param
            args.append(value)
        outputs = [f"{name}_{i}" for i in range(count)]
        if typ == "Six_PlusFuse59":
            outputs = [OUTPUT]
        self.nodes.append(oh.make_node(typ, args, outputs, name=name, **attrs))
        return outputs[0] if count == 1 else outputs

    def nhwc(self, x):
        return self.op("Transpose", x, perm=[0, 2, 3, 1])

    def nchw(self, x):
        return self.op("Transpose", x, perm=[0, 3, 1, 2])

    def conv(self, x, layer, **attrs):
        k = layer.weight.size(-1)
        return self.op(
            "Conv", x, *_pair(layer), kernel_shape=[k, k], pads=[k // 2] * 4, **attrs
        )

    def local(self, skip, x, layer):
        y = self.conv(self.nchw(skip), layer.down)
        y = self.conv(self.op("Gelu", y, approximate="none"), layer.up)
        return self.op("Six_ECA", x, self.nhwc(y), layer.eca.weight.float().view(3))

    def block(
        self,
        x,
        b,
        rev,
        *,
        role=None,
        route=(),
        emit=False,
        exit_inputs=(),
        full_qk=False,
    ):
        near_q, near_k = b.near_pos.factors_rect(8, 8)
        positions = [near_q.half(), near_k.half()]
        if b.n_far:
            far_q, far_k = b.far_pos.factors_rect(32, 32)
            if role:
                iq, ik = arch._details_fourier_local_and_axis(b.far_pos, 1, 1)[:2]
                positions.extend((iq.half(), ik.float(), b.far_pos.frequency.float()))
            else:
                positions.extend((far_q.half(), far_k.half()))
        w, bias = b.qkvg.weight, b.qkvg.bias
        parts = [(0, b.n_near, near_q, near_k)]
        if b.n_far:
            parts.append((b.n_near * 24, b.n_far, far_q, far_k))
        half = b.n_far > 0 and not full_qk
        if half:
            for start, heads, pq, pk in parts:
                q = slice(start, start + 24 * heads)
                k = slice(96 + start, 96 + start + 24 * heads)
                if not _qk_half_fits(
                    w[q],
                    bias[q],
                    b.norm1.weight,
                    b.norm1.bias,
                    w[k],
                    bias[k],
                    b.norm1.weight,
                    b.norm1.bias,
                    pq,
                    pk,
                    heads,
                ):
                    raise UserError(
                        "Attention bounds exceed this FP16 engine's safe range."
                    )
        duo = half and role is None

        attrs = dict(
            near_shift=b.near_shift, hwc8=0, pack_qk=1, v_perm=1, half_qk=int(half)
        )
        inputs = (
            *_pair(b.norm1),
            *_qkv(b.qkvg, half, duo and b.n_near == 2 and b.near_shift == 0),
        )
        end = (*_pair(b.norm2), *_projection(b.ffn.fc1), *_ffn_end(b.ffn))
        if role:
            mode = {"seed": 0, "explore": 1, "reuse": 2}[role]
            keep = role == "seed" or emit
            y = self.op(
                "FR4R_TileRoutedBlock",
                x,
                *inputs,
                *positions,
                *route[: (0, 2, 1)[mode]],
                mode=mode,
                emit_ids=int(keep),
                qk_norm=0,
                count=3 if mode == 0 else 1 + int(keep),
                **attrs,
            )
            if keep:
                y, *route = y
            z = self.op("FR316_FfnAdd", y, *_projection(b.proj), x, *end, *inputs)
            return z, route
        attrs.update(rev=rev, n_near=b.n_near, far_shift=16 if b.far_shift else 0)
        if duo:
            attrs["qk_norm"] = 0
        op = (
            ("Six_DuoExit" if exit_inputs else "Six_DuoV1")
            if duo
            else "FR_TransformerBlockAdd"
        )
        y = self.op(
            op,
            x,
            *inputs,
            *positions,
            *_projection(b.proj),
            *end,
            *exit_inputs,
            **attrs,
        )
        return y, route

    def group(self, k, x, group, plus):
        original = x
        route = ()
        taps = []
        rev = 0
        for i, b in enumerate(group.blocks):
            role = group.iet_roles.get(i)
            z, route = self.block(x, b, rev, role=role, route=route)
            rev = 0 if role else 1 - rev
            if k < 2 and i in (0, 2, 4):
                z = self.local(x, z, plus.local[3 * k + i // 2])
            taps.append(z)
            x = z
            if group.mid_conv is not None and i + 1 == group.mid_idx:
                x = self.op("FR312_Residual128", x, x, *_packed_conv(group.mid_conv))
                rev = 0
                x = self.nhwc(self.nchw(x))
        m = group.six
        a = m.ocab
        f = a.ffn
        qkv = self.op("Six_NormQKV", x, *_pair(a.norm1), *_projection(a.qkv))
        attn = self.op("Six_Overlap32Pair", qkv, _oca_bias(a.table))
        proj = a.proj.weight[_mma(128)].reshape(128, 4, 32).transpose(0, 1).half()
        w, bias = _pair(f.fc_gate_value)
        w = w.view(2, 4, 64, 128).transpose(0, 1).reshape(4, 128, 128)
        gate = (
            w[:, _mma(128)].reshape(4, 128, 4, 32).transpose(1, 2).reshape(16, 128, 32)
        )
        bias = bias.view(2, 4, 64).transpose(0, 1).reshape(512)
        skip, ff = self.op(
            "Six_Add128LNSwiGLU",
            attn,
            proj,
            a.proj.bias.half(),
            x,
            *_pair(a.norm2),
            gate,
            bias,
            count=2,
        )
        out = torch.cat((m.dense.weight, f.fc_out.weight), 1)[_mma(128)]
        out = out.reshape(128, -1, 32).transpose(0, 1).half()
        bias = (m.dense.bias + f.fc_out.bias).half()
        dw, db = _pair(f.dwconv)
        filt = (
            torch.cat((dw.reshape(256, 9), db[:, None]), 1)
            .reshape(8, 32, 10)
            .transpose(1, 2)
        )
        z = self.op(f"Six_DWJoint{len(taps)}", *taps, ff, skip, out, bias, filt)
        conv, weight = self.op(
            "Six_ConvGate",
            z,
            *_packed_conv(m.edge._folded_conv),
            m.eca.weight.view(3).float(),
            count=2,
        )
        z = self.op("Add", z, self.op("Mul", conv, weight))
        gain = plus.group_gain[k].view(1, 1, 1, 128).half()
        return self.op("Add", z, self.op("Mul", original, gain))

    def build(self, model):
        m = model
        op = self.op
        center = op("Sub", op("Cast", INPUT, to=10), m.mean.half())
        rgb = self.conv(center, m.stem_full, dilations=[1, 1], group=1, strides=[1, 1])
        full = op("FR312_StemGelu", self.nhwc(rgb))
        shared = (full, center, _stem(m.stem_pack.weight), m.stem_pack.bias.half())
        first = op("FR312_StemRead0", *shared)
        state = self.group(0, first, m.groups[0], m.plus)
        side = op("Six_StemCrossB", *shared, state, *_cross(m.cross_g0))
        state = self.group(1, state, m.groups[1], m.plus)
        state = self.group(2, state, m.groups[2], m.plus)
        side = op(
            "Six_ConvCrossB",
            side,
            *_packed_conv(m.cross_g0.conv_s),
            state,
            *_cross(m.cross_g2),
        )
        side2 = op("Six_GeluResidual128", side, *_packed_conv(m.cross_g2.conv_s))
        side = self.nhwc(self.nchw(side2))
        state2 = op("FR_ReverseProjAdd", side, *_pair(m.rev_proj_g2), state, mode=1)
        state = self.group(3, state2, m.groups[3], m.plus)
        state = self.group(4, state, m.groups[4], m.plus)
        f = m.side_ffn_g4
        y = op(
            "FR_NormGemmPacked",
            side,
            *_pair(m.side_norm_g4),
            *_projection(f.fc1),
            do_gelu=1,
            n_out=256,
        )
        side = op("FR_SpatialFFNAddPacked", y, *_ffn_end(f), side)
        side = op("Six_CrossB", state, *_cross(m.cross_g4), side)
        side = op("Six_GeluResidual128", side, *_packed_conv(m.cross_g4.conv_s))
        side = self.nhwc(self.nchw(side))
        state = op("FR_ReverseProjAdd", side, *_pair(m.rev_proj_g4), state, mode=1)
        dk, dv, pool, read, gate = m.atd_g4.effective_params()
        state = op(
            "FR_RegionalATD",
            state,
            dk.half(),
            dv.float(),
            gate.float(),
            pool.float(),
            read.float(),
        )
        chart = m.chart_d.weight.T.half().reshape(8, 16, 128).transpose(1, 2)
        main, seed = op(
            "Six_ConvChart123",
            state,
            *_packed_conv(m.mid_conv_g5),
            full,
            chart,
            m.chart_e.weight.half(),
            count=2,
        )
        x, route, rev, taps = seed, (), 0, []
        for i, block in enumerate(m.g5_blocks):
            role = m.g5_roles.get(i)
            x, route = self.block(x, block, rev, role=role, route=route, emit=i == 4)
            rev = 0 if role else 1 - rev
            if i in (3, 7, 11):
                taps.append(x)
        coeff = torch.stack(
            (0.5 * m.synth_0.weight, 0.5 * m.synth_1.weight, 0.25 * m.g5_proj13.weight)
        ).half()
        alpha = 1.0 + 0.5 * m.cell2_theta.float().tanh().item()
        x = op(
            "FR_MultiTapReadout",
            main,
            seed,
            *taps,
            coeff,
            x,
            alpha_u=alpha,
            n_extra=1,
            sub_mode=1,
        )
        x = op("FR312_Residual128", x, x, *_packed_conv(m.conv_g5))
        final = self.nhwc(self.nchw(x))
        side = op("Six_CrossB", final, *_cross(m.cross_g5), side)
        body = op("FR312_Residual128", x, first, *_packed_conv(m.conv_after))
        self.tail(m, body, side, full, state2, side2, final)

    def tail(self, m, body, side, full, state2, side2, final):
        op = self.op
        q = torch.arange(128).reshape(2, 2, 2, 4, 4).permute(4, 0, 2, 1, 3).reshape(-1)
        unpack = m.side_unpack.weight[q].T.half().reshape(8, 16, 128).transpose(1, 2)
        side = op(
            "Six_GeluUnpack",
            side,
            *_packed_conv(m.cross_g5.conv_s),
            unpack,
            m.side_unpack.bias[q].half(),
        )
        pa = m.pre_unpack_pa.pa_conv
        a, b = op(
            "Six_TailPA43",
            body,
            _conv_weight(m.tail_unpack.weight[q]),
            m.tail_unpack.bias[q].half(),
            side,
            pa.weight[q[_mma(128)]][:, q, 0, 0].half(),
            pa.bias[q].half(),
            count=2,
        )
        mix = m.tail_mix.weight.permute(0, 2, 3, 1).reshape(32, 432)
        mix = (
            torch.nn.functional.pad(mix, (0, 16))
            .view(32, 14, 4, 2, 4)
            .permute(1, 3, 0, 2, 4)
            .reshape(28, 32, 16)
        )
        act = op("Six_MixAct", a, b, full, mix.half(), m.tail_mix.bias.half())
        head = m.phase_head
        tap = head.side_tap
        order = torch.arange(64).reshape(16, 4).T.flatten()
        bar = op(
            "FR312_PhaseBar",
            state2,
            side2,
            _conv_weight(tap.weight[order]),
            tap.bias[order].half(),
        )
        patch = op("FR312_Haar32", act, full, bar, final)
        x, _ = self.block(patch, m.priv_block, 0, full_qk=True)
        phases = torch.arange(128).reshape(32, 4).T.flatten()
        proj = m.priv_proj.weight[phases].T[:, _mma(128)].half()
        private, _ = self.block(x, m.priv_block_2, 1, exit_inputs=(patch, proj))
        z = op("FR312_DetailRead", act, private, full, bar, *_packed_conv(head.in_conv))
        w, b = head.gate_dw.weight, head.gate_dw.bias
        z = op(
            "FR315_Gate48",
            z,
            head.gate_norm.weight.float(),
            head.gate_norm.bias.float(),
            w.squeeze(1).permute(1, 2, 0).float(),
            b.float(),
        )
        z = op("Six_Final16Split", z, act, *_winograd(m))
        w, b = _pair(m.pre_rgb_pa.pa_conv)
        rgb = op(
            "Six_PreRGB",
            z,
            torch.nn.functional.pad(w[:, :, 0, 0], (0, 4, 0, 4)),
            torch.nn.functional.pad(b, (0, 4)),
        )
        base = self.nchw(op("Six_Prime32", act, private))
        out = self.conv(base, m.plus.project)
        out = op("Mul", out, op("Sigmoid", self.conv(out, m.plus.project_pa.pa_conv)))
        up = m.plus.up
        t = self.conv(self.nchw(body), up[0])
        t = self.conv(op("Gelu", t, approximate="none"), up[2])
        t = op("Mul", t, op("Sigmoid", self.conv(t, up[3].pa_conv)))
        t = self.conv(op("DepthToSpace", t, blocksize=2, mode="CRD"), up[5])
        u, v, t = self.nhwc(base), self.nhwc(out), self.nhwc(t)
        w, b = _projection(up[6].pa_conv)
        t = op("Six_PlainPA128", t, w[:, :, 0, 0], b)
        op("Six_PlusFuse59", INPUT, rgb, u, v, t, _hr59(m))


@torch.no_grad()
def _fold(net):
    model = net.prepare_for_export()
    # The release engine packs each local EDBB after FP64 summation, then
    # rounds through FP32 to FP16. Eager FP32 uses its training rounding.
    for src, dst in zip(net.plus.local, model.plus.local, strict=True):
        for a, b in ((src.down, dst.down), (src.up, dst.up)):
            kernel, bias = a.equivalent_kernel(torch.float64)
            b.weight.copy_(kernel)
            b.bias.copy_(bias)
    return model


_SPEC = dict(
    model="flashrelay_details",
    scale=2,
    dynamic=False,
    height=576,
    width=576,
    alignment=4,
    input_name=INPUT,
    output_name=OUTPUT,
)
# Hashes operator attributes, wiring, weight shapes, dtypes and bindings.
# Only the learnt readout coefficient and the initializer bytes vary by model.
_TOPOLOGY = "f72758f4aa18da64c3be256efc2dcae895c42c3e8ea3983cdc08aa2dafa7c9d4"


def _layout(proto: onnx.ModelProto) -> tuple[str, float]:
    graph = proto.graph
    desc = onnx.ModelProto()
    desc.CopyFrom(proto)
    del desc.metadata_props[:]
    alpha = None
    for node in desc.graph.node:
        if node.op_type == "FR_MultiTapReadout":
            for field in node.attribute:
                if field.name == "alpha_u":
                    alpha, field.f = field.f, 1.0
    if alpha is None or not 0.5 <= alpha <= 1.5:
        raise UserError("Invalid FlashRelay synthesis coefficient.")
    for w, raw in zip(desc.graph.initializer, graph.initializer, strict=True):
        if w.external_data or w.data_location or w.data_type not in (1, 10):
            raise UserError("Expected embedded FP16 or FP32 weights.")
        expected = math.prod(w.dims) * (4 if w.data_type == 1 else 2)
        if len(w.raw_data) != expected or not np.isfinite(nh.to_array(raw)).all():
            raise UserError(f"Invalid weight in Details graph: {w.name}")
        w.ClearField("raw_data")
    return hashlib.sha256(desc.SerializeToString(deterministic=True)).hexdigest(), alpha


def _model(g: _Graph):
    args = [oh.make_tensor_value_info(INPUT, 1, [1, 3, 576, 576])]
    out = [oh.make_tensor_value_info(OUTPUT, 1, [1, 3, 1152, 1152])]
    graph = oh.make_graph(g.nodes, "flashrelay_details", args, out, g.weights)
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 20)], ir_version=9)


@torch.inference_mode()
def _check_range(model):
    peaks = {}
    handles = []

    def record(key, x):
        peak = float(x.float().abs().max())
        if not math.isfinite(peak) or peak > 16000:
            raise UserError(f"Unsafe FP16 activation at {key}: {peak}")
        peaks[key] = max(peaks.get(key, 0.0), peak)

    def watch(key):
        def hook(mod, args, y):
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
                or key.endswith("six.ocab.qkv")
                or (
                    key.startswith("plus.")
                    and isinstance(
                        layer,
                        (
                            torch.nn.Conv2d,
                            torch.nn.Conv1d,
                            arch.PixelAttention,
                            arch.LocalDetail,
                        ),
                    )
                )
            ):
                handles.append(layer.register_forward_hook(watch(key)))
        # Three small 64x64 calibration patches covering smooth gradients, flat 0/1 DC, and sharp 4px stripes.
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
        p1 = (
            torch.where(xx < 0.5, torch.zeros_like(xx), torch.ones_like(xx))
            .unsqueeze(0)
            .repeat(3, 1, 1)
        )
        iy = torch.arange(64).view(64, 1)
        ix = torch.arange(64).view(1, 64)
        p2 = (((ix // 4 + iy // 4) & 1).float()).unsqueeze(0).repeat(3, 1, 1)
        probe = torch.stack((p0, p1, p2), dim=0)
        record("output", model(probe))
    finally:
        for handle in handles:
            handle.remove()
    return peaks


@torch.no_grad()
def export_onnx(checkpoint: Path, state, scale, size):
    if scale != 2 or size != SIZE:
        raise UserError("Details TensorRT export requires static 2x, 576x576 input.")
    source_schema = state["_flashrelay_schema"].tolist()
    try:
        net = arch.FlashRelayDetails.from_state_dict(state).eval()
        model = _fold(net)
    except (ValueError, KeyError, RuntimeError) as e:
        raise UserError(f"Could not load FlashRelay Details: {e}") from e
    peaks = _check_range(model)
    g = _Graph()
    g.build(model)
    proto = _model(g)
    topology, alpha = _layout(proto)
    if topology != _TOPOLOGY:
        raise UserError("Unexpected Details graph for this checkpoint.")
    with checkpoint.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = {
        "format": "flashrelay-trt",
        "family": "flashrelay_details",
        "schema": source_schema,
        "backend_revision": REVISION,
        "specialization": _SPEC.copy(),
        "structure": {"topology": topology, "alpha_u": alpha},
        "checkpoint_sha256": sha,
        "tail": {"tail_precision": "fp16", "tail_scale": 1.0, "peaks": peaks},
        "graph": {"blocks": 48, "iet": 9, "half_qk": 46, "ocab": 5},
        "ops": dict(Counter(node.op_type for node in proto.graph.node)),
    }
    oh.set_model_props(
        proto, {MANIFEST_KEY: json.dumps(manifest, separators=(",", ":"))}
    )
    return proto.SerializeToString(), manifest


def read_manifest(proto: onnx.ModelProto, manifest: dict[str, Any]):
    if (
        manifest.get("backend_revision") != REVISION
        or manifest.get("format") != "flashrelay-trt"
        or manifest.get("family") != "flashrelay_details"
        or manifest.get("schema")
        not in [
            list(arch._DETAILS_SCHEMA),
            list(arch._DETAILS_HR_SCHEMA),
            list(arch._DETAILS_PRE_HR_SCHEMA),
        ]
        or manifest.get("specialization") != _SPEC
        or len(proto.metadata_props) != 1
    ):
        raise UserError("Invalid FlashRelay Details graph metadata.")
    digest = manifest.get("checkpoint_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or set(digest) - set("0123456789abcdef")
    ):
        raise UserError("Missing or invalid Details checkpoint hash.")
    topology, alpha = _layout(proto)
    if topology != _TOPOLOGY or manifest.get("structure") != {
        "topology": topology,
        "alpha_u": alpha,
    }:
        raise UserError("Unexpected FlashRelay Details wiring or readout coefficient.")
    return manifest
