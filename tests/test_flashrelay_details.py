"""CPU regression checks for the W8 family checkpoints and converter boundary."""

from pathlib import Path
import tempfile
import unittest

import onnx
import torch
from safetensors.torch import save_file

from converter.flashrelay_convert import FP16RangeError, UserError
from converter.flashrelay_convert.checkpoint import detect_family
from converter.flashrelay_convert.onnx_export import export_onnx, read_manifest
from converter.flashrelay_convert.init_denoise import initialize
from flashrelay_arch import FlashRelayDenoise, LumaGuard, flashrelay_details


class DetailsTests(unittest.TestCase):
    def test_incompatible_six_weights_are_not_partial_loads(self):
        model = flashrelay_details()
        state = model.state_dict()
        # Window variants require their own loaders even when their key names match.
        for marker in ([-6, 4, 16, 0, 0, 128, 12], [-6, 3, 32, 48, 5, 128, 12]):
            bad = dict(state, _flashrelay_schema=torch.tensor(marker, dtype=torch.int32))
            with self.assertRaises(ValueError):
                model.load_state_dict(bad, strict=False)
            with self.assertRaises(UserError):
                detect_family(bad)

        state["groups.0.six.ocab.table"] = torch.zeros(6241, 4)
        with self.assertRaises(ValueError):
            model.load_state_dict(state, strict=False)
        with self.assertRaises(UserError):
            detect_family(state)

    def test_incomplete_reconstruction_is_rejected_before_export(self):
        model = flashrelay_details()
        for key in ("hr_refine.weight", "plus.group_gain", "plus.project.weight", "plus.hr.weight"):
            with self.subTest(key=key):
                state = model.state_dict()
                del state[key]
                with self.assertRaises(UserError):
                    detect_family(state)
                with self.assertRaises(ValueError):
                    model.load_state_dict(state, strict=False)

    def test_legacy_w8_keeps_projected_detail_and_rejects_incomplete_branch(self):
        model = flashrelay_details()
        state = model.state_dict()
        state["_flashrelay_schema"] = torch.tensor([-6, 4, 8, 0, 0, 128, 12], dtype=torch.int32)
        head = state["plus.hr.weight"] = torch.randn(3, 48, 3, 3)
        for key, shape in (("0", (32, 128, 3, 3)), ("2", (128, 32, 3, 3)),
                           ("5", (128, 32, 3, 3)), ("3.pa_conv", (128, 128, 1, 1)),
                           ("6.pa_conv", (128, 128, 1, 1))):
            state[f"plus.up.{key}.weight"] = torch.zeros(shape)
            state[f"plus.up.{key}.bias"] = torch.zeros(shape[0])
        model.load_state_dict(state, strict=True)
        denoise = FlashRelayDenoise.from_details(state)
        for net in (model, denoise):
            self.assertTrue(torch.equal(net.plus.hr.weight, head[:, :16]))
            self.assertFalse(any(k.startswith("plus.up.") for k in net.state_dict()))
        self.assertEqual(state["plus.hr.weight"].size(1), 48)
        del state["plus.up.2.bias"]
        with self.assertRaises(ValueError):
            model.load_state_dict(state, strict=False)

    def test_public_checkpoint_exports_without_overlap_plugins(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "details.safetensors")
            save_file(flashrelay_details().state_dict(), str(path))
            data, _ = export_onnx(path)
        manifest = read_manifest(data)
        self.assertEqual(manifest["schema"], [-6, 6, 8, 0, 0, 128, 12])
        self.assertEqual(manifest["backend_revision"], "details-six-w8-4")
        ops = [node.op_type for node in onnx.load_from_string(data).graph.node]
        self.assertNotIn("Six_Overlap32Pair", ops)
        self.assertEqual(ops.count("Six_Dense6"), 2)
        self.assertEqual(ops.count("Six_Dense7"), 3)
        self.assertEqual(ops.count("Six_ConvGate"), 5)
        self.assertEqual(ops.count("Six_ECA"), 6)
        self.assertIn("Six_PlusFuse27", ops)


class DenoiseTests(unittest.TestCase):
    def test_transfer_keeps_details_weights_without_accepting_mixed_checkpoints(self):
        details = flashrelay_details()
        source = details.state_dict()
        denoise = FlashRelayDenoise.from_details(source)
        converted = denoise.state_dict()
        self.assertEqual(detect_family(source), ("flashrelay_details", 2))
        self.assertEqual(detect_family(converted), ("flashrelay_denoise", 2))
        self.assertEqual(converted.keys() - source.keys(), {"luma_guard.strength"})
        for name in source.keys() - {"_flashrelay_schema"}:
            self.assertTrue(torch.equal(source[name], converted[name]), name)
        with self.assertRaises(ValueError):
            details.load_state_dict(converted, strict=False)
        with self.assertRaises(ValueError):
            denoise.load_state_dict(source, strict=False)
        del converted["luma_guard.strength"]
        with self.assertRaises(UserError):
            detect_family(converted)
        legacy = dict(source, _flashrelay_schema=torch.tensor([12, 0, 0], dtype=torch.int32))
        with self.assertRaises(ValueError):
            denoise.load_state_dict(legacy, strict=False)

    def test_guard_reduces_four_pixel_grid_and_preserves_display_chroma(self):
        guard = LumaGuard()
        lr = torch.tensor([0.67, 0.55, 0.42]).view(1, 3, 1, 1).expand(1, 3, 32, 32)
        base = torch.nn.functional.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)
        phase = torch.tensor([1., 0., -1., 0.]).repeat(16)
        raw = base + (phase.view(64, 1) + phase) * (2. / 255)
        raw[..., :2, :2] = torch.tensor([-0.01, 0.2, 1.03]).view(1, 3, 1, 1)
        clean = guard(lr, raw, base)
        interior = (..., slice(24, 40), slice(24, 40))
        self.assertLess((clean - base)[interior].abs().mean(), (raw - base)[interior].abs().mean() / 2)
        self.assertTrue(torch.equal(clean[..., :2, :2], raw[..., :2, :2]))
        torch.testing.assert_close(clean.clamp(0, 1).diff(dim=1), raw.clamp(0, 1).diff(dim=1),
                                   rtol=0, atol=2e-7)

    def test_grid_near_clipping_can_return_to_original_brightness(self):
        guard = LumaGuard()
        lr = torch.tensor([5., 250.]).view(2, 1, 1, 1).expand(2, 3, 32, 32) / 255
        base = lr.repeat_interleave(2, 2).repeat_interleave(2, 3)
        wave = torch.tensor([1., 1., -1., -1.]).repeat(16)
        raw = base + wave[:, None] * wave[None, :] * (4 / 255)
        corrected = guard(lr, raw, base)
        torch.testing.assert_close(corrected, base, atol=2e-6, rtol=0.)

    def test_converter_keeps_guard_and_does_not_overwrite_existing_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            donor = Path(folder, "details.safetensors")
            target = Path(folder, "denoise.safetensors")
            save_file(flashrelay_details().state_dict(), str(donor))
            initialize(donor, target)
            with self.assertRaises(FileExistsError):
                initialize(donor, target)
            data, _ = export_onnx(target)
        manifest = read_manifest(data)
        self.assertEqual(manifest["family"], "flashrelay_denoise")
        self.assertEqual(manifest["schema"], [-6, 7, 8, 0, 0, 128, 12])
        ops = [node.op_type for node in onnx.load_from_string(data).graph.node]
        self.assertEqual(ops[-2:], ["Six_PlusFuse27", "Six_LumaGuard"])


class ArbitrarySizeAndPrecisionTests(unittest.TestCase):
    def test_arbitrary_size_exports_for_details_and_denoise(self):
        from converter.flashrelay_convert.cli import build_parser

        parser = build_parser()
        parsed = parser.parse_args(["model.safetensors", "--size", "720x540", "--precision", "bf16"])
        self.assertEqual(parsed.size, (540, 720))
        self.assertEqual(parsed.precision, "bf16")

        with tempfile.TemporaryDirectory() as folder:
            det_path = Path(folder, "details.safetensors")
            den_path = Path(folder, "denoise.safetensors")
            save_file(flashrelay_details().state_dict(), str(det_path))
            initialize(det_path, den_path)

            det_onnx, det_manifest = export_onnx(det_path, size=(540, 720), precision="bf16")
            checked_det = read_manifest(det_onnx)
            self.assertEqual(checked_det, det_manifest)
            self.assertEqual(checked_det["plugin_family"], "flashrelay_any")
            self.assertEqual(checked_det["backend_revision"], "details-any-w8-3")
            self.assertEqual(checked_det["specialization"]["height"], 540)
            self.assertEqual(checked_det["specialization"]["width"], 720)
            self.assertEqual(checked_det["specialization"]["precision"], "bf16")
            det_proto = onnx.load_from_string(det_onnx)
            det_ops = [n.op_type for n in det_proto.graph.node]
            self.assertEqual(det_ops.count("FR_AnyStdBlock"), 39)
            self.assertEqual(det_ops.count("FR_AnyIetAttention"), 9)
            self.assertEqual(det_ops.count("FR_AnyIetPostFFN"), 9)
            self.assertEqual(det_ops.count("FR_AnySixDenseAdd"), 5)
            self.assertEqual(det_ops.count("FR_AnyConv3x3Res"), 13)
            self.assertEqual(det_ops.count("FR_AnyMultiTapReadout"), 1)
            self.assertEqual(det_ops[-1], "FR_AnyPlusFuse27")

            den_onnx, _ = export_onnx(den_path, size=(64, 96), precision="fp16")
            checked_den = read_manifest(den_onnx)
            self.assertEqual(checked_den["family"], "flashrelay_denoise")
            self.assertEqual(checked_den["backend_revision"], "denoise-any-w8-3")
            self.assertEqual(checked_den["specialization"]["precision"], "fp16")
            den_proto = onnx.load_from_string(den_onnx)
            den_ops = [n.op_type for n in den_proto.graph.node]
            self.assertEqual(den_ops[-2:], ["FR_AnyPlusFuse27", "FR_AnyLumaGuard"])

            # Tampering with node attributes invalidates the manifest topology hash.
            bad_node = onnx.load_from_string(den_onnx)
            bad_node.graph.node[0].name = "tampered_node_name"
            with self.assertRaises(UserError):
                read_manifest(bad_node.SerializeToString())

            # Tampering with an INT32/INT64 control initializer (e.g., perm_idx or Slice bounds) is rejected.
            bad_int = onnx.load_from_string(den_onnx)
            for init in bad_int.graph.initializer:
                if init.data_type in (onnx.TensorProto.INT32, onnx.TensorProto.INT64) and len(init.raw_data) >= 4:
                    raw = bytearray(init.raw_data)
                    raw[0] ^= 1
                    init.raw_data = bytes(raw)
                    break
            with self.assertRaises(UserError):
                read_manifest(bad_int.SerializeToString())

            # Tampering with graph I/O dimensions is rejected.
            bad_io = onnx.load_from_string(den_onnx)
            bad_io.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 60
            with self.assertRaises(UserError):
                read_manifest(bad_io.SerializeToString())

    def test_near_qk_and_pv_bounds_are_enforced(self):
        model = flashrelay_details()
        # Case 1: High norm1.weight on g0.b0 (4 near heads) -> any exporter emits half_qk_near=0 on g0.b0.
        state_qk = model.state_dict()
        state_qk["groups.0.blocks.0.norm1.weight"] = torch.full_like(
            state_qk["groups.0.blocks.0.norm1.weight"], 12.0
        )
        with tempfile.TemporaryDirectory() as folder:
            p_qk = Path(folder, "high_near_qk.safetensors")
            save_file(state_qk, str(p_qk))
            any_onnx, _ = export_onnx(p_qk, size=(64, 64), precision="fp16", backend="any")
            proto = onnx.load_from_string(any_onnx)
            std_nodes = [n for n in proto.graph.node if n.op_type == "FR_AnyStdBlock"]
            g0b0_attrs = {a.name: a.i for a in std_nodes[0].attribute}
            self.assertEqual(g0b0_attrs["half_qk_near"], 0)
            g0b1_attrs = {a.name: a.i for a in std_nodes[1].attribute}
            self.assertEqual(g0b1_attrs["half_qk_near"], 1)

            # Case 2: Excessive V projection bias -> P@V chunk guard raises FP16RangeError on both backends.
            state_v = model.state_dict()
            b_v = state_v["groups.0.blocks.0.qkvg.bias"].clone()
            b_v[192:320] = 1000.0
            state_v["groups.0.blocks.0.qkvg.bias"] = b_v
            p_v = Path(folder, "high_v.safetensors")
            save_file(state_v, str(p_v))
            with self.assertRaises(FP16RangeError):
                export_onnx(p_v, size=(576, 576), precision="fp16", backend="static")
            with self.assertRaises(FP16RangeError):
                export_onnx(p_v, size=(64, 64), precision="fp16", backend="any")

    def test_auto_precision_switches_to_bf16_when_activations_exceed_fp16_limit(self):
        model = flashrelay_details()
        state = model.state_dict()
        # Inflate conv_after bias so activations exceed the 16,000 FP16 threshold while remaining finite.
        state["conv_after.bias"] = torch.full_like(state["conv_after.bias"], 20000.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "high_act.safetensors")
            save_file(state, str(path))
            with self.assertRaises(UserError):
                export_onnx(path, size=(576, 576), precision="fp16")
            auto_onnx, auto_manifest = export_onnx(path, size=(576, 576), precision="auto")
            self.assertEqual(auto_manifest["plugin_family"], "flashrelay_any")
            self.assertEqual(auto_manifest["specialization"]["precision"], "bf16")
            self.assertEqual(read_manifest(auto_onnx)["specialization"]["precision"], "bf16")
